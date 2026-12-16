"""Filter Instruments exports. Never count GPU work from unrelated processes."""
import json,sys,re
from pathlib import Path
import xml.etree.ElementTree as ET
prefix=sys.argv[1]
def events(schema):
    doc=ET.parse(prefix+'-'+schema+'.xml')
    refs={t.get('id'):t for t in doc.iter() if t.get('id')}
    for row in doc.iter('row'):
        cols=[refs[t.get('ref')] if 'ref' in t.attrib else t for t in row]
        s=int(cols[0].text)
        yield s,s+int(cols[1].text),[t.get('fmt','') for t in cols]
def union(events):
    result=[]
    for s,e in sorted(events):
        if not result or result[-1][1]<s:result.append([s,e])
        else:result[-1][1]=max(e,result[-1][1])
    return result
nodes=json.loads(Path(prefix+'.nodes.json').read_text())
assert all(t['parents']==[-1,0,1,0,3] for t in nodes)
ane=[(s,e) for s,e,c in events('ane-hw-intervals') if 'branches_main__Op0_AneInference Prediction' in c[4] and c[5]=='Active']
if not ane or len(ane)!=2*len(nodes):raise RuntimeError(('ANE count',len(ane),'expected',2*len(nodes)))
groups={}
for s,e,c in events('metal-gpu-intervals'):
    if c[2]=='Compute' and c[7]=='Active' and 'Compute Command' in c[6] and re.fullmatch(r'(grow|python(3(\.12)?)?) \(\d+\)',c[10],re.I):
        groups.setdefault(c[10],[]).append((s,e))
def measure(spans):
    spans=union(spans)
    overlap=[sum(max(0,min(e,y)-max(s,x)) for x,y in spans) for s,e in ane]
    return dict(overlaps=sum(t>0 for t in overlap),ms=sum(overlap)/1e6,gpu_ns=spans)
print(json.dumps(dict(trees=len(nodes),ane_count=len(ane),ane_ms=sum(e-s for s,e in ane)/1e6,
      ane_ns=ane,gpu={name:measure(g) for name,g in groups.items()})))
