"""Reduce two xctrace XML tables to model-specific ANE and process-specific GPU spans."""
import xml.etree.ElementTree as ET
import json,re,sys
def rows(key):
    root=ET.parse(sys.argv[1]+'-'+key+'.xml')
    refs={x.get('id'):x for x in root.iter() if x.get('id')}
    for row in root.iter('row'):
        a=[refs[x.get('ref')] if 'ref' in x.attrib else x for x in row]
        t=int(a[0].text)
        yield t,t+int(a[1].text),[x.get('fmt','') for x in a]

is_head=len(sys.argv)>2 and sys.argv[2]=="head"
label=("head" if is_head else "early")+"_main__Op0_AneInference Prediction"
proc=r"split \(\d+\)" if is_head else r"python(?:3(?:\.12)?)? \(\d+\)"
ane=[(s,t) for s,t,a in rows('ane-hw-intervals') if label in a[4] and a[5]=='Active']
gpu=[]
process=set()
for s,t,a in rows('metal-gpu-intervals'):
    if a[2]=='Compute' and a[7]=='Active' and re.fullmatch(proc,a[10],re.I) and 'Compute Command' in a[6]:
        process.add(a[10])
        gpu.append((s,t))
if len(process)!=1 or not gpu or not ane:raise RuntimeError((process,len(ane),len(gpu)))
merged=[]
for s,t in sorted(gpu):
    if not merged or s>merged[-1][1]:merged.append([s,t])
    else:merged[-1][1]=max(t,merged[-1][1])
overlap=[sum(max(0,min(y,t)-max(x,s)) for x,y in merged) for s,t in ane]
print(json.dumps(dict(process=list(process),ane_predictions=len(ane),intersections=sum(x>0 for x in overlap),
   ane_ms=sum(t-s for s,t in ane)/1e6,overlap_ms=sum(overlap)/1e6,
   ane_ns=ane,overlap_ns=overlap,gpu_union_ns=merged)))
