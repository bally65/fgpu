"""MLX generate_step vs native Fortran. Wall times exclude model startup."""
import argparse, os, time, json, hashlib, re, subprocess
os.environ['TOKENIZERS_PARALLELISM']='false'
from hybrid import MLX, BINARY, encode, mx
from prompts import cases
from mlx_lm.generate import generate_step


def reference(m,tok,ids,limit):
    out=[]
    for token,_ in generate_step(mx.array(ids),m.model,max_tokens=limit):
        out.append(token)
        if token in tok.eos_token_ids:
            break
    return out

from transformers import AutoTokenizer

p=argparse.ArgumentParser()
p.add_argument('target')
p.add_argument('draft')
p.add_argument('--cases', nargs='+',choices=cases,default=list(cases))
p.add_argument('--ks',nargs='+',type=int,default=[2,3,-1])
p.add_argument('--rounds',type=int,default=3)
p.add_argument('-n',type=int,default=96)
a=p.parse_args()
m=MLX(a.target)
if m.tok.get_vocab()!=AutoTokenizer.from_pretrained(a.draft).get_vocab():
    raise ValueError('vocab mismatch')


def native(k):
    cmd=[BINARY,a.target,str(a.n)]
    if k>0:
        cmd=[BINARY.with_name('dual'),a.target,a.draft,str(a.n),str(k)]
    elif k<0:
        cmd.append('--lookup')
    r=subprocess.run(cmd,text=True,capture_output=True,input=raw,
                     env={x:y for x,y in os.environ.items() if not x.startswith(('QG_', 'FG_'))})
    if r.returncode:
        raise RuntimeError(r.stderr+r.stdout)
    out=list(map(int,r.stdout.split()))
    if k<0:
        fields=r.stderr.split('decode seconds')[1].split()
        if int(fields[2])!=len(out):
            raise RuntimeError('bad native timing')
        elapsed=float(fields[3])
    else:
        elapsed=float(re.search(r'elapsed\s+(\S+)',r.stderr).group(1))
    return out,elapsed


for name in a.cases:
    ids=encode(m.tok,cases[name])
    raw=f'{len(ids)}\n'+ ' '.join(map(str,ids))+'\n'
    ref,_=native(0)
    reference(m,m.tok,ids,10)
    modes=[None]+a.ks
    mlx_ref=None
    for i in range(a.rounds):
        j=i%len(modes)
        for k in modes[j:]+modes[:j]:
            if k is None:
                mx.synchronize()
                start=time.perf_counter()
                out=reference(m,m.tok,ids,a.n)
                mx.synchronize()
                sec=time.perf_counter()-start
                if mlx_ref is not None and mlx_ref!=out:
                    raise RuntimeError('unstable MLX baseline')
                mlx_ref=out
            else:
                out,sec=native(k)
                if out!=ref:
                    raise RuntimeError(f'native mismatch {name} k={k}')
            print(json.dumps(dict(case=name,round=i+1,k=k,n=len(out),prompt=len(ids),
                    seconds=sec,tps=len(out)/sec,match_mlx=out==mlx_ref,
                    match_fgpu=out==ref,sha256=hashlib.sha256(str(out).encode()).hexdigest())),flush=True)
