"""Rotate baselines with fixed draft lengths. JSON Lines to stdout."""
import argparse
import hashlib
import json
import os
import subprocess
import time

os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
from hybrid import BINARY, decode, encode, mx, open_pair, reference

from prompts import cases
p=argparse.ArgumentParser()
p.add_argument('target')
p.add_argument('draft')
p.add_argument('--backend',choices=['mlx','fgpu'],default='mlx')
p.add_argument('--cases',nargs='+',default=list(cases),choices=cases)
p.add_argument('--ks',nargs='+',type=int,default=[0,2,4])
p.add_argument('--rounds',type=int,default=3)
p.add_argument('-n',type=int,default=96)
a=p.parse_args()
target,draft,tok,worker=open_pair(a.target,a.draft,a.backend,4096)
try:
    def run(ids,k,n):
        stats={}
        mx.synchronize()
        t=time.perf_counter()
        if k:
            out,stats=decode(target,draft,ids,n,k)
        elif a.backend=='mlx':
            out=reference(target,tok,ids,n)
        else:
            out=decode(target,None,ids,n,0)[0]
        mx.synchronize()
        return out,time.perf_counter()-t,stats

    for name in a.cases:
        ids=encode(tok,cases[name])
        if len(ids)+a.n>4096:
            raise ValueError('too long')
        for k in a.ks:
            run(ids,k,10)
        if a.backend=='fgpu':
            raw=subprocess.check_output([BINARY,a.target,str(a.n)],
                text=True,input=f'{len(ids)}\n'+ ' '.join(map(str,ids))+'\n')
            ref=list(map(int,raw.split()))
        else:
            ref=run(ids,0,a.n)[0]
        for r in range(a.rounds):
            off=r%len(a.ks)
            for k in a.ks[off:]+a.ks[:off]:
                out,elapsed,stats=run(ids,k,a.n)
                mismatch=next((i+1 for i,(x,y) in enumerate(zip(out,ref)) if x!=y),
                              None if len(out)==len(ref) else min(len(out),len(ref))+1)
                print(json.dumps(dict(backend=a.backend,case=name,round=r+1,k=k,
                    prompt=len(ids),n=len(out),seconds=elapsed,tps=len(out)/elapsed,
                    mismatch=mismatch,sha256=hashlib.sha256(str(out).encode()).hexdigest(),
                    **stats)),flush=True)
                if mismatch:
                    raise RuntimeError(f'mismatch at {mismatch}')
finally:
    worker.close()
