"""Benchmark the Fortran executables. Python only tokenizes and checks outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
from transformers import AutoTokenizer
from prompts import cases

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('target')
p.add_argument('draft')
p.add_argument('--cases',nargs='+',default=list(cases),choices=cases)
p.add_argument('--ks',nargs='+',type=int,default=[0,2,4])
p.add_argument('--rounds',type=int,default=3)
p.add_argument('-n',type=int,default=96)
a=p.parse_args()
tok=AutoTokenizer.from_pretrained(a.target)
if tok.get_vocab()!=AutoTokenizer.from_pretrained(a.draft).get_vocab():
    raise ValueError('different vocabularies')
for name in a.cases:
    ids=tok.apply_chat_template([dict(role='user',content=cases[name])],
                                add_generation_prompt=True,enable_thinking=False)
    raw=f'{len(ids)}\n'+ ' '.join(map(str,ids))+'\n'
    ref=None
    if a.ks[0]!=0:
        raise ValueError('first k must be 0 for pipelined baseline')
    for r in range(a.rounds):
        off=r%len(a.ks)
        for k in a.ks[off:]+a.ks[:off]:
            cmd=([root/'dual',a.target,a.draft,str(a.n),str(k)] if k>0 else
                 [root/'qwen3gpu',a.target,str(a.n)]+(['--lookup'] if k<0 else []))
            result=subprocess.run(cmd,text=True,input=raw,capture_output=True,
                                  env={k:v for k,v in os.environ.items() if not k.startswith('QG_')})
            if result.returncode:
                raise RuntimeError(result.stderr+result.stdout)
            out=list(map(int,result.stdout.split()))
            if ref is None:
                ref=out
            if not out or ref!=out:
                raise RuntimeError(f'{name} k={k} mismatch: {ref} vs {out}')
            if k<0:
                elapsed,decode=map(float,result.stderr.split('decode seconds')[1].split()[3:5])
            else:
                elapsed,decode=map(float,re.search(r'elapsed\s+(\S+)\s+decode\s+(\S+)',result.stderr).groups())
            print(json.dumps(dict(case=name,k=k,round=r+1,n=len(out),prompt=len(ids),
                  tps=len(out)/elapsed,seconds=elapsed,decode_seconds=decode,
                  sha256=hashlib.sha256(str(out).encode()).hexdigest(),match=True)),flush=True)
