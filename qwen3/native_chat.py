"""Text adapter. The dual and lookup executables own all inference."""
import argparse
import os
from pathlib import Path
import subprocess
from transformers import AutoTokenizer

p=argparse.ArgumentParser()
p.add_argument('target')
p.add_argument('draft')
p.add_argument('prompt')
p.add_argument('--mode',choices=['dual','lookup'],default='dual')
p.add_argument('-n',type=int,default=96)
p.add_argument('-k',type=int,choices=range(1,8),default=2)
p.add_argument('--check',action='store_true')
a=p.parse_args()
if a.n<1:
    p.error('positive output limit required')
root=Path(__file__).resolve().parent
tok=AutoTokenizer.from_pretrained(a.target)
if a.mode=='dual' and tok.get_vocab()!=AutoTokenizer.from_pretrained(a.draft).get_vocab():
    p.error('different vocabularies')
ids=tok.apply_chat_template([dict(role='user',content=a.prompt)],add_generation_prompt=True,enable_thinking=False)
raw=f'{len(ids)}\n'+ ' '.join(map(str,ids))+'\n'
base=[root/'qwen3gpu',a.target,str(a.n)]
cmd=([root/'dual',a.target,a.draft,str(a.n),str(a.k)] if a.mode=='dual' else base+['--lookup'])


def generate(command):
    r=subprocess.run(command,text=True,capture_output=True,input=raw,
                     env={k:v for k,v in os.environ.items() if not k.startswith('QG_')})
    if r.returncode:
        raise RuntimeError(r.stderr+r.stdout)
    return list(map(int,r.stdout.split())),r.stderr


out,log=generate(cmd)
if a.check:
    ref,_=generate(base)
    if out!=ref:
        raise RuntimeError('mismatch with fgpu greedy')
    print('MATCH',len(out))
sec=float(log.split('elapsed' if a.mode=='dual' else 'decode seconds')[1].split()[0 if a.mode=='dual' else 3])
print(tok.decode(out,skip_special_tokens=True))
print(f'{len(out)} tokens, {len(out)/sec:.2f} tok/s including prefill')
