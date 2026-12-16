"""Record the 0.6B worker inputs for a fixed diagnostic run, not user conversations."""
import sys,os
from pathlib import Path
os.environ['TOKENIZERS_PARALLELISM']='false'
from run import ROOT,defaults,CASES
sys.path.insert(0,str(ROOT.parent/'qwen3'))
import hybrid
root=Path(os.getenv('HF_HOME',str(Path.home()/'.cache/huggingface')))
dirs=list((root/'hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots').glob('*/model.safetensors'))
target=os.getenv('TARGET',defaults())
draft=os.getenv('DRAFT',dirs[0].parent if len(dirs)==1 else None)
if not draft or not target:raise ValueError('set DRAFT and TARGET')
hybrid.BINARY=ROOT/'split'
os.environ['FG_HEAD']=str(ROOT/'head.mlmodelc')
os.environ['FG_SERIAL']='0'
m,d,tok,w=hybrid.open_pair(str(target),str(draft),'mlx',4104)
call=w.call
with open(sys.argv[1]+'.in','w') as log, open(sys.argv[1]+'.expected','w') as expected:
    def record(pos,ids,k):
        print(pos,len(ids),k,file=log)
        print(*ids,file=log)
        res=call(pos,ids,k)
        print(*res,file=expected)
        return res
    w.call=record
    try:
        ids=hybrid.encode(tok,CASES['science'])
        out,stats=hybrid.decode(m,d,ids,64,2)
        if out!=hybrid.reference(m,tok,ids,64):raise RuntimeError('record mismatch')
        print(stats)
        print("END",file=log)  # worker terminates on non-numeric input, even under xctrace
    finally:
        w.close()
