"""Keep the MLX verifier unmodified. Offload an output shard of the Fortran draft."""
import argparse,os,sys,json,time,hashlib
from pathlib import Path
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
from run import CASES,defaults,compare
import mlx.core as mx
from mlx_lm.generate import generate_step
from transformers import AutoTokenizer
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'qwen3'))
import hybrid

def draft_default():
    root=Path(os.getenv('HF_HOME',str(Path.home()/'.cache/huggingface')))
    paths=sorted((root/'hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots').glob('*/model.safetensors'))
    return paths[0].parent if len(paths)==1 else None

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('text',nargs='?')
p.add_argument('--target',default=os.getenv('TARGET',defaults()))
p.add_argument('--draft',default=os.getenv('DRAFT',draft_default()))
p.add_argument('--benchmark',action='store_true')
p.add_argument('--rounds',type=int,default=3)
p.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
p.add_argument('-k',type=int,default=2,choices=range(1,6))
p.add_argument('-n',type=int,default=96)
p.add_argument('--check',action='store_true')
p.add_argument('--control',action='store_true')
args=p.parse_args()
if not args.benchmark and not args.text:p.error('provide text or --benchmark')
if not args.target or not args.draft:p.error('model directory missing')
if args.rounds<1 or args.n<1:p.error('invalid limit')
model=hybrid.MLX(str(args.target))
tok=model.tok
if tok.get_vocab()!=AutoTokenizer.from_pretrained(str(args.draft)).get_vocab():raise ValueError('vocabulary mismatch')
workers={}
def trial(mode,ids,n):
    mx.synchronize()
    t=time.perf_counter()
    if mode=='base':
        out=[]
        for x,_ in generate_step(mx.array(ids),model.model,max_tokens=n):
            out.append(x)
            if x in model.eos:break
        info={}
    else:
        out,info=hybrid.decode(model,workers[mode],ids,n,args.k)
    mx.synchronize()
    sec=time.perf_counter()-t
    return out,dict(tokens=len(out),prompt=len(ids),seconds=sec,tps=len(out)/sec,mode=mode,k=args.k if info else 0,
                    sha256=hashlib.sha256(str(out).encode()).hexdigest(),**info)
try:
    modes=['base','split']
    if args.control:modes+=['unsplit']
    for mode in reversed(modes[1:]):
        if mode=='split':
            hybrid.BINARY=ROOT/'split'
            os.environ['FG_HEAD']=str(ROOT/'head.mlmodelc')
            os.environ['FG_SERIAL']='0'
        workers[mode]=hybrid.FGPU(str(args.draft),4104)
    if args.benchmark:
        for mode in modes:trial(mode,hybrid.encode(tok,'How does rain form?'),10)
        for case in args.cases:
            ids=hybrid.encode(tok,CASES[case])
            ref=None
            for i in range(args.rounds):
                j=i%len(modes)
                data={mode:trial(mode,ids,args.n) for mode in modes[j:]+modes[:j]}
                if ref is not None and data['base'][0]!=ref:raise RuntimeError('unstable baseline')
                ref=data['base'][0]
                for out,info in data.values():
                    print(json.dumps(dict(case=case,round=i+1,first_diff=compare(out,ref),**info)),flush=True)
    else:
        ids=hybrid.encode(tok,args.text)
        if len(ids)+args.n>4096:raise ValueError('limit is 4096 total tokens')
        out,info=trial('split',ids,args.n)
        if args.check:
            ref,base=trial('base',ids,args.n)
            info['first_diff']=compare(out,ref)
            info['base_tps']=base['tps']
            if ref!=out:
                print('Different tokens. Returning baseline instead.',file=sys.stderr)
                out=ref
        print(tok.decode(out,skip_special_tokens=True))
        print(json.dumps(info),file=sys.stderr)
finally:
    for w in workers.values(): w.close()
