"""Benchmark ANE tree proposals against the original MLX greedy generator."""
from pathlib import Path
import argparse,os,sys,hashlib,json,time
os.environ['TOKENIZERS_PARALLELISM']='false'
from tree_engine import Verifier,BranchWorker,ROOT,hybrid,mx
from mlx_lm.generate import generate_step
from transformers import AutoTokenizer
from run_cases import CASES

def model_path(size):
    root=Path(os.getenv('HF_HOME',str(Path.home()/'.cache/huggingface')))
    paths=sorted((root/f'hub/models--mlx-community--Qwen3-{size}B-4bit/snapshots').glob('*/model.safetensors'))
    return str(paths[0].parent) if len(paths)==1 else None

def baseline(v,ids,n):
    out=[]
    for token,_ in generate_step(mx.array(ids),v.model,max_tokens=n):
        out.append(token)
        if token in v.eos:break
    return out

def run_one(v,w,ids,kind,limit,log=None):
    mx.synchronize()
    t=time.perf_counter()
    if kind==0:
        seq=baseline(v,ids,limit)
        stats={}
    else:
        seq,stats=v.generate(w,ids,limit,kind,log)
    mx.synchronize()
    sec=time.perf_counter()-t
    return seq,dict(packed=bool(kind and getattr(v,"use_packing",False)),mode=kind,tokens=len(seq),prompt=len(ids),seconds=sec,tps=len(seq)/sec,
                    sha256=hashlib.sha256(str(seq).encode()).hexdigest(),**stats)

def diff(seq,ref):
    return next((i+1 for i,(a,b) in enumerate(zip(seq,ref)) if a!=b),
                None if len(seq)==len(ref) else min(len(seq),len(ref))+1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('text',nargs='?')
    p.add_argument('--target',default=os.getenv('TARGET',model_path(8)))
    p.add_argument('--draft',default=os.getenv('DRAFT',model_path(0.6)))
    p.add_argument('-n',type=int,default=96)
    p.add_argument('--mode',type=int,choices=range(1,9),default=4)
    p.add_argument('--packed',action='store_true')
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--modes',type=int,nargs='+',default=[4,3],choices=range(1,9))
    p.add_argument('--cases',nargs='+',default=list(CASES),choices=CASES)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--fast',action='store_true',help='omit the second, independent reference generation')
    p.add_argument('--log',type=Path)
    a=p.parse_args()
    if not a.target or not a.draft:p.error('specify --target and --draft')
    if not a.benchmark and not a.text:p.error('specify text or --benchmark')
    if a.n<1 or a.n>4000 or a.rounds<1:p.error('invalid limits')
    if a.benchmark and (a.log or a.fast):p.error('benchmark always checks raw outputs, without logs')
    if a.packed or (a.benchmark and max(a.modes)>6) or (not a.benchmark and a.mode>6):
        from packed.verifier import PackedVerifier
        v=PackedVerifier(a.target)
    else:
        v=Verifier(a.target)
    if v.tok.get_vocab()!=AutoTokenizer.from_pretrained(a.draft).get_vocab():p.error('different vocabularies')
    w=BranchWorker(a.draft)
    try:
        if not a.benchmark:
            ids=hybrid.encode(v.tok,a.text)
            log=[] if a.log else None
            seq,r=run_one(v,w,ids,a.mode,a.n,log)
            if not a.fast:
                ref,b=run_one(v,w,ids,0,a.n)
                r.update(first_diff=diff(seq,ref),baseline=b['tps'],fallback=seq!=ref)
                if seq!=ref:seq=ref
            if a.log:a.log.write_text(json.dumps(log,indent=2))
            print(v.tok.decode(seq,skip_special_tokens=True))
            print(json.dumps(r),file=sys.stderr)
            return
        modes=[0]+list(dict.fromkeys(a.modes))
        for mode in modes: run_one(v,w,hybrid.encode(v.tok,'How does rain form?'),mode,12)
        for name in a.cases:
            ids=hybrid.encode(v.tok,CASES[name])
            ref=None
            for i in range(a.rounds):
                j=i%len(modes)
                rows={mode:run_one(v,w,ids,mode,a.n) for mode in modes[j:]+modes[:j]}
                if ref is not None and ref!=rows[0][0]:raise RuntimeError('unstable MLX baseline')
                ref=rows[0][0]
                for seq,r in rows.values():
                    print(json.dumps(dict(case=name,round=i+1,first_diff=diff(seq,ref),**r)),flush=True)
    finally:w.close()
if __name__=='__main__':main()
