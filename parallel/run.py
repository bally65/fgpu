"""Run an 8B target with a partial ANE projection, or benchmark paired trials."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
from engine import Parallel,ROOT,mx
from weights import check

# Kept separate from development prompts. No token predictions or caches are shared.
CASES={
    'science':'為什麼夏天一杯冰水放在桌上，杯子外面會出現水珠？請用小學生聽得懂的方式說明。',
    'email':'寫一封簡短而有禮貌的信給指導教授，說明實驗進度落後，並提出下週可以完成的工作。',
    'story':'寫一段短篇小說的開頭。主角在最後一班火車上收到一封自己十年前寄出的信。',
    'advice':'A friend feels overwhelmed by their first week at a new job. What would you say to them?',
    'explain':'Explain to a teenager why looking at distant stars is a way of looking into the past.',
    'tradeoff':'What are the advantages and drawbacks of turning a busy downtown street into a pedestrian zone?'
}
def defaults():
    root=Path(os.getenv('HF_HOME',str(Path.home()/'.cache/huggingface')))
    paths=sorted((root/'hub/models--mlx-community--Qwen3-8B-4bit/snapshots').glob('*/model.safetensors'))
    return paths[0].parent if len(paths)==1 else None

def timed(p,ids,n,k,mode):
    mx.synchronize()
    p.mode=mode
    t=time.perf_counter()
    out=p.greedy(ids,n) if mode=='base' else p.generate(ids,n,k)
    mx.synchronize()
    sec=time.perf_counter()-t
    return out,dict(mode=mode,k=0 if mode=='base' else k,prompt=len(ids),tokens=len(out),
        seconds=sec,tps=len(out)/sec,sha256=hashlib.sha256(str(out).encode()).hexdigest(),
        **({} if mode=='base' else p.stats))

def compare(a,b):
    return next((i+1 for i,(x,y) in enumerate(zip(a,b)) if x!=y),
                None if len(a)==len(b) else min(len(a),len(b))+1)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text',nargs='?')
    parser.add_argument('--target',default=os.getenv('TARGET',defaults()))
    parser.add_argument('--weights',default=os.getenv('DFLASH',ROOT/'models/model.safetensors'))
    parser.add_argument('-k',type=int,choices=range(1,6),default=2)
    parser.add_argument('-n',type=int,default=96)
    parser.add_argument('--mode',choices=['ane','serial','gpu','cpu'],default='ane')
    parser.add_argument('--check',action='store_true',help='re-run standard MLX for comparison')
    parser.add_argument('--benchmark',action='store_true')
    parser.add_argument('--rounds',type=int,default=3)
    parser.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    parser.add_argument('--ablation',action='store_true')
    args=parser.parse_args()
    if not args.target:parser.error('set --target to Qwen3-8B-4bit')
    if args.rounds<1 or args.n<1:parser.error('positive rounds and token limit required')
    if not args.benchmark and not args.text:parser.error('provide a prompt or --benchmark')
    if args.ablation and args.mode!='ane':parser.error('ablation requires --mode ane')
    check(args.weights)
    p=Parallel(args.target,args.weights,args.mode)
    if not args.benchmark:
        ids=p.encode(args.text)
        out,row=timed(p,ids,args.n,args.k,args.mode)
        if args.check:
            ref,base=timed(p,ids,args.n,args.k,'base')
            row['first_diff']=compare(out,ref)
            row['base_tps']=base['tps']
            if out!=ref:
                print('Different tokens. Returning baseline instead.',file=sys.stderr)
                out=ref
        print(p.tok.decode(out,skip_special_tokens=True))
        print(json.dumps(row),file=sys.stderr)
        return
    modes=['base',args.mode]+(['serial','gpu'] if args.ablation else [])
    warm=p.encode('Why does a bird sing?')
    for mode in modes:timed(p,warm,10,args.k,mode)
    for name in args.cases:
        ids=p.encode(CASES[name])
        baseline=None
        for i in range(args.rounds):
            shift=i%len(modes)
            results={}
            for mode in modes[shift:]+modes[:shift]:
                results[mode]=timed(p,ids,args.n,args.k,mode)
            ref=results['base'][0]
            if baseline is not None and baseline!=ref:raise RuntimeError('unstable reference')
            baseline=ref
            for seq,row in results.values():
                print(json.dumps(dict(case=name,round=i+1,first_diff=compare(seq,ref),**row)),flush=True)

if __name__=='__main__':main()
