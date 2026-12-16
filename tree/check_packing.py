import time,json,statistics
from packed.verifier import PackedVerifier,mx
from run import model_path,hybrid
v=PackedVerifier(model_path(8))
ids=hybrid.encode(v.tok,'請用三句話解釋為什麼天空是藍色的。')
v.start(ids)
pos=len(ids)
for mode in [0,1,2,3]:
    t=v.tree
    t.plan(mode,101916,[38944,9482,1172,20988])
    def run(strategy):
        v.rewind(pos)
        v.strategy=strategy
        y=v.batch(pos,t)
        mx.eval(y)
        return y
    ref=run('original')
    kv=[tuple(mx.contiguous(z[:,:,pos:]) for z in c.state) for c in v.cache]
    mx.eval(kv)
    timings={}
    for strategy in ['original','fuse','gate','pack']:
        y=run(strategy)
        diff=mx.sum(y!=ref).item()
        cache_diff=sum(mx.stack([mx.sum(z[:,:,pos:]!=a) for pair,c in zip(kv,v.cache) for a,z in zip(pair,c.state)]).tolist())
        print(json.dumps(dict(mode=mode,path=strategy,diff=diff,kv=cache_diff)),flush=True)
        if not diff and not cache_diff:timings[strategy]=[]
    for i in range(5):
        order=list(timings)
        for s in order[i%len(order):]+order[:i%len(order)]:
            before=time.perf_counter()
            y=run(s)
            timings[s].append(round(1000*(time.perf_counter()-before),3))
    print(json.dumps(dict(mode=mode,ms=timings,median={k:statistics.median(x) for k,x in timings.items()})),flush=True)
