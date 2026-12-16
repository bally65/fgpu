"""Measure the share that remains even with a zero-cost proposer on the same trees."""
import json,time
from run import CASES,model_path,run_one
from tree_engine import Verifier,BranchWorker,hybrid,mx

class Timed(BranchWorker):
    def reset(self):
        self.seconds=0
    def start(self,*args):
        a=time.perf_counter()
        r=super().start(*args)
        self.seconds+=time.perf_counter()-a
        return r
    def propose(self,*args):
        a=time.perf_counter()
        r=super().propose(*args)
        self.seconds+=time.perf_counter()-a
        return r

v=Verifier(model_path(8))
w=Timed(model_path(0.6))
try:
    warm=hybrid.encode(v.tok,'How does rain form?')
    w.reset()
    for m in (0,4):run_one(v,w,warm,m,12)
    for name,text in CASES.items():
        ids=hybrid.encode(v.tok,text)
        ref,base=run_one(v,w,ids,0,96)
        w.reset()
        log=[]
        out,stats=run_one(v,w,ids,4,96,log)
        if out!=ref:raise RuntimeError(name+' failed')
        dt=stats['seconds']
        print(json.dumps(dict(case=name,match=True,baseline=base['seconds'],elapsed=dt,proposal=w.seconds,
            no_proposal_ratio=base['seconds']/(dt-w.seconds),**stats)),flush=True)
finally:w.close()
