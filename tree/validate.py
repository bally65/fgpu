"""Check branch acceptance, sibling KV isolation and compaction at multiple positions."""
import itertools,sys
import numpy as np
from tree_engine import Tree,Verifier,BranchWorker,hybrid,mx
from run import model_path

def exhaustive():
    count=0
    t=Tree()
    for mode in range(4):
        # Repeated labels at different depths, and EOS on the B side.
        tokens=t.plan(mode,8,[1,2,2,1])
        for j in range(t.n):
            assert set(np.flatnonzero(t.mask[j]))==set(([0] if j==0 else [0,j]) if t.depth[j]<2 else [0,t.parent[j],j])
        for scores in itertools.product([1,2,3,4],repeat=t.n):
            for eos in [2,4]:
                for limit in (1,2,3,9):
                    path,answer=t.accept(scores,limit,eos)
                    expected=[0]
                    while len(expected)<limit:
                        node=expected[-1]
                        if scores[node]==eos:break
                        child=[i for i,x in enumerate(tokens) if x==scores[node] and t.parent[i]==node]
                        if not child:break
                        expected.append(child[0])
                    assert path==expected and answer==[scores[i] for i in expected]
                    count+=1
    print('Fortran acceptance cases:',count,flush=True)

def gpu():
    v=Verifier(model_path(8))
    t=v.tree
    ids=hybrid.encode(v.tok,'請用三句話解釋為什麼天空是藍色的。')
    seq=hybrid.reference(v,v.tok,ids,96)
    assert len(seq)==82
    for mode in (1,2,3):
        for i in [0,19,37,46]:
            pre=ids+seq[:i]
            v.start(pre)
            t.plan(mode,seq[i],[751,seq[i+1],208,seq[i+2]])
            logits=v.batch(len(pre),t)
            mx.eval(logits)
            path=[0,t.n-1] if mode!=3 else [0,3,4]
            v.compact(len(pre),path)
            kv=[tuple(x[:,:,len(pre):] for x in c.state) for c in v.cache]
            mx.eval(kv)
            v.rewind(len(pre))
            # Independent one-token reference with the identical prefix.
            correct=mx.concatenate([v.model(mx.array([[x]]),cache=v.cache)[0] for x in seq[i:i+len(path)]])
            delta=mx.max(mx.abs(logits[mx.array(path)]-correct)).item()
            error=mx.max(mx.stack([mx.max(mx.abs(x[:,:,len(pre):]-z)) for c,pair in zip(v.cache,kv) for x,z in zip(c.state,pair)])).item()
            print('mode',mode,'prefix',len(pre),'max_logits',delta,'max_KV',error,flush=True)
            if delta or error:raise RuntimeError('branch verification mismatch')
    w=BranchWorker(model_path(0.6))
    try:
        for kind in [3,6,4]:
            log=[]
            seq2,stats=v.generate(w,ids,96,kind,log)
            if seq2!=seq:raise RuntimeError('generation mismatch')
            if kind==3:ref=log
            if kind==6:
                assert [x['tokens'] for x in log]==[x['tokens'] for x in ref]
                assert stats['side']>0
            print(kind,stats,'MATCH',len(seq2),flush=True)
    finally:w.close()

if __name__=='__main__':
    exhaustive()
    if '--cpu' not in sys.argv:gpu()
