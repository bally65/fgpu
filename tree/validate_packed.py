"""Compare all leaf paths with separate MLX one-token calls, including KV growth."""
from packed.verifier import PackedVerifier,mx
from tree_engine import Tree
from run import model_path
import itertools,json,sys

def layout_tests():
    t=Tree()
    total=0
    for shape,parents in enumerate(([-1,0,1],[-1,0,0],[-1,0,1,0],[-1,0,1,0,3],[-1,0,1,2],[-1,0,1,1])):
        tok=t.plan(shape,9,[1,2,2,1])
        assert t.parent[:t.n].tolist()==parents
        for i in range(t.n):
            path=[i]
            while path[-1]>0:path.append(parents[path[-1]])
            assert t.depth[i]==len(path)-1
            assert t.mask[i].nonzero()[0].tolist()==path[::-1]
        for seq in itertools.product((1,2,3,4),repeat=t.n):
            for eos in (2,4):
                for limit in (1,2,3,9):
                    ref=[0]
                    while len(ref)<limit and seq[ref[-1]]!=eos:
                        found=[j for j,(p,x) in enumerate(zip(parents,tok)) if p==ref[-1] and x==seq[ref[-1]]]
                        if not found:break
                        ref.append(found[0])
                    path,ans=t.accept(seq,limit,eos)
                    if path!=ref or ans!=[seq[i] for i in ref]:raise AssertionError((shape,seq,eos,limit))
                    total+=1
    print(json.dumps(dict(layout_cases=total)),flush=True)

def gpu():
    v=PackedVerifier(model_path(8))
    t=v.tree
    source=v.tok.encode('島上的貓，the mirror and the sea. 雨後的彩虹，the last train. ' * 24)
    for pos in (30,254,255,256,257):
        assert len(source)>=pos+6
        v.start(source[:pos])
        for shape in range(6):
            ids=t.plan(shape,source[pos],source[pos+1:pos+5])
            for leaf in sorted(set(range(t.n))-set(t.parent[:t.n])):
                path=t.mask[leaf].nonzero()[0].tolist()
                v.rewind(pos)
                y=v.batch(pos,t)
                mx.eval(y)
                v.compact(pos,path)
                states=[tuple(mx.contiguous(z[:,:,pos:]) for z in c.state) for c in v.cache]
                mx.eval(states)
                v.rewind(pos)
                base=mx.concatenate([v.model(mx.array([[ids[i]]]),cache=v.cache)[0] for i in path])
                dx=mx.max(mx.abs(base-y[mx.array(path)])).item()
                dk=mx.max(mx.stack([mx.max(mx.abs(a-b[:,:,pos:])) for c,pair in zip(v.cache,states) for a,b in zip(pair,c.state)])).item()
                print(json.dumps(dict(prefix=pos,shape=shape,path=path,max_logits=dx,max_KV=dk)),flush=True)
                if dx or dk:raise AssertionError('packing changed logits or committed cache')
if __name__=='__main__':
    layout_tests()
    if '--cpu' not in sys.argv:gpu()
