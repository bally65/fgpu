"""Fortran branch generation, topology and commit with a batched MLX GPU verifier."""
from pathlib import Path
import os,sys,ctypes as ct
import numpy as np
import mlx.core as mx
from mlx_lm.models.cache import trim_prompt_cache
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'qwen3'))
import hybrid

class Tree:
    def __init__(self):
        lib=ct.CDLL(str(ROOT/'tree.dylib'))
        self.layout=lib.layout
        self.layout.argtypes=[ct.c_int]*2+[ct.c_void_p]*5
        self.follow=lib.follow
        self.follow.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
        self.tokens,self.parent,self.depth,self.path,self.answer=np.empty((5,5),np.int32)
        self.mask=np.empty((5,5),np.int8)

    def plan(self,mode,seed,picks):
        self.mode=mode
        a=np.array(picks,dtype=np.int32)
        if a.shape!=(4,):raise ValueError('expected four slots')
        self.n=self.layout(mode,seed,*(x.ctypes.data for x in [a,self.tokens,self.parent,self.depth,self.mask]))
        if self.n<1:raise ValueError('invalid proposals')
        return self.tokens[:self.n].tolist()

    def accept(self,actual,limit,eos):
        a=np.array(actual,dtype=np.int32)
        if a.shape!=(self.n,):raise ValueError('invalid verifier rows')
        keep=self.follow(self.n,limit,eos,*(x.ctypes.data for x in [self.tokens,self.parent,a,self.path,self.answer]))
        if keep<1:raise ValueError('invalid commit')
        return self.path[:keep].tolist(),self.answer[:keep].tolist()

class BranchWorker(hybrid.FGPU):
    def __init__(self,path):
        old=hybrid.BINARY
        oldenv=os.environ.get('BRANCHES')
        try:
            hybrid.BINARY=ROOT/'grow'
            os.environ['BRANCHES']=str(ROOT/'branches.mlmodelc')
            super().__init__(str(path),4104)
        finally:
            hybrid.BINARY=old
            if oldenv is None:os.environ.pop('BRANCHES',None)
            else:os.environ['BRANCHES']=oldenv
        self.record=None

    def propose(self,pos,ids,kind):
        if kind not in range(1,9) or not 1<=len(ids)<=3:raise ValueError('bad request')
        request=f'{pos} {len(ids)} {kind}\n'+' '.join(map(str,ids))+'\n'
        self.proc.stdin.write(request)
        self.proc.stdin.flush()
        line=self.proc.stdout.readline()
        if self.record:self.record(request,line)
        mode,a,b,aa,bb,mask,gap=map(int,line.split())
        return mode,[a,b,aa,bb],mask,gap

class Verifier(hybrid.MLX):
    def __init__(self,path):
        super().__init__(str(path))
        if self.eos!={151645} or self.model.model_type!='qwen3' or len(self.model.layers)!=36:
            raise ValueError('requires the tested Qwen3-8B checkpoint')
        self.tree=Tree()

    def batch(self,pos,tree):
        # All nodes share one pass of every projection. RoPE sees actual
        # depth, not storage order. No siblings are visible to each other.
        n=tree.n
        model=self.model
        h=model.model.embed_tokens(mx.array([tree.tokens[:n].tolist()]))
        # Preserve the physical order of the prefix and branch KV. A
        # sparse mask alone changes which SIMD lanes accumulate B's values.
        fork=2 if n==3 else 3
        indices=mx.array([[0,1],[0,2]] if n==3 else [[0,1,2],[0,3,4 if n==5 else 1]])
        def rotate(x):
            return mx.fast.rope(x.reshape(n,-1,1,128),128,traditional=False,
                           base=1000000.,scale=1.,offset=positions).reshape(1,n,-1,128).transpose(0,2,1,3)
        positions=mx.array(tree.depth[:n]+pos)
        def pack(x):
            return mx.take(x[0].transpose(1,0,2),indices,axis=0).transpose(0,2,1,3)
        def prefix(x):
            before=mx.broadcast_to(x[:,:,:pos],(2,8,pos,128))
            return mx.concatenate([before,pack(x[:,:,pos:])],2)
        for block,c in zip(model.layers,self.cache):
            at=block.self_attn
            x=block.input_layernorm(h)
            q=rotate(at.q_norm(at.q_proj(x).reshape(1,n,32,128)))
            k=rotate(at.k_norm(at.k_proj(x).reshape(1,n,8,128)))
            v=at.v_proj(x).reshape(1,n,8,128).transpose(0,2,1,3)
            k,v=c.update_and_fetch(k,v)
            y=mx.fast.scaled_dot_product_attention(pack(q),prefix(k),prefix(v),scale=at.scale,mask="causal")
            y=mx.concatenate([y[:1],y[1:, :,1:1+n-fork]],axis=2)
            h=h+at.o_proj(y.transpose(0,2,1,3).reshape(1,n,4096))
            h=h+block.mlp(block.post_attention_layernorm(h))
        logits=model.lm_head(model.model.norm(h))[0]
        return logits

    def compact(self,pos,path):
        # Nodes of B form a contiguous suffix. Copy only the selected tail.
        if path==[0,1,3]:
            for c in self.cache:
                for kv in (c.keys,c.values):
                    kv[...,pos+2:pos+3,:]=kv[...,pos+3:pos+4,:]
        elif path!=list(range(len(path))):
            if path[1:]!=list(range(path[1],path[1]+len(path)-1)):raise RuntimeError('unexpected topology')
            start=pos+path[1]
            for c in self.cache:
                for kv in (c.keys,c.values):
                    kv[...,pos+1:pos+len(path),:]=kv[...,start:start+len(path)-1,:]
        self.rewind(pos+len(path))
        if any(c.offset!=pos+len(path) for c in self.cache):raise RuntimeError('wrong KV length')

    def generate(self,worker,ids,limit,kind=2,record=None):
        if not ids or limit<1 or len(ids)+limit>4096:raise ValueError('limit 4096 including prompt')
        out=[self.start(ids)]
        base=cursor=len(ids)
        if limit>1 and out[0] not in self.eos:worker.start(ids)
        stats=dict(deep=0,late_side=0,passes=0,forks=0,rows=0,main=0,side=0,double=0,ane_first=0,ane_second=0,ane_hits=0)
        t=self.tree
        while len(out)<limit and out[-1] not in self.eos:
            pos=base+len(out)-1
            if self.cache[0].offset!=pos:raise RuntimeError('inconsistent target cursor')
            remaining=limit-len(out)
            if remaining==1:
                out.append(self.predict(mx.array(out[-1:])).item())
                stats['passes']+=1;stats['rows']+=1
                break
            mode,picks,origin,gap=worker.propose(cursor,out[cursor-base:],kind)
            tokens=t.plan(mode,out[-1],picks)
            if mode in (0,4) and not getattr(self,'use_packing',False):
                actual=self.verify(pos,tokens)
            else:
                logits=self.batch(pos,t)
                actual=mx.argmax(logits-mx.logsumexp(logits,axis=-1,keepdims=True),axis=-1).tolist()
            path,accepted=t.accept(actual,remaining,151645)
            self.compact(pos,path)
            # Retain only draft rows on the accepted path. AAA and AB
            # have never been consumed by the draft and must be replayed.
            main=len(path)>1 and path[1]==1
            side=len(path)>1 and not main
            cursor=pos+1+int(mode!=1 and main)+int(mode==4 and len(path)>2)
            later=mode==5 and path==[0,1,3]
            stats['passes']+=1
            stats['rows']+=t.n
            stats['forks']+=int(mode not in (0,4))
            stats['main']+=int(main)
            stats['side']+=int(side or later)
            stats['deep']+=int(len(path)>3)
            stats['late_side']+=int(later)
            stats['double']+=int(len(path)>2)
            stats['ane_first']+=int(bool(origin&1))
            stats['ane_second']+=int((mode in (1,2,3) and bool(origin&2)) or (mode==5 and bool(origin&8)))
            stats['ane_hits']+=int(bool((main and origin&1) or (side and origin&2)))
            if record is not None:record.append(dict(pos=pos,tokens=tokens,parents=t.parent[:t.n].tolist(),
                depth=t.depth[:t.n].tolist(),actual=actual,path=path,accepted=accepted,ane=origin,gap=gap))
            out.extend(accepted)
        return out,stats
