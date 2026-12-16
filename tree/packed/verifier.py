"""Projection packing for small verification batches. No mutation of the MLX reference."""
from types import SimpleNamespace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tree_engine import Verifier,mx
import mlx.nn as nn
from .matvec import packed

def join(*layers):
    for l in layers:
        if (l.bits,l.group_size,l.mode,l.scales.dtype)!=(4,64,'affine',mx.bfloat16) or 'bias' in l:
            raise ValueError('Requires 4-bit affine BF16 Qwen3 with no linear biases')
    params={key:mx.concatenate([getattr(l,key) for l in layers]) for key in ('weight','scales','biases')}
    mx.eval(params)
    return SimpleNamespace(**params)

def linear(x,l,r):
    if r:return packed(x,l,r)
    return mx.quantized_matmul(x,l.weight,l.scales,l.biases,group_size=64,bits=4)

class PackedVerifier(Verifier):
    def __init__(self,path):
        super().__init__(path)
        self.fused=[]
        for block in self.model.layers:
            a=block.self_attn
            b=block.mlp
            self.fused.append((join(a.q_proj,a.k_proj,a.v_proj),join(b.gate_proj,b.up_proj)))
        self.strategy='pack'
        self.use_packing=True

    def batch(self,pos,tree):
        if self.strategy=='original' and tree.mode in (1,2,3):
            return super().batch(pos,tree)
        if self.strategy=='original' and tree.mode!=5:
            return self.model(mx.array([tree.tokens[:tree.n].tolist()]),cache=self.cache)[0]
        n=tree.n
        # R selects the number of output channels sharing a SIMD group.
        # Zero delegates a projection to MLX.
        rq,ro,rg,rd,rh={3:(4,0,4,4,4),4:(3,4,3,4,4),5:(3,0,3,0,0)}[n]
        if self.strategy=='fuse':rq=ro=rg=rd=rh=0
        if self.strategy=='gate':rq=ro=rd=rh=0
        h=self.model.model.embed_tokens(mx.array([tree.tokens[:n].tolist()]))
        if tree.mode not in (0,4):
            fork=2 if n==3 else 3
            indices=mx.array([[0,1],[0,2]] if n==3 else [[0,1,2],[0,3,4 if n==5 else 1]])
            if tree.mode==5:indices=mx.array([[0,1,2],[0,1,3]])
            positions=mx.array(tree.depth[:n]+pos)
            def rotate(x):
                return mx.fast.rope(x.reshape(n,-1,1,128),128,traditional=False,
                    base=1000000.,scale=1.,offset=positions).reshape(1,n,-1,128).transpose(0,2,1,3)
            def pack(x):
                return mx.take(x[0].transpose(1,0,2),indices,axis=0).transpose(0,2,1,3)
            def prefix(x):
                return mx.concatenate([mx.broadcast_to(x[:,:,:pos],(2,8,pos,128)),pack(x[:,:,pos:])],2)
        for block,c,(qkv,gate_up) in zip(self.model.layers,self.cache,self.fused):
            a=block.self_attn
            x=block.input_layernorm(h)
            q,k,v=mx.split(linear(x,qkv,rq),[4096,5120],axis=-1)
            q=a.q_norm(q.reshape(1,n,32,128))
            k=a.k_norm(k.reshape(1,n,8,128))
            v=v.reshape(1,n,8,128).transpose(0,2,1,3)
            if tree.mode not in (0,4):
                q=rotate(q)
                k,v=c.update_and_fetch(rotate(k),v)
                y=mx.fast.scaled_dot_product_attention(pack(q),prefix(k),prefix(v),scale=a.scale,mask="causal")
                start=2 if tree.mode==5 else 1
                y=mx.concatenate([y[:1],y[1:,:,start:start+n-fork]],axis=2)
            else:
                q=a.rope(q.transpose(0,2,1,3),offset=pos)
                k,v=c.update_and_fetch(a.rope(k.transpose(0,2,1,3),offset=pos),v)
                y=mx.fast.scaled_dot_product_attention(q,k,v,scale=a.scale,mask='causal')
            h=h+linear(y.transpose(0,2,1,3).reshape(1,n,4096),a.o_proj,ro)
            gate,up=mx.split(linear(block.post_attention_layernorm(h),gate_up,rg),2,axis=-1)
            h=h+linear(nn.silu(gate)*up,block.mlp.down_proj,rd)
        return linear(self.model.model.norm(h),self.model.lm_head,rh)[0]
