"""Single-session Qwen3-8B greedy verification with a DFlash drafter."""
from pathlib import Path
import ctypes as ct
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import KVCache,make_prompt_cache,trim_prompt_cache
from mlx_lm.models.base import create_attention_mask
from mlx_lm.generate import generate_step
from weights import Weights

ROOT=Path(__file__).resolve().parent

class Parallel:
    def __init__(self,target,weights,mode='ane',bits=4):
        self.model,self.tok=load(str(target))
        assert self.model.args.hidden_size==4096 and len(self.model.layers)==36
        self.taps=(2,10,18,26,34)
        self.eos=next(iter(self.tok.eos_token_ids))
        if set(self.tok.eos_token_ids)!={151645}: raise ValueError('unexpected EOS')
        self.mode=mode
        self.lib=ct.CDLL(str(ROOT/'pipeline.dylib'))
        self.lib.load_projector.argtypes=[ct.c_char_p,ct.c_int]
        self.lib.partial.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]
        self.lib.commit_count.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]
        if mode!='gpu':
            rc=self.lib.load_projector(bytes(ROOT/'early.mlmodelc'),int(mode=='cpu'))
            if rc: raise RuntimeError(f'Core ML load {rc}')
        w=Weights(weights)
        self.ops={}
        for key in w.meta:
            if not key.endswith('.weight') or key.startswith('embed_tokens'):continue
            name=key.removesuffix('.weight')
            data=mx.array(np.asarray(w.array(key))).view(mx.bfloat16)
            if name=='fc':
                self.linear('early',data[:,:8192],bits)
                self.linear('late',data[:,8192:],bits)
            elif data.ndim==2:self.linear(name,data,bits)
            else:self.ops[name]=lambda x,v=data:mx.fast.rms_norm(x,v,1e-6)
        self.rope=nn.RoPE(128,traditional=False,base=1000000)


    def linear(self,name,data,bits):
        q=mx.quantize(data,group_size=64,bits=bits)
        mx.eval(q)
        self.ops[name]=lambda x:mx.quantized_matmul(x,*q,group_size=64,bits=bits)

    def project(self,early):
        a=np.ascontiguousarray(early[0],dtype=np.float16)
        y=np.empty((len(a),4096),dtype=np.float16)
        rc=self.lib.partial(len(a),a.ctypes.data,y.ctypes.data)
        if rc or not np.isfinite(y).all():raise RuntimeError(f'projection failed {rc}')
        self.calls+=1
        return mx.array(y)[None].astype(mx.bfloat16)

    def target(self,tokens,prefill=False):
        m=self.model.model
        h=m.embed_tokens(mx.array([tokens]))
        mask=create_attention_mask(h,self.cache[0])
        late_states=[]
        split=not prefill and self.mode!='gpu'
        for i,(layer,c) in enumerate(zip(m.layers,self.cache),1):
            h=layer(h,mask,c)
            if i==self.taps[0]:low=h
            if i==self.taps[1]:
                early=mx.concatenate([low,h],-1)
                if split:
                    early=early.astype(mx.float16)
                    mx.async_eval(early)
            if i in self.taps[2:]:late_states.append(h)
        high=mx.concatenate(late_states,-1)
        late=self.ops['late'](high)
        if prefill:
            feat=self.ops['early'](early)+late
            mx.eval(feat,[c.state for c in self.cache])
            return None,feat
        logits=self.model.lm_head(m.norm(h))
        pred=mx.argmax(logits-mx.logsumexp(logits,axis=-1,keepdims=True),axis=-1)
        if split:
            # GPU submission of the late transformer layers precedes the
            # blocking Core ML call. Only the early features are synchronized.
            early=np.array(early)
            mx.async_eval(pred,late)
            if self.mode=='serial':mx.eval(pred,late)
            part=self.project(early)
        else:part=self.ops['early'](early)
        feat=late+part
        mx.eval(pred,feat)
        return np.array(pred[0],dtype=np.int32),feat

    def draft(self,seed,feat,width):
        # All layers attend to the committed context plus a noncausal
        # speculative block. Never retain any placeholder keys.
        ops=self.ops
        context=ops['hidden_norm'](feat)
        count=width+1
        h=self.model.model.embed_tokens(mx.array([[seed]+[151669]*width]))
        for i,c in enumerate(self.dc):
            base=f'layers.{i}.'
            att=base+'self_attn.'
            x=ops[base+'input_layernorm'](h)
            joint=mx.concatenate([context,x],axis=1)
            q=ops[att+'q_norm'](ops[att+'q_proj'](x).reshape(1,count,32,128))
            k=ops[att+'k_norm'](ops[att+'k_proj'](joint).reshape(1,-1,8,128))
            v=ops[att+'v_proj'](joint).reshape(1,-1,8,128)
            q=self.rope(q.transpose(0,2,1,3),offset=c.offset+context.shape[1])
            k=self.rope(k.transpose(0,2,1,3),offset=c.offset)
            k,v=c.update_and_fetch(k,v.transpose(0,2,1,3))
            c.trim(count)
            a=mx.fast.scaled_dot_product_attention(q,k,v,scale=128**-.5)
            h=h+ops[att+'o_proj'](a.transpose(0,2,1,3).reshape(1,count,4096))
            z=ops[base+'post_attention_layernorm'](h)
            up=ops[base+'mlp.up_proj'](z)
            gate=ops[base+'mlp.gate_proj'](z)
            h=h+ops[base+'mlp.down_proj'](nn.silu(gate)*up)
        logits=self.model.lm_head(ops['norm'](h[:,1:]))
        return np.array(mx.argmax(logits[0],axis=-1),dtype=np.int32)

    def encode(self,text):
        return self.tok.apply_chat_template([dict(role='user',content=text)],add_generation_prompt=True,enable_thinking=False)

    def greedy(self,ids,n):
        seq=[]
        for token,_ in generate_step(mx.array(ids),self.model,max_tokens=n):
            seq.append(token)
            if token==self.eos:break
        return seq

    def generate(self,ids,n,k):
        if not ids or not 1<=n or not 1<=k<=5 or len(ids)+n>4096:raise ValueError('unsupported request')
        self.calls=0
        self.cache=make_prompt_cache(self.model)
        self.dc=[KVCache() for _ in range(5)]
        feats=[]
        for i in range(0,len(ids)-1,2048):
            _,feat=self.target(ids[i:min(len(ids)-1,i+2048)],True)
            feats.append(feat)
        first,last=self.target(ids[-1:])
        seq=[int(first[0])]
        feat=mx.concatenate(feats+[last],1)
        steps=hits=proposed=0
        while len(seq)<n and seq[-1]!=self.eos:
            width=min(k,n-len(seq)-1)
            guess=self.draft(seq[-1],feat,width) if width else np.empty(0,dtype=np.int32)
            actual,feat=self.target([seq[-1]]+guess.tolist())
            keep=self.lib.commit_count(width,guess.ctypes.data,actual.ctypes.data,self.eos)
            reject=width+1-keep
            if reject and trim_prompt_cache(self.cache,reject)!=reject:raise RuntimeError('KV rollback failed')
            steps+=1
            proposed+=width
            hits+=keep-1
            pending=actual[:keep].tolist()
            seq.extend(pending)
            feat=feat[:,:keep]
        self.stats=dict(steps=steps,hits=hits,proposed=proposed,calls=self.calls)
        return seq
