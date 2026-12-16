"""Hold the 8B greedy output fixed and isolate the effect of prompt splitting."""
import sys
import mlx.core as mx
from mlx_lm import load,stream_generate
from mlx_lm.models.cache import make_prompt_cache
target,tok=load(sys.argv[1])
ids=tok.apply_chat_template([dict(role="user",content="請用三句話解釋為什麼天空是藍色的。")],add_generation_prompt=True,enable_thinking=False)
ref=[r.token for r in stream_generate(target,tok,ids,max_tokens=96)]
for init in ['split','full']:
 for n in [1,3,5]:
    c=make_prompt_cache(target)
    start=len(ids)-(init=='split')
    seq=ids+ref
    l=target(mx.array([seq[:start]]),cache=c)
    mx.eval(l)
    ls=[l[0,-1:]] if init=='full' else []
    for i in range(start,len(seq)-1,n):
        l=target(mx.array([seq[i:min(i+n,len(seq)-1)]]),cache=c)[0]
        mx.eval(l);ls.append(l)
    logits=mx.concatenate(ls)
    pred=mx.argmax(logits-mx.logsumexp(logits,axis=-1,keepdims=True),axis=-1).tolist()
    if init=='split' and n==1:base=logits
    print(init,n,'mismatch',[(i+1,x,y) for i,(x,y) in enumerate(zip(ref,pred)) if x!=y][:6], 'max',mx.max(mx.abs(base-logits)).item(),'at73',logits[72,[118341,117518]].tolist(),flush=True)
