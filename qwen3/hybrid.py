"""Qwen3 greedy decoding with interchangeable MLX and fgpu engines."""
import argparse
import os
import subprocess
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from transformers import AutoTokenizer

BINARY = Path(__file__).resolve().with_name('qwen3gpu')
EOS = {151645, 151643}


class FGPU:
    eos = EOS
    def __init__(self, path, capacity):
        env = {k:v for k,v in os.environ.items() if not k.startswith('QG_')}
        self.proc = subprocess.Popen([BINARY, path, str(capacity), '--worker'],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, env=env)
        if self.proc.stdout.readline().strip() != 'READY':
            self.close()
            raise RuntimeError('fgpu initialization failed')

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.proc.stdout.close()

    def call(self, pos, ids, k):
        print(pos, len(ids), k, file=self.proc.stdin)
        print(*ids, file=self.proc.stdin, flush=True)
        ans = list(map(int, self.proc.stdout.readline().split()))
        if len(ans) != (len(ids) if k < 0 else max(1,k)):
            raise RuntimeError('invalid fgpu reply')
        return ans

    def start(self, ids):
        return self.call(0, ids, 0)[0]

    def verify(self, pos, ids):
        return self.call(pos, ids, -1)

    def draft(self, pos, ids, k):
        return self.call(pos, ids, k)


class MLX:
    def __init__(self, path):
        self.model, self.tok = load(path)
        self.eos = set(self.tok.eos_token_ids)

    def predict(self, ids):
        y = self.model(ids[None], cache=self.cache)[0]
        return mx.argmax(y - mx.logsumexp(y, axis=-1, keepdims=True), axis=-1)

    def start(self, ids):
        self.cache = make_prompt_cache(self.model)
        # Match mlx_lm.generate_step: the last prompt token has its own step.
        for i in range(0, len(ids)-1, 2048):
            self.model(mx.array([ids[i:min(i+2048,len(ids)-1)]]), cache=self.cache)
            mx.eval([c.state for c in self.cache])
        return self.predict(mx.array(ids[-1:])).item()

    def rewind(self, pos):
        delta = self.cache[0].offset - pos
        if delta < 0 or (delta and trim_prompt_cache(self.cache, delta) != delta):
            raise RuntimeError('invalid MLX rollback')

    def verify(self, pos, ids):
        self.rewind(pos)
        return self.predict(mx.array(ids)).tolist()

    def draft(self, pos, ids, k):
        self.rewind(pos)
        y = mx.array(ids)
        out = []
        for _ in range(k):
            y = self.predict(y)[-1:]
            mx.async_eval(y)
            out.append(y)
        return mx.concatenate(out).tolist()


def decode(target, draft, ids, limit, k):
    if not ids or limit < 1 or not 0 <= k <= 7:
        raise ValueError('invalid prompt, limit or draft length')
    out = [target.start(ids)]
    base = len(ids)
    cursor = base
    hits = steps = proposed = 0
    if k and len(out)<limit and out[-1] not in target.eos:
        draft.start(ids)
    while len(out)<limit and out[-1] not in target.eos:
        pos = base + len(out) - 1
        width = min(k, limit-len(out)-1)
        guesses = []
        if width:
            # After a full hit the draft still needs its last prediction as input.
            guesses = draft.draft(cursor, out[cursor-base:], width)
            cursor = pos+width
        predictions = target.verify(pos, [out[-1]]+guesses)
        steps += 1
        proposed += width
        for i, tok in enumerate(predictions):
            out.append(tok)
            if tok in target.eos or i==width or tok!=guesses[i]:
                break
            hits += 1
        cursor = min(cursor, base+len(out)-1)
    return out, dict(steps=steps,hits=hits,proposed=proposed)


def open_pair(target_path, draft_path, backend, capacity):
    main, small = (target_path,draft_path) if backend=='mlx' else (draft_path,target_path)
    mlx = MLX(main)
    tok = mlx.tok
    if tok.get_vocab()!=AutoTokenizer.from_pretrained(small).get_vocab():
        raise ValueError('requires matching Qwen3 vocabulary')
    fg = FGPU(small,capacity)
    return (mlx,fg,tok,fg) if backend=='mlx' else (fg,mlx,tok,fg)


def encode(tok, prompt):
    return tok.apply_chat_template([dict(role='user',content=prompt)],
                                   add_generation_prompt=True,enable_thinking=False)


def reference(model,tok,ids,n):
    return [r.token for r in stream_generate(model.model,tok,ids,max_tokens=n)]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('target')
    p.add_argument('draft')
    p.add_argument('prompt')
    p.add_argument('--backend',choices=['mlx','fgpu'],default='mlx')
    p.add_argument('-k',type=int,default=2)
    p.add_argument('-n',type=int,default=96)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    ids=encode(AutoTokenizer.from_pretrained(a.target),a.prompt)
    target,draft,tok,worker=open_pair(a.target,a.draft,a.backend,len(ids)+a.n+8)
    try:
        t=time.perf_counter()
        out,stats=decode(target,draft,ids,a.n,a.k)
        elapsed=time.perf_counter()-t
        if a.check:
            ref=(reference(target,tok,ids,a.n) if a.backend=='mlx' else
                 decode(target,None,ids,a.n,0)[0])
            if out!=ref:
                idx=next((i for i,(x,y) in enumerate(zip(out,ref)) if x!=y),min(len(out),len(ref)))
                raise RuntimeError(f'first mismatch at {idx+1}: {out[idx:idx+1]} vs {ref[idx:idx+1]}')
            print('MATCH',len(ref))
        print(tok.decode(out,skip_special_tokens=True))
        print(stats,len(out)/elapsed,'tok/s including prefill')
    finally:
        worker.close()
