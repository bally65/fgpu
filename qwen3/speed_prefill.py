# MLX GPU 讀長 prompt 的速度（原生精度），只載入 MLX
import sys, glob, os
from mlx_lm import load, stream_generate
model, tok = load(glob.glob(os.path.expanduser(sys.argv[1]))[0])
ids = tok.apply_chat_template([{"role":"user","content":open(sys.argv[2]).read()}], add_generation_prompt=True, enable_thinking=False)
for _ in stream_generate(model, tok, ids[:200], max_tokens=1): pass     # 暖機
for r in stream_generate(model, tok, ids, max_tokens=1): last = r
print(f"MLX 讀 prompt {last.prompt_tokens} 個 token：{last.prompt_tps:.1f} token/秒")
