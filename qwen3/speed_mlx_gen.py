# MLX GPU 純生成速度（不含讀 prompt），用 mlx_lm 自己回報的數字，和 FORTRAN 版同一個問題、同樣 150 個 token 上限
import sys, glob, os
from mlx_lm import load, stream_generate
model, tok = load(glob.glob(os.path.expanduser(sys.argv[1]))[0])
ids = tok.apply_chat_template([{"role":"user","content":"請用三句話解釋為什麼天空是藍色的。"}], add_generation_prompt=True, enable_thinking=False)
for _ in stream_generate(model, tok, ids, max_tokens=5): pass      # 暖機
for r in stream_generate(model, tok, ids, max_tokens=150): last = r
print(f"MLX 純生成 {last.generation_tokens} 個 token：{last.generation_tps:.1f} token/秒，讀 prompt {last.prompt_tps:.1f} token/秒")
