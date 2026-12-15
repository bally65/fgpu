# chat.py — 問 FORTRAN 引擎一個問題：Python 只負責切字與把 token 還原成文字，運算全在引擎裡
# 用法：python3 chat.py <模型資料夾> "<問題>" [最多生成幾個 token，預設 200]
#   模型資料夾可以含萬用字元，例如 "~/.cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots/*"
#   問題換成 "$(cat long_prompt.txt)"、生成 1 個 token，就是 README 讀 prompt 速度的量法
import os, re, sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from transformers import AutoTokenizer
import engine
if len(sys.argv) < 3: sys.exit(__doc__ or "用法：python3 chat.py <模型資料夾> \"<問題>\" [最多生成幾個 token]")
model = engine.find_model(sys.argv[1])
new = int(sys.argv[3]) if len(sys.argv) > 3 else 200
tok = AutoTokenizer.from_pretrained(model)
ids = tok.apply_chat_template([{"role": "user", "content": sys.argv[2]}], add_generation_prompt=True, enable_thinking=False)
gen, _, err = engine.run(model, ids, new, timed=True)
print("回答：", tok.decode(gen, skip_special_tokens=True).strip())
for line in err.splitlines():
    if line.startswith("["): print(line)
m = re.search(r"(\d+)\s+maximum resident set size", err)
if m: print(f"[最高記憶體 {int(m.group(1))/2**30:.1f} GB]")
