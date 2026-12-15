# check.py — 核對：同一段 prompt，FORTRAN 引擎 vs MLX（MLX 整個轉成 float32 當參考）
# 用法：python3 check.py <模型資料夾> "<問題>" [生成幾個 token，預設 40]
#   印出最後一個 prompt 位置的 logits 最大差、前 5 名、貪婪解碼一致的 token 數
#   結束碼：引擎失敗或生成的 token 和 MLX 不完全一致時不是 0
import os, sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, mlx.core as mx
from mlx_lm import load
import engine
if len(sys.argv) < 3: sys.exit("用法：python3 check.py <模型資料夾> \"<問題>\" [生成幾個 token]")
MODEL = engine.find_model(sys.argv[1])
NEW = int(sys.argv[3]) if len(sys.argv) > 3 else 40

model, tok = load(MODEL)
model.set_dtype(mx.float32)
ids = tok.apply_chat_template([{"role": "user", "content": sys.argv[2]}], add_generation_prompt=True, enable_thinking=False)
print(f"prompt {len(ids)} 個 token")

f_out, f_logits, err = engine.run(MODEL, ids, NEW, want_logits=True)       # FORTRAN 引擎
print(err.strip())
m_logits = np.array(model(mx.array([ids]))[0, -1])                          # MLX 參考
if f_logits.shape != m_logits.shape:
    sys.exit(f"logits 長度不符：引擎 {f_logits.shape}、MLX {m_logits.shape}")
seq = list(ids); m_out = []
for _ in range(NEW):
    nxt = int(mx.argmax(model(mx.array([seq]))[0, -1]))
    m_out.append(nxt); seq.append(nxt)
    if nxt in engine.EOS: break

diff = np.abs(f_logits - m_logits)
print(f"logits 最大誤差 {diff.max():.2e}（logits 範圍 {m_logits.min():.1f}～{m_logits.max():.1f}）")
print("前 5 名  FORTRAN:", np.argsort(-f_logits)[:5].tolist())
print("前 5 名  MLX    :", np.argsort(-m_logits)[:5].tolist())
same = sum(a == b for a, b in zip(f_out, m_out))
print(f"生成 token 一致：{same}/{max(len(f_out), len(m_out))}")
print("FORTRAN 生成：", tok.decode(f_out))
if f_out != m_out:
    print("MLX     生成：", tok.decode(m_out))
    sys.exit(1)
