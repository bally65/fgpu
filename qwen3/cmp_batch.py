# cmp_batch.py — 整批讀 prompt vs 逐字讀 prompt：同一個引擎跑兩次，比 logits 與生成的字（不載入 MLX，省記憶體）
# 用法：python3 cmp_batch.py <模型資料夾> <prompt 檔> <生成幾個 token>
import itertools, os, sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
from transformers import AutoTokenizer
import engine
if len(sys.argv) < 4: sys.exit("用法：python3 cmp_batch.py <模型資料夾> <prompt 檔> <生成幾個 token>")
model = engine.find_model(sys.argv[1])
prompt = open(sys.argv[2]).read(); n_gen = int(sys.argv[3])
tok = AutoTokenizer.from_pretrained(model)
ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False)
print(f"prompt {len(ids)} 個 token")
res = {}
for mode in ["batch", "nobatch"]:
    env = dict(os.environ); env.pop("QG_NOBATCH", None)
    if mode == "nobatch": env["QG_NOBATCH"] = "1"
    toks, logits, err = engine.run(model, ids, n_gen, want_logits=True, env=env)
    print(f"  {mode:8s}", " ".join(l for l in err.splitlines() if "讀 prompt" in l))
    res[mode] = (toks, logits)
(ta, la), (tb, lb) = res["batch"], res["nobatch"]
print(f"logits 最大差 {np.abs(la - lb).max():.2e}（範圍 {lb.min():.1f}～{lb.max():.1f}）")
print("前 5 名 整批:", np.argsort(-la)[:5].tolist(), " 逐字:", np.argsort(-lb)[:5].tolist())
same = sum(1 for _ in itertools.takewhile(lambda p: p[0] == p[1], zip(ta, tb)))
print(f"生成 token 一致：{same}/{max(len(ta), len(tb))}")
print("整批生成：", tok.decode(ta)[:80])
