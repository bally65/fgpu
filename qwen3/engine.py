# engine.py — chat.py／check.py／cmp_batch.py 共用：找模型資料夾、呼叫 FORTRAN 引擎、讀 logits
# 引擎失敗時印出完整錯誤並結束（不吞錯、不沿用上一次留下的 logits 檔）
import glob, os, subprocess, sys, tempfile
import numpy as np

EOS = (151645, 151643)   # Qwen3 的 <|im_end|>、<|endoftext|>

def find_model(arg):
    hits = sorted(glob.glob(os.path.expanduser(arg)))
    if not hits:
        sys.exit(f"找不到模型資料夾：{arg}\n（例如 ~/.cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots/*）")
    if not os.path.isfile(os.path.join(hits[0], "model.safetensors")):
        sys.exit(f"{hits[0]} 裡沒有 model.safetensors（引擎只讀單一檔案的 MLX 4-bit 模型）")
    return hits[0]

def engine_path():
    return os.environ.get("ENGINE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen3gpu"))

def prompt_input(ids):
    return f"{len(ids)}\n" + " ".join(map(str, ids)) + "\n"

def run(model, ids, n_new, want_logits=False, env=None, timed=False):
    """回傳 (生成的 token, logits 或 None, stderr)。引擎結束碼不是 0 就印出 stderr 並結束。"""
    cmd = [engine_path(), model, str(n_new)]
    path = None
    if want_logits:
        fd, path = tempfile.mkstemp(suffix=".bin"); os.close(fd); os.remove(path)
        cmd.append(path)
    if timed: cmd = ["/usr/bin/time", "-l"] + cmd
    r = subprocess.run(cmd, input=prompt_input(ids), capture_output=True, text=True, env=env)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        sys.exit(f"引擎失敗（結束碼 {r.returncode}）：{' '.join(cmd)}")
    toks = [int(x) for x in r.stdout.split()]
    logits = None
    if want_logits:
        if not os.path.exists(path):
            sys.exit("引擎沒有寫出 logits 檔")
        logits = np.fromfile(path, dtype=np.float32); os.remove(path)
    return toks, logits, r.stderr
