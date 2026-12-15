#!/bin/zsh
# bench.sh — 重現 README 的速度表：同一時段交替跑 fgpu 與 MLX，各 3 輪
# 用法：PY=<有 transformers、mlx_lm 的 python> [ROUNDS=3] ./bench.sh <模型資料夾>
#   讀 prompt：long_prompt.txt（Qwen3 切字後 2596 個 token）、只生成 1 個 token
#   生成：「請用三句話解釋為什麼天空是藍色的。」、最多 150 個 token（遇到結束字就停，實際字數兩邊各自印出）
#   fgpu 的數字是引擎自己印的 [讀 prompt …]／[生成 …]；MLX 的數字是 mlx_lm.stream_generate 回報的 prompt_tps／generation_tps
#   量之前先確認沒開低耗電模式（pmset -g | grep lowpower），也避免同時有視訊通話等 GPU 負載
set -e
cd ${0:A:h}
PY=${PY:-python3}; M=$1
[[ -n $M ]] || { echo "用法：PY=<python> ./bench.sh <模型資料夾>"; exit 1; }
Q='請用三句話解釋為什麼天空是藍色的。'
for r in $(seq ${ROUNDS:-3}); do
  echo "== 第 $r 輪"
  $PY chat.py "$M" "$(cat long_prompt.txt)" 1 | grep '讀 prompt' | sed 's/^/fgpu /'
  $PY speed_prefill.py "$M" long_prompt.txt
  $PY chat.py "$M" "$Q" 150 | grep '生成' | sed 's/^/fgpu /'
  $PY speed_mlx_gen.py "$M"
done
