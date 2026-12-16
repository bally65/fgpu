#!/bin/zsh
# Replay draft requests captured from a fixed, non-private prompt.
set -eu
prefix=${1:A}
cd ${0:A:h}
mkdir -p ${prefix:h}
py=${PY:-../qwen3/.venv/bin/python}
[[ -x $py ]] || py=python3
draft=${DRAFT:-}
if [[ -z $draft ]];then
  dirs=(${HF_HOME:-$HOME/.cache/huggingface}/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots/*/model.safetensors(N))
  (( ${#dirs} == 1 )) || exit 1
  draft=${dirs[1]:h}
fi
xcrun xctrace record --template 'Core ML' --no-prompt --time-limit 25s --output "$prefix.trace" --env "FG_HEAD=$PWD/head.mlmodelc" --env FG_SERIAL=0 --target-stdin "$prefix.in" --target-stdout "$prefix.out" --launch -- "$PWD/split" "$draft" 4104 --worker || [[ -d "$prefix.trace" ]]
for key in ane-hw-intervals metal-gpu-intervals; do
  xcrun xctrace export --input "$prefix.trace" --xpath "/trace-toc/run[@number=\"1\"]/data/table[@schema=\"$key\"]" >"$prefix-$key.xml"
done
"$py" overlap.py "$prefix" head >"$prefix.json"
