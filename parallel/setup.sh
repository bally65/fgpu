#!/bin/zsh
# Rebuild inside the project. The baseline fgpu binaries are independent.
set -eu
cd ${0:A:h}
py=${CORE_PY:-../ane/.venv/bin/python}
[[ -x "$py" ]] || py=python3
./build.sh
./build_head.sh
if [[ ! -f ../qwen3/qwen_kernels.metallib ]];then
  ../qwen3/build_m5.sh
fi
draft=${DRAFT:-}
if [[ -z $draft ]];then
  dirs=(${HF_HOME:-$HOME/.cache/huggingface}/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots/*/model.safetensors(N))
  (( ${#dirs} == 1 )) || { echo "Set DRAFT to the 0.6B model directory";exit 1; }
  draft=${dirs[1]:h}
fi
scratch=$(mktemp -d "$PWD/build/convert.XXXXXX")
if [[ ! -d head.mlmodelc ]];then
  "$py" export_head.py "$draft" "$scratch/head.mlpackage"
  xcrun coremlcompiler compile "$scratch/head.mlpackage" .
fi
if [[ ${1:-} != --head-only ]];then
  "$py" weights.py models/model.safetensors
  if [[ ! -d early.mlmodelc ]];then
    "$py" export_fc.py models/model.safetensors "$scratch/early.mlpackage"
    xcrun coremlcompiler compile "$scratch/early.mlpackage" .
  fi
fi
