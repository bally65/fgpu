#!/bin/zsh
set -eu
cd ${0:A:h}
mkdir -p build
py=${CORE_PY:-../ane/.venv/bin/python}
[[ -x $py ]] || py=python3
if [[ -z ${DRAFT:-} ]];then
 dirs=(${HF_HOME:-$HOME/.cache/huggingface}/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots/*/model.safetensors(N))
 (( ${#dirs}==1 )) || exit 1
 DRAFT=${dirs[1]:h}
fi
tmp=$(mktemp -d "$PWD/build/export.XXXX")
"$py" export.py "$DRAFT" "$tmp/branches.mlpackage"
xcrun coremlcompiler compile "$tmp/branches.mlpackage" .
