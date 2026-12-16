#!/bin/zsh
set -eu
prefix=${1:A}
cd ${0:A:h}
mkdir -p ${prefix:h}
py=${PY:-../qwen3/.venv/bin/python}
[[ -x $py ]] || py=$(command -v python3)
py=${py:a}
xcrun xctrace record --template 'Core ML' --no-prompt --time-limit 35s --output "$prefix.trace" --env HF_HUB_OFFLINE=1 --launch -- "$py" "$PWD/run.py" '用三句話說明為什麼雨後有時會出現彩虹。' --mode 6 -n 64 --fast --log "$prefix.nodes.json"
for key in ane-hw-intervals metal-gpu-intervals; do
  xcrun xctrace export --input "$prefix.trace" --xpath "/trace-toc/run[@number=\"1\"]/data/table[@schema=\"$key\"]" >"$prefix-$key.xml"
done
"$py" evidence.py "$prefix" >"$prefix.json"
