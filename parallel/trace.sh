#!/bin/zsh
# Usage: ./trace.sh /absolute/path/for/new/run [ane|serial] [k]
set -eu
prefix=${1:A}
mode=${2:-ane}
k=${3:-2}
cd ${0:A:h}
py=${PY:-../qwen3/.venv/bin/python}
[[ -x $py ]] || py=$(command -v python3)
py=${py:a}
mkdir -p ${prefix:h}
xcrun xctrace record --template 'Core ML' --no-prompt --time-limit 40s --output "$prefix.trace" --env HF_HUB_OFFLINE=1 --launch -- "$py" "$PWD/run.py" '用三句話說明為什麼雨後有時會出現彩虹。' --mode "$mode" -n 64 -k "$k"
for key in ane-hw-intervals metal-gpu-intervals; do
  xcrun xctrace export --input "$prefix.trace" --xpath "/trace-toc/run[@number=\"1\"]/data/table[@schema=\"$key\"]" >"$prefix-$key.xml"
done
"$py" overlap.py "$prefix" >"$prefix.json"
