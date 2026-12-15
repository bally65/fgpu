#!/bin/zsh
# run_tests.sh — 編譯所有測試核心與主程式，在 GPU 上跑，和 CPU 答案比對
# 需要：Apple Silicon Mac、Xcode 命令列工具（xcrun metal）、flang、gfortran；神經加速器測試需要 M5（Metal 4）
# edge.f90 是翻譯器的邊角案例，只檢查能不能編譯成功；快速版數學函式（FGPU_FAST=1）只印誤差、不判定
set -e
cd ${0:A:h}
F=../fgpu
mkdir -p build
M5=0; [[ $(sysctl -n machdep.cpu.brand_string) == *M5* ]] && M5=1
for k in saxpy matvec math nn simd mat edge; do $F kernels/$k.f90 >/dev/null; done
(( M5 )) && $F kernels/nax.f90 >/dev/null
FGPU_FAST=1 $F kernels/math_fast.f90 >/dev/null
for t in saxpy matvec unary nn simd mat; do
  gfortran -O2 -J build ../objc_rt.f90 run_$t.f90 -framework Metal -framework Foundation -o build/run_$t
done
(( M5 )) && gfortran -O2 -J build ../objc_rt.f90 run_nax.f90 -framework Metal -framework Foundation -o build/run_nax
fails=0
run() { echo "== $*"; if ! "$@"; then echo "!! 失敗：$*"; fails=$((fails+1)); fi }
MATH=(exp log sqrt tanh sin cos tan atan asin acos sinh cosh log10 pow15 atan2 hypot mod modulo nint int floor abs max min sign)
run build/run_saxpy kernels/saxpy.metallib saxpy
run build/run_matvec kernels/matvec.metallib
FG_MAX_ULP=4 run build/run_unary kernels/math.metallib $MATH       # 精確版：每個函式 ≤ 4 ulp
run build/run_unary kernels/math_fast.metallib exp log sqrt tanh sin cos   # 快速版：只印誤差（tanh 在 0 附近可差數萬 ulp，見 docs/PERF_NOTES.zh-TW.md）
run build/run_nn
run build/run_simd
run build/run_mat
if (( M5 )); then run build/run_nax; else echo "（不是 M5：跳過神經加速器測試 run_nax）"; fi
echo "失敗 $fails 項"
exit $fails
