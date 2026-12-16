#!/bin/zsh
# Compile additional Fortran entry points from the two half-KV kernels.
set -eu
cd ${0:A:h}
export MACOSX_DEPLOYMENT_TARGET=27.2
if ! xcrun metal --version >/dev/null 2>&1; then
  bins=(/var/run/com.apple.security.cryptexd/mnt/*Metal*/Metal.xctoolchain/usr/bin(N))
  (( ${#bins} == 1 )) || exit 1
  export METAL_BIN=$bins[1] SDKROOT=$(xcrun --sdk macosx --show-sdk-path)
fi
src=../qwen3/qwen_kernels.f90
mkdir -p build
cat "$src" >build/pair.f90
# Physical KV rows differ, but siblings have the same RoPE position.
sed -n '/^subroutine k_qk_prep4h(/,/^end subroutine/p' "$src" | sed 's/k_qk_prep4h/k_sibling_qk/;s/co = tt\*64 + ll/co = ll/' >>build/pair.f90
# Read the common prefix in the same order, then only this node's KV row.
sed -n '/^subroutine k_attn1h(/,/^end subroutine/p' "$src" | sed 's/k_attn1h/k_sibling_attn/;s/ntok = dims(3) + tt/ntok = dims(3)/; /kb = it\*nkvd + ikv\*hd + lane\*4/a\
     if (it == ntok-1) kb = kb + tt*nkvd
' >>build/pair.f90
grep -q 'kb = kb + tt\*nkvd' build/pair.f90
../compiler/fgpu build/pair.f90
cp build/pair.metallib pair.metallib
