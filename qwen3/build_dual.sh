#!/bin/zsh
# Instantiate the same Fortran module twice with isolated module variables.
set -eu
cd ${0:A:h}
mkdir -p build
sed '/^program qwen3gpu/,$d' qwen3gpu.f90 > build/target.f90
sed 's/^module qwen_gpu/module draft_gpu/;s/msg_dbl/draft_msg_dbl/g;s/st_gpu/draft_storage/g' build/target.f90 > build/draft.f90
source ./backend.zsh
gfortran -O2 -J build "${backend[@]}" ../compiler/objc_rt.f90 build/target.f90 build/draft.f90 tokenizer.f90 dual.f90 -licucore -framework Metal -framework Foundation -o dual
