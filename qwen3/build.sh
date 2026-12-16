#!/bin/zsh
# build.sh — 編譯 Qwen3 GPU 引擎：GPU 核心（qwen_kernels.f90 → qwen_kernels.metallib）＋主程式（qwen3gpu）
# 需要：Apple M5（核心用到神經加速器、Metal 4）、flang、gfortran、Xcode 命令列工具
set -e
cd ${0:A:h}
../compiler/fgpu qwen_kernels.f90
mkdir -p build
source ./backend.zsh
gfortran -O2 -J build "${backend[@]}" ../compiler/objc_rt.f90 tokenizer.f90 qwen3gpu.f90 -licucore -framework Metal -framework Foundation -o qwen3gpu
echo "完成：./qwen3gpu（旁邊要有 qwen_kernels.metallib）"
./build_dual.sh
