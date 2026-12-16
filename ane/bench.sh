#!/bin/zsh
set -eu
export MACOSX_DEPLOYMENT_TARGET=27.2
cd ${0:A:h}
mkdir -p build
clang -fobjc-arc -O2 -c bridge.m -o build/bridge.o
gfortran -O2 -J build ../qwen3/core_adapter.f90 bench.f90 build/bridge.o -framework CoreML -framework Foundation -o build/bench
build/bench "$PWD/tanh.mlmodelc"
