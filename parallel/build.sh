#!/bin/zsh
set -eu
cd ${0:A:h}
export MACOSX_DEPLOYMENT_TARGET=27.2
mkdir -p build
clang -O3 -fobjc-arc -c projection.m -o build/projection.o
gfortran -O3 -J build -dynamiclib pipeline.f90 build/projection.o -framework Foundation -framework CoreML -o pipeline.dylib
