# Sourced by both builds. Set WITH_COREML=0 to omit the optional ObjC adapter.
backend=(no_core.f90)
if [[ ${WITH_COREML:-1} == 1 ]]; then
  clang -O2 -fobjc-arc -c ../ane/bridge.m -o build/bridge.o
  backend=(build/bridge.o -framework CoreML core_adapter.f90)
fi
