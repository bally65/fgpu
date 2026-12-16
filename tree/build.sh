#!/bin/zsh
set -eu
cd ${0:A:h}
mkdir -p build
export MACOSX_DEPLOYMENT_TARGET=27.2
./siblings.sh
sed -e 's/qwen_kernels.metallib/pair.metallib/g' -e '/^    pso_verify =/i\
    pair_qk=make_pso("k_sibling_qk"); pair_attn=make_pso("k_sibling_attn")
' -e 's/call use_pso(pso_qk4)/call use_pso(merge(pair_qk,pso_qk4,siblings))/g;s/call use_pso(pso_attn1h)/call use_pso(merge(pair_attn,pso_attn1h,siblings))/g' -e '/^  logical :: external_ffn/i\
  logical :: branching=.false.,siblings=.false.\
  type(c_ptr) :: pair_qk,pair_attn\
  integer :: second_child\
  integer :: top(2),ane_mask\
  real :: margin
' -e '/^  subroutine verify(ids/i\
  include "draft.inc"
' -e '/^       if (want_logits) then$/a\
          if(branching) then\
             call branch_scores()\
             call objc_autoreleasePoolPop(pool)\
             return\
          end if
' -e 's/^        call worker()$/        call grow()/' ../qwen3/qwen3gpu.f90 >build/draft.f90
[[ $(grep -c 'call branch_scores()' build/draft.f90) == 1 ]]
grep -q 'call grow()' build/draft.f90
clang -O3 -fobjc-arc -c bridge.m -o build/bridge.o
gfortran -O3 -J build -I. -I../qwen3 ../qwen3/no_core.f90 ../compiler/objc_rt.f90 ../qwen3/tokenizer.f90 build/draft.f90 build/bridge.o -licucore -framework CoreML -framework Metal -framework Foundation -o build/grow
mv build/grow grow
gfortran -O3 -J build -dynamiclib tree.f90 -o tree.dylib
