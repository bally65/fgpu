#!/bin/zsh
# Make a separate worker from the same fgpu source, without replacing the
# existing binary. The inserted branch is restricted to single-token drafts.
set -eu
cd ${0:A:h}
mkdir -p build
export MACOSX_DEPLOYMENT_TARGET=27.2
sed -e '/^  logical :: external_ffn/i\
  logical :: split_enabled=.false.,serialize_head=.false.
' -e '/^  subroutine verify(ids/i\
  include "head.inc"
' -e '/^       if (want_logits) then$/a\
          if (split_enabled.and.lanes==1.and.amax_slot==0) then\
             call split_head()\
             call objc_autoreleasePoolPop(pool)\
             return\
          end if
' -e '/^        call worker()/i\
        block\
           interface\
             integer(c_int) function head_load(path) bind(c)\
               import\
               character(c_char) :: path(*)\
             end function\
           end interface\
           call get_environment_variable("FG_HEAD",arg)\
           if (head_load(trim(arg)//c_null_char)/=0) error stop "load head"\
           split_enabled=.true.\
           call get_environment_variable("FG_SERIAL",arg)\
           serialize_head=arg=="1"\
        end block
' ../qwen3/qwen3gpu.f90 >build/split.f90
[[ $(grep -c 'call split_head()' build/split.f90) == 1 ]]
clang -O3 -fobjc-arc -c head.m -o build/head.o
gfortran -O2 -I. -I../qwen3 -J build ../qwen3/no_core.f90 ../compiler/objc_rt.f90 ../qwen3/tokenizer.f90 build/split.f90 build/head.o -licucore -framework CoreML -framework Metal -framework Foundation -o split
ln -sf ../qwen3/qwen_kernels.metallib qwen_kernels.metallib
