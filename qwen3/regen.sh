#!/bin/zsh
# regen.sh — 重新產生 qwen_kernels.f90 裡所有由產生器寫的核心（就是引擎現在用的那一組參數）
# 跑完 qwen_kernels.f90 和 qwen3gpu.f90 應該逐位元組不變；要試別的分塊，從這裡的指令改起，改完重跑 build.sh 並比對輸出
set -e
cd ${0:A:h}
python3 gen_qmm.py 32 32                                       # k_qmm2（8×8 矩陣指令版，主程式 qmm_bn／qmm_bm）
python3 gen_qmm3.py 32 32 --bk64 --bt --ks 2 --wun --al        # k_qmm3（神經加速器，x 是 float）
python3 gen_qmm3.py 32 32 --bk64 --bt --xhalf --name k_qmm3h --ks 2 --wun --al --wh --sw 4   # k_qmm3h（預設路徑用的）
python3 gen_attn.py                                            # k_attn_nax
python3 gen_attn.py --hkv --hout                               # k_attn_naxh
python3 gen_attn.py --hkv --hout --qh                          # k_attn_naxqh（預設路徑用的）
python3 gen_glu.py                                             # k_qmm_gluh（128 字 × 32 輸出，分組排序 8）
