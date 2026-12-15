# gen_qmm.py — 產生 k_qmm2（4-bit 矩陣乘矩陣，矩陣指令版）的變體，替換 qwen_kernels.f90 裡的那一段，
# 並把 qwen3gpu.f90 的 qmm_bn／qmm_bm 改成對應的群組區塊大小
# 用法：python3 gen_qmm.py [TM TN [mode]]
#   TM = 每個 SIMD 群組負責幾個字、TN = 幾個輸出（都是 8 的倍數）；4 個 SIMD 群組排成 2×2，群組區塊 = 2TM 字 × 2TN 輸出
#   mode = full（預設）| noload（不搬權重與 x）| nomma（不做矩陣乘）
import sys, re
TM = int(sys.argv[1]) if len(sys.argv) > 1 else 32
TN = int(sys.argv[2]) if len(sys.argv) > 2 else 32
mode = sys.argv[3] if len(sys.argv) > 3 else 'full'
P = 36                       # 每列 32 個 + 4 格避免記憶庫衝突
RX, RW = 2*TM, 2*TN          # tg_x、tg_w 的列數
assert 128 % RX == 0 and 128 % RW == 0 and RX <= 128 and RW <= 128
TX, TW = 128 // RX, 128 // RW            # 每列幾條執行緒
NX, NWV = 32 // TX, 32 // TW             # 每條執行緒搬幾個值
assert NWV % 8 == 0 and (RX + RW)*P*4 <= 32768
MI, NJ = TM // 8, TN // 8
acc = [f"c{i}_{j}" for i in range(MI) for j in range(NJ)]
comp = ["     do kk = 0, 31, 8"]
for i in range(MI): comp.append(f"        a{i} = fg_mat_load(tg_x((sr + {8*i})*{P} + kk + 1), {P})")
for j in range(NJ): comp.append(f"        b{j} = fg_mat_load_t(tg_w((sc + {8*j})*{P} + kk + 1), {P})")
for i in range(MI):
    for j in range(NJ): comp.append(f"        c{i}_{j} = fg_mat_mma(a{i}, b{j}, c{i}_{j})")
comp.append("     end do")
if mode == 'nomma': comp = []
st = [f"  call fg_mat_store(c{i}_{j}, yout((t0 + sr + {8*i})*n_out + o0 + sc + {8*j}), n_out)" for i in range(MI) for j in range(NJ)]
load = f'''     ! 搬 x：第 lid/{TX} 個字的 {NX} 個輸入維度
     tok = t0 + lid / {TX}
     kp = mod(lid, {TX})*{NX}
     do ee = 0, {NX-1}
        if (tok < ntk) then
           tg_x((lid/{TX})*{P} + kp + ee + 1) = xin(tok*n_in + k0 + kp + ee)
        else
           tg_x((lid/{TX})*{P} + kp + ee + 1) = 0
        end if
     end do
     ! 搬權重：第 lid/{TW} 個輸出的 {NWV//8} 個字（{NWV} 個 4-bit），解壓成 float
     row = o0 + lid / {TW}
     sw = scl((row*ngrp + k0/64)/2); bw = bia((row*ngrp + k0/64)/2)
     if (mod(k0/64, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     sv = transfer(sw, 1.0_c_float); bv = transfer(bw, 1.0_c_float)
     do ww = 0, {NWV//8 - 1}
        wsub = mod(lid, {TW})*{NWV//8} + ww
        word = packed(row*nw + k0/8 + wsub)
        do ee = 0, 7
           tg_w((lid/{TW})*{P} + wsub*8 + ee + 1) = sv*real(iand(shiftr(word, 4*ee), 15), c_float) + bv
        end do
     end do'''
if mode == 'noload':
    load = f'''     if (k0 == 0) then
        do ee = lid, {(RX+RW)*P - 1}, 128
           if (ee < {RX*P}) tg_x(ee + 1) = 0.001
           if (ee < {RW*P}) tg_w(ee + 1) = 0.001
        end do
     end if'''
zl = []
for n in range(0, len(acc), 8): zl.append("  " + "; ".join(f"{c} = fg_mat_zero()" for c in acc[n:n+8]))
decl = []
for n in range(0, len(acc), 16): decl.append("  real(c_float) :: " + ", ".join(acc[n:n+16]))
src = f'''! 4-bit 矩陣乘矩陣，用 GPU 的 8×8 矩陣指令（照 MLX steel GEMM 的分塊方式）［gen_qmm.py 產生：TM={TM} TN={TN} mode={mode}］
! 群組 (輸出區塊, 字區塊)，128 條執行緒 = 4 個 SIMD 群組排成 2×2，群組負責 {RX} 字 × {RW} 輸出，每個 SIMD 群組 {TM}×{TN}
! 每輪 32 個輸入維度：x 搬進 tg_x（字 × 輸入），權重解壓後搬進 tg_w（輸出 × 輸入），每列多留 4 格避免記憶庫衝突
! 權重以轉置載入當作 B（輸入 × 輸出）。輸出列數會補到 {RX} 的倍數（多出來的列是 0 輸入算出的值，呼叫端不用）
! dims = [n_in, n_out, 字數]
subroutine k_qmm2(gid, packed, scl, bia, xin, yout, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), dims(0:*)
  real(c_float) :: xin(0:*), yout(0:*)
  real(c_float), save :: tg_x({RX*P}), tg_w({RW*P})
  integer(c_int) :: n_in, n_out, ntk, nw, ngrp, lid, sg, sr, sc, o0, t0, k0, ee, tok, kp, row, wsub, word, sw, bw, kk, ww
  real(c_float) :: sv, bv, {", ".join(f"a{i}" for i in range(MI))}, {", ".join(f"b{j}" for j in range(NJ))}
{chr(10).join(decl)}
  n_in = dims(0); n_out = dims(1); ntk = dims(2)
  nw = n_in / 8; ngrp = n_in / 64
  lid = fg_lid_x(); sg = fg_sgid()
  sr = (sg / 2)*{TM}; sc = mod(sg, 2)*{TN}
  o0 = fg_tgid_x()*{RW}; t0 = fg_tgid_y()*{RX}
{chr(10).join(zl)}
  do k0 = 0, n_in - 1, 32
{load}
     call fg_barrier()
{chr(10).join(comp)}
     call fg_barrier()
  end do
{chr(10).join(st)}
end subroutine
'''
k = open('qwen_kernels.f90').read()
a = k.index('! 4-bit 矩陣乘矩陣，用 GPU 的 8×8 矩陣指令')
b = k.index('end subroutine', k.index('subroutine k_qmm2(')) + len('end subroutine\n')
open('qwen_kernels.f90', 'w').write(k[:a] + src + k[b:])
h = open('qwen3gpu.f90').read()
h2 = re.sub(r'integer, parameter :: qmm_bn = \d+, qmm_bm = \d+', f'integer, parameter :: qmm_bn = {RW}, qmm_bm = {RX}', h)
assert 'qmm_bn = ' in h2
open('qwen3gpu.f90', 'w').write(h2)
