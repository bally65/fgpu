import sys
# gen_glu.py — 產生 k_qmm_gluh：gate、up 兩個 4-bit 矩陣乘＋SiLU 閘門融合成一個核心，放進或替換 qwen_kernels.f90 裡的那一段
#   輸出 = half( silu(x·Wgᵀ) · (x·Wuᵀ) )，取代「k_qmm3h(gate) → k_qmm3h(up) → k_silu_mulh」三次派工；
#   gate、up 的中間結果不寫回記憶體。
# 群組 = TM 字 × TN 個輸出維度（預設 128×32：每列權重用在 128 個字上，解壓量對乘法量減半）；tg_w 放 2·TN 列權重（gate 在前、up 在後），存 half。
# 4 個 SIMD 群組排成 2×2，每個負責 32 字 × 32 輸出：同一條執行緒的 gate 累加 c?_0 和 up 累加 c?_1 元素位置一一對應，
# 收尾直接在暫存器裡算 fg_nax_glu。和 gen_qmm3.py --bk64 --bt --ks 2 --wun --al --xhalf 同一套寫法。
# 用法：python3 gen_glu.py [--tm 128 --tn 32 --sw 8]（預設就是這組；--tm 64 --tn 64 是舊版）；會同步改寫 qwen3gpu.f90 的 glu_bn／glu_bm
import re

BK, P = 64, 68                         # 每輪 64 個輸入維度；tg_w 每列 68 個 half（多 4 格，對齊 8 bytes）
TM = int(sys.argv[sys.argv.index('--tm') + 1]) if '--tm' in sys.argv else 128   # 群組負責幾個字（64 或 128）
TN = int(sys.argv[sys.argv.index('--tn') + 1]) if '--tn' in sys.argv else 32   # 群組負責幾個輸出（64 或 32）；tg_w 放 gate TN 列＋up TN 列
assert (TM, TN) in ((64, 64), (128, 32)), '目前支援 64×64、128×32'
SW = int(sys.argv[sys.argv.index('--sw') + 1]) if '--sw' in sys.argv else (8 if TM == 128 else 0)   # 分組排序（同 gen_qmm3.py --sw）：每 SW 個字區塊一起掃過所有輸出區塊
NSN = TN // 32                          # SIMD 群組排成 (TM/32) × NSN，每個負責 32 字 × 32 輸出（gate＋up）
R = 2*TN; TPR = 128 // R; NWT = 8 // TPR  # tg_w 列數、每列幾條執行緒解壓、每條執行緒幾個字（每字 8 個值）
NAME = 'k_qmm_gluh'
L = []
a = L.append
a("! gate／up 4-bit 矩陣乘＋SiLU 閘門融合（神經加速器）［gen_glu.py 產生］：yout = half(silu(x·Wgᵀ)·(x·Wuᵀ))")
a(f"! 群組負責 {TM} 字 × {TN} 個輸出（gen_glu.py --tm {TM} --tn {TN} --sw {SW}）；tg_w 0–{TN-1} 列放 gate、{TN}–{2*TN-1} 列放 up（half）。dims = [n_in, n_out, 字數]")
a(f"! 每列由 {TPR} 條執行緒解壓，各 {NWT} 個字（{8*NWT} 個輸入維度）；lid < {TN*TPR} 讀 gate、其餘讀 up（每個 SIMD 群組內一致，不分歧）。SIMD 群組排成 {TM//32}×{NSN}，各 32 字 × 32 輸出")
a(f"subroutine {NAME}(gid, pkg, scg, big, pku, scu, biu, xin, yout, dims) bind(C)")
a("  use iso_c_binding\n  implicit none\n  include 'fgpu.inc'\n  integer(c_int), value :: gid")
a("  integer(c_int) :: pkg(0:*), scg(0:*), big(0:*), pku(0:*), scu(0:*), biu(0:*), dims(0:*)")
a("  integer(c_short) :: xin(0:*), yout(0:*)")
a(f"  integer(c_short), save :: tg_w({R*P})")
a("  integer(c_int) :: n_in, n_out, ntk, nw, ngrp, lid, sg, sr, sc, o0, t0, k0, row, wsub, sw, bw, kk")
if SW: a("  integer(c_int) :: ntx, nty, lin, gb, gw")
a("  integer(c_int) :: " + ", ".join(f"w{w}" for w in range(NWT)))
a("  real(c_float) :: sv, bv, a0, a1, b0, b1, c0_0, c1_0, c0_1, c1_1")
a("  n_in = dims(0); n_out = dims(1); ntk = dims(2)\n  nw = n_in / 8; ngrp = n_in / 64\n  lid = fg_lid_x(); sg = fg_sgid()")
if SW: a(f"""  sr = (sg / {NSN})*32; sc = mod(sg, {NSN})*32
  ! 分組排序：每 {SW} 個字區塊一組、組內字區塊先變，再換下一個輸出區塊（權重比快取大時少讀幾次）
  ntx = fg_ntg_x(); nty = fg_ntg_y()                 ! 照實際派工的格數（不從 dims 推，兩者不一致時也不會除以零）
  lin = fg_tgid_y()*ntx + fg_tgid_x()
  gb = lin / ({SW}*ntx); gw = min({SW}, nty - gb*{SW})
  lin = lin - gb*{SW}*ntx
  o0 = (lin / gw)*{TN}; t0 = (gb*{SW} + mod(lin, gw))*{TM}""")
else: a(f"  sr = (sg / {NSN})*32; sc = mod(sg, {NSN})*32\n  o0 = fg_tgid_x()*{TN}; t0 = fg_tgid_y()*{TM}")
a("  c0_0 = fg_nax_zero(); c1_0 = fg_nax_zero(); c0_1 = fg_nax_zero(); c1_1 = fg_nax_zero()")
if TPR == 1: a("  row = o0 + mod(lid, 64)\n  wsub = lid*68 + 1")
else: a(f"  row = o0 + mod(lid/{TPR}, {TN})\n  wsub = (lid/{TPR})*{P} + mod(lid, {TPR})*{8*NWT} + 1")
a(f"  do k0 = 0, n_in - 1, {BK}")
a("     ! 搬權重：第 lid 列（gate 或 up 的第 row 列），64 個 4-bit 值解壓成 half")
for nm, pk, sc_, bi in (('gate', 'pkg', 'scg', 'big'), ('up', 'pku', 'scu', 'biu')):
    a(f"     if (lid < {TN*TPR}) then" if nm == 'gate' else "     else")
    a(f"        sw = {sc_}((row*ngrp + k0/64)/2); bw = {bi}((row*ngrp + k0/64)/2)")
    wo = f" + mod(lid, {TPR})*{NWT}" if TPR > 1 else ""
    for w0_ in range(0, NWT, 4): a("        " + "; ".join(f"w{w} = {pk}(row*nw + k0/8{wo} + {w})" for w in range(w0_, min(w0_ + 4, NWT))))
a("     end if")
a("""     if (mod(k0/64, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     sv = transfer(sw, 1.0_c_float); bv = transfer(bw, 1.0_c_float)""")
for w in range(NWT):
    for e in range(8):
        a(f"     tg_w(wsub + {w*8 + e}) = fg_f2h(sv*real(iand(shiftr(w{w}, {4*e}), 15), c_float) + bv)")
a("     call fg_barrier()")
a(f"     do kk = 0, {BK-1}, 32")
for q in range(2):
    kq = "kk + 16" if q else "kk"
    a(f"        a0 = fg_nax_load_a_h_al(xin((t0 + sr)*n_in + k0 + {kq}), n_in)")
    a(f"        a1 = fg_nax_load_a_h_al(xin((t0 + sr + 16)*n_in + k0 + {kq}), n_in)")
    a(f"        b0 = fg_nax_load_bt_h_al(tg_w(sc*{P} + {kq} + 1), {P})")
    a(f"        b1 = fg_nax_load_bt_h_al(tg_w(({TN} + sc)*{P} + {kq} + 1), {P})")
    a("        c0_0 = fg_nax_mma_bt(a0, b0, c0_0); c1_0 = fg_nax_mma_bt(a1, b0, c1_0)")
    a("        c0_1 = fg_nax_mma_bt(a0, b1, c0_1); c1_1 = fg_nax_mma_bt(a1, b1, c1_1)")
a("     end do\n     call fg_barrier()\n  end do")
a("  c0_0 = fg_nax_glu(c0_0, c0_1); c1_0 = fg_nax_glu(c1_0, c1_1)")
a("  call fg_nax_store_h(c0_0, yout((t0 + sr)*n_out + o0 + sc), n_out)")
a("  call fg_nax_store_h(c1_0, yout((t0 + sr + 16)*n_out + o0 + sc), n_out)")
a("end subroutine")
src = "\n".join(L) + "\n"

k = open('qwen_kernels.f90').read()
key = f'subroutine {NAME}('
if key in k:                               # 換掉舊的（連同上面的註解行）
    s0 = k.index(key); e0 = k.index('end subroutine', s0) + len('end subroutine\n')
    while True:
        p = k.rfind('\n', 0, s0 - 1)
        if k[p + 1:s0].startswith('!'): s0 = p + 1
        else: break
    k = k[:s0] + src + k[e0:]
else:
    k = k.rstrip('\n') + '\n\n' + src
open('qwen_kernels.f90', 'w').write(k)
h = open('qwen3gpu.f90').read()           # 主程式的派工常數跟著改（避免核心和派工對不上）
h2 = re.sub(r'integer, parameter :: glu_bn = \d+, glu_bm = \d+', f'integer, parameter :: glu_bn = {TN}, glu_bm = {TM}', h)
assert h2.count(f'glu_bn = {TN}, glu_bm = {TM}') == 1, '找不到 qwen3gpu.f90 的 glu_bn／glu_bm'
open('qwen3gpu.f90', 'w').write(h2)
print(f'{NAME}：{TM} 字 × {TN} 輸出（gate＋up），tg_w half {R*P}')
