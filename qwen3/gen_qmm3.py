# gen_qmm3.py — 產生 k_qmm3（4-bit 矩陣乘矩陣，用 M5 神經加速器 fg_nax_*），放進或替換 qwen_kernels.f90 裡的那一段，
# 並把 qwen3gpu.f90 的 qmm3_bn／qmm3_bm 改成對應的群組區塊大小
# 用法：python3 gen_qmm3.py SM SN [旗標…]   SM = 每個 SIMD 群組負責幾個字（16 的倍數）、SN = 幾個輸出（32 的倍數）
#   引擎現在用的兩個核心怎麼產生，見 regen.sh（k_qmm3 與 k_qmm3h 共用主程式的 qmm3_bn／qmm3_bm，兩者的 SM、SN 必須相同）
#   4 個 SIMD 群組排成 2×2，群組區塊 = 2SM 字 × 2SN 輸出；每輪 32 個輸入維度（兩次 k=16 的乘法）
import sys, re
if len(sys.argv) < 3 or not sys.argv[1].isdigit() or not sys.argv[2].isdigit():
    sys.exit('用法：python3 gen_qmm3.py SM SN [旗標…]（引擎現用的參數見 regen.sh）')
SM = int(sys.argv[1]); SN = int(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else 'full'   # full | nox（不搬 x）| now（不搬權重）：只用來量時間
XDIRECT = '--xtg' not in sys.argv     # 預設 x 直接從裝置記憶體載入（不經過共享記憶體）
BK = 64 if '--bk64' in sys.argv else 32   # 每輪幾個輸入維度
assert XDIRECT or BK == 32, '--xtg 只支援每輪 32'
XHALF = '--xhalf' in sys.argv          # x 用 half 存（另一個核心 k_tohalf 先轉好），讀取量減半
assert not XHALF or XDIRECT
XPRE = '--xpre' in sys.argv            # x 提早載入：本輪所有 A 塊在解壓權重之前就發出讀取，和解壓、同步重疊
PREF = '--pref' in sys.argv            # 預取：下一輪的權重先讀進暫存器，和本輪計算重疊
P = BK + 4
NAME = sys.argv[sys.argv.index('--name') + 1] if '--name' in sys.argv else 'k_qmm3'   # 核心名字（float 版 k_qmm3、half 版 k_qmm3h）
MMA = 'fg_nax_mma_bt' if '--bt' in sys.argv else 'fg_nax_mma'
AL = '_al' if '--al' in sys.argv else ''   # x、權重載入用不檢查對齊的版本（n_in 是 64 的倍數、tg_w 列寬 68，必定對齊；主程式會檢查 n_in）
WUN = '--wun' in sys.argv              # 權重解壓的兩層小迴圈直接展開寫出（flang 有 -fno-unroll-loops，不會自己展開）
KS = int(sys.argv[sys.argv.index('--ks') + 1]) if '--ks' in sys.argv else 1   # k 迴圈每圈做幾個 16（--ks 2 = 每圈 32，MLX 的做法：比每圈 16 少一點迴圈開銷，又不像全展開那樣暫存器爆掉）
BT = '--bt' in sys.argv                # 權重沿 k 一次讀 4 個（fg_nax_load_bt＋fg_nax_mma_bt，轉置描述子；MLX 的做法）
WH = '--wh' in sys.argv                # 解壓後的權重在 tg_w 存 half（MLX 的做法；GLU 核心也是）：共享記憶體讀寫量減半。神經加速器本來就把 B 轉成 half 再乘 → 結果不變
SW = int(sys.argv[sys.argv.index('--sw') + 1]) if '--sw' in sys.argv else 0   # 分組排序：每 SW 個字區塊一起掃過所有輸出區塊（權重比快取大時，同一塊權重讀一次給 SW 個字區塊用）；0 = 原本的順序
WT = '--wt' in sys.argv                # 權重在 tg_w 用「輸入 × 輸出」存（k 為主），B 用一般載入（可以 4 個一組讀），不用逐個轉置讀
assert not AL or (XDIRECT and BT and not WT and P % 4 == 0), '--al 只支援 x 直接載入＋--bt'
RX, RW = 2*SM, 2*SN
assert not WH or ('--wun' in sys.argv and BT and XDIRECT and not WT and not XPRE and not PREF), '--wh 只支援 --wun＋--bt、x 直接載入'
PN = RW + 4                            # --wt 時 tg_w 每列（一個輸入維度）的長度
assert SM % 16 == 0 and SN % 32 == 0 and 128 % RX == 0 or RX == 128
assert ((0 if XDIRECT else RX) + RW)*P*4 <= 32768, '共享記憶體超過 32KB'
TX = max(1, 128 // RX); NX = 32 // TX * (RX // 128 if RX > 128 else 1)
assert RX <= 128 and RW <= 128 or RW == 256
# 權重：RW 列，每列 32 個值（4 個字）；128 條執行緒
if RW <= 128:
    TW = 128 // RW; NWV = BK // TW; WROWS = 1
else:
    TW = 1; NWV = BK; WROWS = RW // 128
assert NWV % 8 == 0
MI, NJ = SM // 16, SN // 32
NW8 = NWV // 8
TWc = TW
def PFETCH(k):
    return (f"""        row = o0 + lid / {TWc}
        psw = scl((row*ngrp + ({k})/64)/2); pbw = bia((row*ngrp + ({k})/64)/2)
""" + "\n".join(f"        pw{w} = packed(row*nw + ({k})/8 + mod(lid, {TWc})*{NW8} + {w})" for w in range(NW8)))
acc = [f"c{i}_{j}" for i in range(MI) for j in range(NJ)]
L = []
a = L.append
a(f"! 4-bit 矩陣乘矩陣，用 M5 神經加速器（fg_nax_*，一次 16×32×16，half 入 float 累加）［gen_qmm3.py 產生：SM={SM} SN={SN} BK={BK}{' xhalf' if XHALF else ''}］")
a(f"! 群組 (輸出區塊, 字區塊)，128 條執行緒 = 4 個 SIMD 群組排成 2×2，群組負責 {RX} 字 × {RW} 輸出，每個 SIMD 群組 {SM}×{SN}")
a("! 每輪 32 個輸入維度：x 搬進 tg_x（字 × 輸入），權重解壓後搬進 tg_w（輸出 × 輸入），每列多留 4 格；權重用轉置載入當 B")
a(f"! 輸出列數會補到 {RX} 的倍數（多出來的列是 0 輸入算出的值，呼叫端不用）。dims = [n_in, n_out, 字數]")
a(f"subroutine {NAME}(gid, packed, scl, bia, xin, yout, dims) bind(C)")
a("  use iso_c_binding\n  implicit none\n  include 'fgpu.inc'\n  integer(c_int), value :: gid")
if XHALF: a("  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), dims(0:*)\n  integer(c_short) :: xin(0:*)\n  real(c_float) :: yout(0:*)")
else: a("  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), dims(0:*)\n  real(c_float) :: xin(0:*), yout(0:*)")
a(f"  integer(c_short), save :: tg_w({RW*P})" if WH else f"  real(c_float), save :: tg_w({BK*PN if WT else RW*P})" if XDIRECT else f"  real(c_float), save :: tg_x({RX*P}), tg_w({RW*P})")
a("  integer(c_int) :: n_in, n_out, ntk, nw, ngrp, lid, sg, sr, sc, o0, t0, k0, ee, tok, kp, row, wsub, word, sw, bw, kk, ww, rw")
if SW: a("  integer(c_int) :: ntx, nty, lin, gb, gw")
if PREF: a("  integer(c_int) :: psw, pbw, " + ", ".join(f"pw{w}" for w in range(NWV // 8)))
if XPRE: a("  real(c_float) :: sv, bv, " + ", ".join([f"a{i}_{q}" for q in range(BK // 16) for i in range(MI)] + [f"b{j}" for j in range(NJ)]))
else: a("  real(c_float) :: sv, bv, " + ", ".join([f"a{i}" for i in range(MI)] + [f"b{j}" for j in range(NJ)]))
for n in range(0, len(acc), 16): a("  real(c_float) :: " + ", ".join(acc[n:n+16]))
a("  n_in = dims(0); n_out = dims(1); ntk = dims(2)\n  nw = n_in / 8; ngrp = n_in / 64\n  lid = fg_lid_x(); sg = fg_sgid()")
if SW: a(f"""  sr = (sg / 2)*{SM}; sc = mod(sg, 2)*{SN}
  ! 分組排序：群組編號照派工順序（x 先變）重新對應，每 {SW} 個字區塊一組、組內字區塊先變，再換下一個輸出區塊
  ntx = fg_ntg_x(); nty = fg_ntg_y()                 ! 照實際派工的格數（不從 dims 推，兩者不一致時也不會除以零）
  lin = fg_tgid_y()*ntx + fg_tgid_x()
  gb = lin / ({SW}*ntx); gw = min({SW}, nty - gb*{SW})
  lin = lin - gb*{SW}*ntx
  o0 = (lin / gw)*{RW}; t0 = (gb*{SW} + mod(lin, gw))*{RX}""")
else: a(f"  sr = (sg / 2)*{SM}; sc = mod(sg, 2)*{SN}\n  o0 = fg_tgid_x()*{RW}; t0 = fg_tgid_y()*{RX}")
for n in range(0, len(acc), 8): a("  " + "; ".join(f"{c} = fg_nax_zero()" for c in acc[n:n+8]))
if PREF:
    a("  k0 = 0"); a(PFETCH("0").replace("        ", "  "))
a(f"  do k0 = 0, n_in - 1, {BK}")
XL=(f"""     ! 搬 x：合併讀取，相鄰 32 條執行緒讀同一個字的 32 個連續輸入維度；每條執行緒負責 {RX//4} 個字
     do ee = 0, {RX//4 - 1}
        tok = t0 + ee*4 + lid / 32
        kp = mod(lid, 32)
        if (tok < ntk) then
           tg_x((ee*4 + lid/32)*{P} + kp + 1) = xin(tok*n_in + k0 + kp)
        else
           tg_x((ee*4 + lid/32)*{P} + kp + 1) = 0
        end if
     end do""")

NW8 = NWV // 8
assert not (PREF and WROWS != 1), '預取只支援每條執行緒 1 列權重'
if PREF:
    PFV = ", ".join(f"pw{w}" for w in range(NW8))
    WL = (f"""     ! 解壓預取好的權重（第 lid/{TW} 個輸出、{NW8} 個字）到 tg_w
     sw = psw; bw = pbw
     if (mod(k0/64, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     sv = transfer(sw, 1.0_c_float); bv = transfer(bw, 1.0_c_float)
""" + "\n".join(f"""     do ee = 0, 7
        tg_w((lid/{TW})*{P} + (mod(lid, {TW})*{NW8} + {w})*8 + ee + 1) = sv*real(iand(shiftr(pw{w}, 4*ee), 15), c_float) + bv
     end do""" for w in range(NW8)) + "\n")

else:
    WIDX = (f"tg_w((wsub*8 + ee)*{PN} + rw*128 + lid/{TW} + 1)" if WT else f"tg_w((rw*128 + lid/{TW})*{P} + wsub*8 + ee + 1)")
    WL=(f"""     ! 搬權重：每條執行緒 {WROWS} 列，每列第 lid 份的 {NWV//8} 個字（{NWV} 個 4-bit），解壓成 float
     do rw = 0, {WROWS-1}
        row = o0 + rw*128 + lid / {TW}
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
              {WIDX} = sv*real(iand(shiftr(word, 4*ee), 15), c_float) + bv
           end do
        end do
     end do""")
    if WUN:
        assert WROWS == 1 and not WT, '--wun 只支援每條執行緒 1 列、tg_w 以輸出為主'
        WL = (f"""     ! 搬權重（展開版）：每條執行緒 1 列，第 lid 份的 {NWV//8} 個字，解壓成 {'half' if WH else 'float'}
        row = o0 + lid / {TW}
        sw = scl((row*ngrp + k0/64)/2); bw = bia((row*ngrp + k0/64)/2)
        if (mod(k0/64, 2) == 0) then
           sw = shiftl(sw, 16); bw = shiftl(bw, 16)
        else
           sw = iand(sw, -65536); bw = iand(bw, -65536)
        end if
        sv = transfer(sw, 1.0_c_float); bv = transfer(bw, 1.0_c_float)
        wsub = (lid / {TW})*{P} + mod(lid, {TW})*{NWV} + 1
""" + "\n".join(f"        word = packed(row*nw + k0/8 + mod(lid, {TW})*{NWV//8} + {w})\n" + "\n".join((f"        tg_w(wsub + {w*8 + e}) = fg_f2h(sv*real(iand(shiftr(word, {4*e}), 15), c_float) + bv)" if WH else f"        tg_w(wsub + {w*8 + e}) = sv*real(iand(shiftr(word, {4*e}), 15), c_float) + bv") for e in range(8)) for w in range(NWV//8)))

assert not (WT and (PREF or not XDIRECT)), '--wt 目前只支援 x 直接載入、不預取'
if MODE != 'nox' and not XDIRECT: a(XL)
if XPRE:
    a("     ! x 提早載入（和下面的權重解壓、同步重疊）")
    for q in range(BK // 16):
        for i in range(MI): a(f"     a{i}_{q} = fg_nax_load_a{'_h' if XHALF else ''}(xin((t0 + sr + {16*i})*n_in + k0 + {16*q}), n_in)")
if MODE != 'now': a(WL)
a("     call fg_barrier()")
if PREF:
    a(f"     if (k0 + {BK} < n_in) then"); a(PFETCH(f"k0 + {BK}")); a("     end if")
if XPRE:
    for q in range(BK // 16):
        for j in range(NJ): a(f"     b{j} = fg_nax_load_b(tg_w({16*q}*{PN} + sc + {32*j} + 1), {PN})" if WT else (f"     b{j} = fg_nax_load_bt(tg_w((sc + {32*j})*{P} + {16*q} + 1), {P})" if BT else f"     b{j} = fg_nax_load_b_t(tg_w((sc + {32*j})*{P} + {16*q} + 1), {P})"))
        for i in range(MI):
            for j in range(NJ): a(f"     c{i}_{j} = {MMA}(a{i}_{q}, b{j}, c{i}_{j})")
    a("     call fg_barrier()\n  end do")
else:
    a(f"     do kk = 0, {BK-1}, {16*KS}")
    for q in range(KS):
        kq = f"kk + {16*q}" if q else "kk"
        for i in range(MI):
            if XDIRECT: a(f"        a{i} = fg_nax_load_a{'_h' if XHALF else ''}{AL}(xin((t0 + sr + {16*i})*n_in + k0 + {kq}), n_in)")
            else: a(f"        a{i} = fg_nax_load_a(tg_x((sr + {16*i})*{P} + {kq} + 1), {P})")
        for j in range(NJ): a(f"        b{j} = fg_nax_load_b(tg_w(({kq})*{PN} + sc + {32*j} + 1), {PN})" if WT else (f"        b{j} = fg_nax_load_bt{'_h' if WH else ''}{AL}(tg_w((sc + {32*j})*{P} + {kq} + 1), {P})" if BT else f"        b{j} = fg_nax_load_b_t(tg_w((sc + {32*j})*{P} + {kq} + 1), {P})"))
        for i in range(MI):
            for j in range(NJ): a(f"        c{i}_{j} = {MMA}(a{i}, b{j}, c{i}_{j})")
    a("     end do\n     call fg_barrier()\n  end do")

for i in range(MI):
    for j in range(NJ): a(f"  call fg_nax_store(c{i}_{j}, yout((t0 + sr + {16*i})*n_out + o0 + sc + {32*j}), n_out)")
a("end subroutine")
src = "\n".join(L) + "\n"

def splice(k, name, src):     # 換掉 subroutine name（連同緊接在上面的註解行）；沒有就加在最後
    key = f'subroutine {name}('
    if key not in k: return k.rstrip('\n') + '\n\n' + src
    s0 = k.index(key); e0 = k.index('end subroutine', s0) + len('end subroutine\n')
    while True:
        p = k.rfind('\n', 0, s0 - 1)
        if k[p + 1:s0].startswith('!'): s0 = p + 1
        else: break
    return k[:s0] + src + k[e0:]
k = splice(open('qwen_kernels.f90').read(), NAME, src)
# k_qmm3 與 k_qmm3h 共用主程式的派工常數：兩個核心的 SM、SN 不同就拒絕寫入（否則派工和核心對不上，輸出會悄悄變錯）
tiles = set(re.findall(r'［gen_qmm3\.py 產生：SM=(\d+) SN=(\d+)', k))
if len(tiles) > 1:
    sys.exit(f'拒絕寫入：k_qmm3 與 k_qmm3h 的 SM／SN 會變成不同（{sorted(tiles)}），但它們共用 qwen3gpu.f90 的 qmm3_bn／qmm3_bm。兩個都要用同一組 SM SN 重新產生（見 regen.sh）')
open('qwen_kernels.f90', 'w').write(k)
h = open('qwen3gpu.f90').read()
if 'qmm3_bn' in h:
    h = re.sub(r'integer, parameter :: qmm3_bn = \d+, qmm3_bm = \d+', f'integer, parameter :: qmm3_bn = {RW}, qmm3_bm = {RX}', h)
    open('qwen3gpu.f90', 'w').write(h)
print(f'{NAME}：SM={SM} SN={SN} BK={BK} x={"half" if XHALF else "float"}，群組 {RX} 字 × {RW} 輸出')
