# gen_attn.py — 產生 k_attn_nax（整批注意力，用 M5 神經加速器 fg_nax_*），放進或替換 qwen_kernels.f90 裡的那一段
# 群組 (頭, 64 字區塊)（試過對調成 (字區塊, 頭)：half K/V 沒差、float 反而慢 15%），128 執行緒 = 4 個 SIMD 群組，各管 16 個字；每次處理 32 個 key
#   S(16×32) = Q·Kᵀ：Q 的 8 塊 16×16（head_dim 128）先載入；K 用 load_bt（轉置描述子，沿 head_dim 連續讀）直接從 kcache 讀
#   S 存到 tg_s 做線上 softmax（因果遮罩），每列的縮放係數放 tg_f
#   O（16×128 = 4 塊 16×32）= 按列縮放(O) + P(16×32)·V(32×128)
# head_dim 必須是 128；dims = [head_dim, n_head, n_kv, pos0, ntk]；kcache/vcache 要多留 32 列
import sys
BT = '--old' not in sys.argv   # 預設 K 用 fg_nax_load_bt＋fg_nax_mma_bt（沿 head_dim 一次讀 4 個）；--old = 逐個轉置讀
REG = '--tg' not in sys.argv   # 預設 S 留在暫存器做 softmax（fg_nax_softmax＋fg_nax_load_a_c，MLX 的做法；每列狀態放 48 個 float 的共享記憶體）；--tg = 舊版，S 經共享記憶體逐個算
HKV = '--hkv' in sys.argv     # K、V 快取是 half（integer(c_short)）
SYNC = '--nosync' not in sys.argv   # 預設整個群組同一個迴圈終點，P·V 中途 fg_barrier 一次，讓 4 個 SIMD 群組步調一致、共用快取裡的 K/V（MLX 的做法；實測 1.66→1.42 ms）
QRE = '--qre' in sys.argv   # 每個 key 區塊重讀 Q（MLX 的做法；我們的 Q 是 float，實測慢一倍：140→280 ms，不用；2026-12-14 Q 改 half（--qh）後再試：0.6B 66.9→71.8 ms，仍然較慢，不用）
HOUT = '--hout' in sys.argv   # 輸出 att 存成 half（integer(c_short)，給 half 輸入的 k_qmm3h）
QH = '--qh' in sys.argv       # Q 是 half（integer(c_short)，k_qk_prep4h 寫出）：讀的量減半；神經加速器本來就把 Q 轉成 half 再乘，所以結果逐位元相同
NAME = 'k_attn_naxh' if HOUT else 'k_attn_nax'
if QH: NAME = 'k_attn_naxqh'
QT = 'integer(c_short)' if QH else 'real(c_float)'
QL = 'fg_nax_load_a_h_al' if QH else 'fg_nax_load_a'   # half Q：起點是第 qt0 列、第 ih 頭，跨距 n_head*128，一定是 4 的倍數 → 不用檢查對齊
SP = 36   # tg_s 每列 32 + 4
L = []
a = L.append
a("! 整批注意力（神經加速器版）［gen_attn.py 產生］：群組 (頭, 64 字)，4 個 SIMD 群組各管 16 個字，每次 32 個 key")
a("! S = Q·Kᵀ（神經加速器）→ tg_s 線上 softmax（因果遮罩）→ O = 按列縮放(O) + P·V。head_dim 必須是 128")
a("! dims = [head_dim, n_head, n_kv, 起始位置 pos0, 這批字數 ntk]；kcache/vcache 要多留 32 列（最後一塊會讀過頭，值被遮罩）")
a(f"subroutine {NAME}(gid, qvec, kcache, vcache, att, dims) bind(C)")
a("  use iso_c_binding\n  implicit none\n  include 'fgpu.inc'\n  integer(c_int), value :: gid")
assert not QH or (HKV and HOUT)
if HKV: a(f"  {QT} :: qvec(0:*)\n  integer(c_short) :: kcache(0:*), vcache(0:*)" + ("\n  integer(c_short) :: att(0:*)" if HOUT else "\n  real(c_float) :: att(0:*)") + "\n  integer(c_int) :: dims(0:*)")
elif HOUT: a("  real(c_float) :: qvec(0:*), kcache(0:*), vcache(0:*)\n  integer(c_short) :: att(0:*)\n  integer(c_int) :: dims(0:*)")
else: a("  real(c_float) :: qvec(0:*), kcache(0:*), vcache(0:*), att(0:*)\n  integer(c_int) :: dims(0:*)")
a(f"  real(c_float), save :: tg_st({4*48})") if REG else a(f"  real(c_float), save :: tg_s({4*16*SP}), tg_f(64)")
a("  integer(c_int) :: hd, nhead, nkv, p0, ntk, ih, ikv, sg, lane, rr, cb, qt0, qp, kend, kb0, ee, nkvd, nqd, sb, ib, fb")
a("  real(c_float) :: sc, mrow, lrow, rmax, mnew, fa, psum, vv, ss, kt, pa, vb")
a("  real(c_float) :: " + ", ".join(f"q{j}" for j in range(8)))
a("  real(c_float) :: " + ", ".join(f"o{j}" for j in range(4)))
a("""  hd = dims(0); nhead = dims(1); nkv = dims(2); p0 = dims(3); ntk = dims(4)
  ih = fg_tgid_x(); sg = fg_sgid(); lane = fg_lane()
  ikv = ih / (nhead / nkv)
  nkvd = nkv*hd; nqd = nhead*hd
  qt0 = fg_tgid_y()*64 + sg*16
""" + ("" if REG and SYNC else "\n  if (qt0 >= ntk) return") + """
  rr = lane / 2; cb = mod(lane, 2)*16
  qp = p0 + qt0 + rr
  sb = sg*16*36; ib = sb + rr*36 + cb + 1; fb = sg*16
  sc = 1 / sqrt(real(hd, c_float))
""" + ("  kend = min(p0 + fg_tgid_y()*64 + 64, p0 + ntk)   ! 整個群組同一個終點（中途要同步）" if REG and SYNC else "  kend = min(p0 + qt0 + 16, p0 + ntk)") + """
  mrow = -1e30; lrow = 0""")
if not (REG and QRE):
    for j in range(8): a(f"  q{j} = {QL}(qvec(qt0*nqd + ih*hd + {16*j}), nqd)")
a("  " + "; ".join(f"o{j} = fg_nax_zero()" for j in range(4)))
if REG:
    a("""  sb = sg*48
  sc = sc*1.44269504
  if (lane < 16) then
     tg_st(sb + lane + 1) = -1e30
     tg_st(sb + lane + 17) = 0
  end if
  call fg_simd_barrier()""")
    a("  do kb0 = 0, kend - 1, 32")
    a("     ss = fg_nax_zero()")
    for j in range(8):
        if QRE: a(f"     q0 = {QL}(qvec(qt0*nqd + ih*hd + {16*j}), nqd)")
        a(f"     kt = fg_nax_load_bt{'_h' if HKV else ''}(kcache(kb0*nkvd + ikv*hd + {16*j}), nkvd); ss = fg_nax_mma_bt(q{0 if QRE else j}, kt, ss)")
    a("     ss = fg_nax_softmax(ss, tg_st(sb + 1), p0 + qt0, kb0, sc)")
    for j in range(4): a(f"     o{j} = fg_nax_scale_rows(o{j}, tg_st(sb + 33))")
    for k in range(2):
        a(f"     pa = fg_nax_load_a_c(ss, {k})")
        for j in range(4):
            if SYNC and k == 1 and j == 2: a("     call fg_barrier()   ! 群組同步：4 個 SIMD 群組步調一致，K/V 留在快取裡共用")
            a(f"     vb = fg_nax_load_b{'_h' if HKV else ''}(vcache((kb0 + {16*k})*nkvd + ikv*hd + {32*j}), nkvd); o{j} = fg_nax_mma(pa, vb, o{j})")
    a("  end do")
    if SYNC: a("  if (qt0 >= ntk) return")
    a("""  if (lane < 16) tg_st(sb + lane + 33) = 1 / tg_st(sb + lane + 17)
  call fg_simd_barrier()""")
    for j in range(4):
        a(f"  o{j} = fg_nax_scale_rows(o{j}, tg_st(sb + 33)); call fg_nax_store{'_h' if HOUT else ''}(o{j}, att(qt0*nqd + ih*hd + {32*j}), nqd)")
else:
    a("  do kb0 = 0, kend - 1, 32")
    a("     ss = fg_nax_zero()")
    for j in range(8):
        if BT: a(f"     kt = fg_nax_load_bt{'_h' if HKV else ''}(kcache(kb0*nkvd + ikv*hd + {16*j}), nkvd); ss = fg_nax_mma_bt(q{j}, kt, ss)")
        else: a(f"     kt = fg_nax_load_b_t(kcache(kb0*nkvd + ikv*hd + {16*j}), nkvd); ss = fg_nax_mma(q{j}, kt, ss)")
    a("     call fg_nax_store(ss, tg_s(sb + 1), 36)")
    a("""     call fg_simd_barrier()
         rmax = -1e30
         do ee = 0, 15
            if (kb0 + cb + ee > qp) then
               vv = -1e30
            else
               vv = tg_s(ib + ee)*sc
            end if
            tg_s(ib + ee) = vv
            rmax = max(rmax, vv)
         end do
         rmax = max(rmax, fg_simd_shuffle_xor(rmax, 1))
         mnew = max(mrow, rmax)
         fa = exp(mrow - mnew)
         psum = 0
         do ee = 0, 15
            vv = exp(tg_s(ib + ee) - mnew)
            tg_s(ib + ee) = vv
            psum = psum + vv
         end do
         psum = psum + fg_simd_shuffle_xor(psum, 1)
         lrow = lrow*fa + psum
         mrow = mnew
         if (cb == 0) tg_f(fb + rr + 1) = fa
         call fg_simd_barrier()""")
    for j in range(4): a(f"     o{j} = fg_nax_scale_rows(o{j}, tg_f(fb + 1))")
    for k in range(2):
        a(f"     pa = fg_nax_load_a(tg_s(sb + {16*k + 1}), 36)")
        for j in range(4):
            a(f"     vb = fg_nax_load_b{'_h' if HKV else ''}(vcache((kb0 + {16*k})*nkvd + ikv*hd + {32*j}), nkvd); o{j} = fg_nax_mma(pa, vb, o{j})")
    a("     call fg_simd_barrier()\n  end do")
    a("""  if (cb == 0) tg_f(fb + rr + 1) = 1 / lrow
      call fg_simd_barrier()""")
    for j in range(4):
        a(f"  o{j} = fg_nax_scale_rows(o{j}, tg_f(fb + 1)); call fg_nax_store{'_h' if HOUT else ''}(o{j}, att(qt0*nqd + ih*hd + {32*j}), nqd)")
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
open('qwen_kernels.f90', 'w').write(k)
print(f'{NAME} 已產生（輸出 {"half" if HOUT else "float"}）')
