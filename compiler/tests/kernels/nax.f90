! nax.f90 — 測試 fgpu 的神經加速器指令（fg_nax_*）
! C(M×N) = A(M×K)·Bt(N×K)ᵀ；群組 = 4 個 SIMD 群組，每個負責一塊 16×32。群組 x = 第幾組 128 行，y = 第幾組 16 列
! dims = [M, N, K]

! 1. 直接從裝置記憶體載入（A 正常、Bt 用轉置載入）
subroutine k_nax1(gid, amat, btm, cmat, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: amat(0:*), btm(0:*), cmat(0:*)
  integer(c_int) :: dims(0:*)
  integer(c_int) :: nn, kd, m0, n0, kk
  real(c_float) :: aa, bb, cc
  nn = dims(1); kd = dims(2)
  m0 = fg_tgid_y()*16; n0 = (fg_tgid_x()*4 + fg_sgid())*32
  cc = fg_nax_zero()
  do kk = 0, kd - 1, 16
     aa = fg_nax_load_a(amat(m0*kd + kk), kd)
     bb = fg_nax_load_b_t(btm(n0*kd + kk), kd)
     cc = fg_nax_mma(aa, bb, cc)
  end do
  call fg_nax_store(cc, cmat(m0*nn + n0), nn)
end subroutine

! 2. 另一種存法：同一塊記憶體當成 At(K×M) 和 B(K×N)，用 load_a_t、load_b
subroutine k_nax2(gid, amat, bmat, cmat, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: amat(0:*), bmat(0:*), cmat(0:*)
  integer(c_int) :: dims(0:*)
  integer(c_int) :: mm, nn, kd, m0, n0, kk
  real(c_float) :: aa, bb, cc
  mm = dims(0); nn = dims(1); kd = dims(2)
  m0 = fg_tgid_y()*16; n0 = (fg_tgid_x()*4 + fg_sgid())*32
  cc = fg_nax_zero()
  do kk = 0, kd - 1, 16
     aa = fg_nax_load_a_t(amat(kk*mm + m0), mm)
     bb = fg_nax_load_b(bmat(kk*nn + n0), nn)
     cc = fg_nax_mma(aa, bb, cc)
  end do
  call fg_nax_store(cc, cmat(m0*nn + n0), nn)
end subroutine

! 3. 經過共享記憶體：每個 SIMD 群組把 A 的 16×16 和 Bt 的 32×16 搬進自己的 tg 區，載入、乘加，最後存到 tg 再搬回裝置
subroutine k_nax3(gid, amat, btm, cmat, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: amat(0:*), btm(0:*), cmat(0:*)
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_a(4*16*20), tg_b(4*32*20), tg_c(4*16*36)
  integer(c_int) :: nn, kd, m0, n0, kk, sg, ln, ee, ab, bbase, cb, rr, ci
  real(c_float) :: aa, bb, cc
  nn = dims(1); kd = dims(2)
  sg = fg_sgid(); ln = fg_lane()
  m0 = fg_tgid_y()*16; n0 = (fg_tgid_x()*4 + sg)*32
  ab = sg*16*20; bbase = sg*32*20; cb = sg*16*36
  cc = fg_nax_zero()
  do kk = 0, kd - 1, 16
     do ee = ln, 255, 32
        tg_a(ab + (ee/16)*20 + mod(ee, 16) + 1) = amat((m0 + ee/16)*kd + kk + mod(ee, 16))
     end do
     do ee = ln, 511, 32
        tg_b(bbase + (ee/16)*20 + mod(ee, 16) + 1) = btm((n0 + ee/16)*kd + kk + mod(ee, 16))
     end do
     call fg_simd_barrier()
     aa = fg_nax_load_a(tg_a(ab + 1), 20)
     bb = fg_nax_load_b_t(tg_b(bbase + 1), 20)
     cc = fg_nax_mma(aa, bb, cc)
     call fg_simd_barrier()
  end do
  call fg_nax_store(cc, tg_c(cb + 1), 36)
  call fg_simd_barrier()
  do ee = ln, 511, 32
     rr = ee / 32; ci = mod(ee, 32)
     cmat((m0 + rr)*nn + n0 + ci) = tg_c(cb + rr*36 + ci + 1)
  end do
end subroutine

! 4. 快速版轉置：Bt 沿 k 一次讀 4 個（fg_nax_load_bt），乘法用轉置描述子（fg_nax_mma_bt）
subroutine k_nax4(gid, amat, btm, cmat, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: amat(0:*), btm(0:*), cmat(0:*)
  integer(c_int) :: dims(0:*)
  integer(c_int) :: nn, kd, m0, n0, kk
  real(c_float) :: aa, bb, cc
  nn = dims(1); kd = dims(2)
  m0 = fg_tgid_y()*16; n0 = (fg_tgid_x()*4 + fg_sgid())*32
  cc = fg_nax_zero()
  do kk = 0, kd - 1, 16
     aa = fg_nax_load_a(amat(m0*kd + kk), kd)
     bb = fg_nax_load_bt(btm(n0*kd + kk), kd)
     cc = fg_nax_mma_bt(aa, bb, cc)
  end do
  call fg_nax_store(cc, cmat(m0*nn + n0), nn)
end subroutine

! 5. 結果存成 half（fg_nax_store_h）
subroutine k_nax5(gid, amat, btm, chalf, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: amat(0:*), btm(0:*)
  integer(c_short) :: chalf(0:*)
  integer(c_int) :: dims(0:*)
  integer(c_int) :: nn, kd, m0, n0, kk
  real(c_float) :: aa, bb, cc
  nn = dims(1); kd = dims(2)
  m0 = fg_tgid_y()*16; n0 = (fg_tgid_x()*4 + fg_sgid())*32
  cc = fg_nax_zero()
  do kk = 0, kd - 1, 16
     aa = fg_nax_load_a(amat(m0*kd + kk), kd)
     bb = fg_nax_load_bt(btm(n0*kd + kk), kd)
     cc = fg_nax_mma_bt(aa, bb, cc)
  end do
  call fg_nax_store_h(cc, chalf(m0*nn + n0), nn)
end subroutine

! 6. B 是 half（fg_nax_load_bt_h），配 mma_bt
subroutine k_nax6(gid, amat, bth, cmat, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: amat(0:*), cmat(0:*)
  integer(c_short) :: bth(0:*)
  integer(c_int) :: dims(0:*)
  integer(c_int) :: nn, kd, m0, n0, kk
  real(c_float) :: aa, bb, cc
  nn = dims(1); kd = dims(2)
  m0 = fg_tgid_y()*16; n0 = (fg_tgid_x()*4 + fg_sgid())*32
  cc = fg_nax_zero()
  do kk = 0, kd - 1, 16
     aa = fg_nax_load_a(amat(m0*kd + kk), kd)
     bb = fg_nax_load_bt_h(bth(n0*kd + kk), kd)
     cc = fg_nax_mma_bt(aa, bb, cc)
  end do
  call fg_nax_store(cc, cmat(m0*nn + n0), nn)
end subroutine

! 7. B 是 half（fg_nax_load_b_h）；A 轉置載入（同 k_nax2 的記憶體解讀）
subroutine k_nax7(gid, amat, bh, cmat, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: amat(0:*), cmat(0:*)
  integer(c_short) :: bh(0:*)
  integer(c_int) :: dims(0:*)
  integer(c_int) :: mm, nn, kd, m0, n0, kk
  real(c_float) :: aa, bb, cc
  mm = dims(0); nn = dims(1); kd = dims(2)
  m0 = fg_tgid_y()*16; n0 = (fg_tgid_x()*4 + fg_sgid())*32
  cc = fg_nax_zero()
  do kk = 0, kd - 1, 16
     aa = fg_nax_load_a_t(amat(kk*mm + m0), mm)
     bb = fg_nax_load_b_h(bh(kk*nn + n0), nn)
     cc = fg_nax_mma(aa, bb, cc)
  end do
  call fg_nax_store(cc, cmat(m0*nn + n0), nn)
end subroutine

! 8. C 塊直接當 A（fg_nax_load_a_c）：C = A[:,0:16]·Bt[n0:n0+32,0:16]ᵀ，D = C[:,0:16]·Bt[:,16:32]ᵀ + C[:,16:32]·Bt[:,32:48]ᵀ
subroutine k_nax8(gid, amat, btm, cmat, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: amat(0:*), btm(0:*), cmat(0:*)
  integer(c_int) :: dims(0:*)
  integer(c_int) :: nn, kd, m0, n0
  real(c_float) :: aa, bb, cc, dd
  nn = dims(1); kd = dims(2)
  m0 = fg_tgid_y()*16; n0 = (fg_tgid_x()*4 + fg_sgid())*32
  aa = fg_nax_load_a(amat(m0*kd), kd)
  bb = fg_nax_load_bt(btm(n0*kd), kd)
  cc = fg_nax_mma_bt(aa, bb, fg_nax_zero())
  dd = fg_nax_zero()
  aa = fg_nax_load_a_c(cc, 0); bb = fg_nax_load_bt(btm(n0*kd + 16), kd); dd = fg_nax_mma_bt(aa, bb, dd)
  aa = fg_nax_load_a_c(cc, 1); bb = fg_nax_load_bt(btm(n0*kd + 32), kd); dd = fg_nax_mma_bt(aa, bb, dd)
  call fg_nax_store(dd, cmat(m0*nn + n0), nn)
end subroutine

! 9. 注意力的線上 softmax（fg_nax_softmax）：S = A[:,0:16]·Bt[n0:n0+32,0:16]ᵀ，第 r 列當位置 n0 + 8 + r、第 c 行當位置 n0 + c（部分遮掉）
!    輸出 P（float）；縮放 1/16
subroutine k_nax9(gid, amat, btm, cmat, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: amat(0:*), btm(0:*), cmat(0:*)
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_st(192)
  integer(c_int) :: nn, kd, m0, n0, sb, lane
  real(c_float) :: aa, bb, cc
  nn = dims(1); kd = dims(2)
  m0 = fg_tgid_y()*16; n0 = (fg_tgid_x()*4 + fg_sgid())*32
  sb = fg_sgid()*48; lane = fg_lane()
  if (lane < 16) then
     tg_st(sb + lane + 1) = -1e30
     tg_st(sb + lane + 17) = 0
  end if
  call fg_simd_barrier()
  aa = fg_nax_load_a(amat(m0*kd), kd)
  bb = fg_nax_load_bt(btm(n0*kd), kd)
  cc = fg_nax_mma_bt(aa, bb, fg_nax_zero())
  cc = fg_nax_softmax(cc, tg_st(sb + 1), n0 + 8, n0, 0.0625)
  call fg_nax_store(cc, cmat(m0*nn + n0), nn)
end subroutine

! 10. half 轉回 float（fg_h2f）
subroutine k_h2f(jj, hin, fout) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: jj
  integer(c_short) :: hin(0:*)
  real(c_float) :: fout(0:*)
  fout(jj) = fg_h2f(hin(jj))
end subroutine
