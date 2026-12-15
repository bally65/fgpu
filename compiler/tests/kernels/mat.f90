! mat.f90 — 測試 fgpu 的 8×8 矩陣指令（simdgroup_matrix）

! 單一個 8×8：c = a×b + c；再把 b 轉置載入後存到 c 的第 64 個位置起
subroutine k_mm8(gid, amat, bmat, cmat) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: amat(0:*), bmat(0:*), cmat(0:*)
  real(c_float) :: ma, mb, mc, mt
  ma = fg_mat_load(amat(0), 8)
  mb = fg_mat_load(bmat(0), 8)
  mc = fg_mat_load(cmat(0), 8)
  mc = fg_mat_mma(ma, mb, mc)
  call fg_mat_store(mc, cmat(0), 8)
  mt = fg_mat_load_t(bmat(0), 8)
  call fg_mat_store(mt, cmat(64), 8)
end subroutine

! 矩陣乘法 C(M×N) = A(M×K)·Bt(N×K)ᵀ：一個群組 4 個 SIMD 群組，各負責 32×32（16 個累加矩陣）
! 群組 x 編號 = 第幾個 64×64 區塊（列），y = 第幾個 64×64 區塊（行）。dims = [M, N, K]
subroutine k_gemm(gid, amat, btm, cmat, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: amat(0:*), btm(0:*), cmat(0:*)
  integer(c_int) :: dims(0:*)
  integer(c_int) :: ndim, kdim, sg, r0, c0, kk
  real(c_float) :: a0, a1, a2, a3, b0, b1, b2, b3
  real(c_float) :: c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33
  ndim = dims(1); kdim = dims(2)
  sg = fg_sgid()
  r0 = fg_tgid_x()*64 + (sg / 2)*32
  c0 = fg_tgid_y()*64 + mod(sg, 2)*32
  c00 = fg_mat_zero(); c01 = fg_mat_zero(); c02 = fg_mat_zero(); c03 = fg_mat_zero(); c10 = fg_mat_zero(); c11 = fg_mat_zero(); c12 = fg_mat_zero(); c13 = fg_mat_zero()
  c20 = fg_mat_zero(); c21 = fg_mat_zero(); c22 = fg_mat_zero(); c23 = fg_mat_zero(); c30 = fg_mat_zero(); c31 = fg_mat_zero(); c32 = fg_mat_zero(); c33 = fg_mat_zero()
  do kk = 0, kdim - 1, 8
     a0 = fg_mat_load(amat((r0 + 0)*kdim + kk), kdim)
     a1 = fg_mat_load(amat((r0 + 8)*kdim + kk), kdim)
     a2 = fg_mat_load(amat((r0 + 16)*kdim + kk), kdim)
     a3 = fg_mat_load(amat((r0 + 24)*kdim + kk), kdim)
     b0 = fg_mat_load_t(btm((c0 + 0)*kdim + kk), kdim)
     b1 = fg_mat_load_t(btm((c0 + 8)*kdim + kk), kdim)
     b2 = fg_mat_load_t(btm((c0 + 16)*kdim + kk), kdim)
     b3 = fg_mat_load_t(btm((c0 + 24)*kdim + kk), kdim)
     c00 = fg_mat_mma(a0, b0, c00)
     c01 = fg_mat_mma(a0, b1, c01)
     c02 = fg_mat_mma(a0, b2, c02)
     c03 = fg_mat_mma(a0, b3, c03)
     c10 = fg_mat_mma(a1, b0, c10)
     c11 = fg_mat_mma(a1, b1, c11)
     c12 = fg_mat_mma(a1, b2, c12)
     c13 = fg_mat_mma(a1, b3, c13)
     c20 = fg_mat_mma(a2, b0, c20)
     c21 = fg_mat_mma(a2, b1, c21)
     c22 = fg_mat_mma(a2, b2, c22)
     c23 = fg_mat_mma(a2, b3, c23)
     c30 = fg_mat_mma(a3, b0, c30)
     c31 = fg_mat_mma(a3, b1, c31)
     c32 = fg_mat_mma(a3, b2, c32)
     c33 = fg_mat_mma(a3, b3, c33)
  end do
  call fg_mat_store(c00, cmat((r0 + 0)*ndim + c0 + 0), ndim)
  call fg_mat_store(c01, cmat((r0 + 0)*ndim + c0 + 8), ndim)
  call fg_mat_store(c02, cmat((r0 + 0)*ndim + c0 + 16), ndim)
  call fg_mat_store(c03, cmat((r0 + 0)*ndim + c0 + 24), ndim)
  call fg_mat_store(c10, cmat((r0 + 8)*ndim + c0 + 0), ndim)
  call fg_mat_store(c11, cmat((r0 + 8)*ndim + c0 + 8), ndim)
  call fg_mat_store(c12, cmat((r0 + 8)*ndim + c0 + 16), ndim)
  call fg_mat_store(c13, cmat((r0 + 8)*ndim + c0 + 24), ndim)
  call fg_mat_store(c20, cmat((r0 + 16)*ndim + c0 + 0), ndim)
  call fg_mat_store(c21, cmat((r0 + 16)*ndim + c0 + 8), ndim)
  call fg_mat_store(c22, cmat((r0 + 16)*ndim + c0 + 16), ndim)
  call fg_mat_store(c23, cmat((r0 + 16)*ndim + c0 + 24), ndim)
  call fg_mat_store(c30, cmat((r0 + 24)*ndim + c0 + 0), ndim)
  call fg_mat_store(c31, cmat((r0 + 24)*ndim + c0 + 8), ndim)
  call fg_mat_store(c32, cmat((r0 + 24)*ndim + c0 + 16), ndim)
  call fg_mat_store(c33, cmat((r0 + 24)*ndim + c0 + 24), ndim)
end subroutine

! 從共享記憶體載入：a 的 8×16 先搬進 tg_a，再從第 9 個元素（常數位移）起載入 8×8（步距 16）
subroutine k_tgmat(gid, amat, cmat) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: amat(0:*), cmat(0:*)
  real(c_float), save :: tg_a(128)
  real(c_float) :: mm
  integer(c_int) :: ee
  do ee = 0, 3
     tg_a(fg_lane()*4 + ee + 1) = amat(fg_lane()*4 + ee)
  end do
  call fg_barrier()
  mm = fg_mat_load(tg_a(9), 16)
  call fg_mat_store(mm, cmat(0), 8)
end subroutine
