! simd.f90 — 測試 fgpu 的新功能：SIMD 運算、共享記憶體、barrier、群組編號、三維派工

! 每個群組（256 條）把自己的 256 個數加起來：SIMD 加總 → 共享記憶體 → barrier → 第 0 條再加
subroutine k_grpsum(gid, xin, yout) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: xin(0:*), yout(0:*)
  real(c_float), save :: tg_part(32)
  real(c_float) :: s, tot
  integer(c_int) :: k
  s = fg_simd_sum(xin(gid))
  if (fg_lane() == 0) tg_part(fg_sgid() + 1) = s
  call fg_barrier()
  if (fg_lid_x() == 0) then
     tot = 0
     do k = 1, fg_tpg_x() / 32
        tot = tot + tg_part(k)
     end do
     yout(fg_tgid_x()) = tot
  end if
end subroutine

! 每條執行緒輸出 8 個 SIMD 運算的結果
subroutine k_simdops(gid, xin, iin, yout) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: xin(0:*), yout(0:*)
  integer(c_int) :: iin(0:*)
  real(c_float) :: v
  v = xin(gid)
  yout(gid*8 + 0) = fg_simd_shuffle_down(v, 1)
  yout(gid*8 + 1) = fg_simd_shuffle_xor(v, 3)
  yout(gid*8 + 2) = fg_simd_broadcast(v, 5)
  yout(gid*8 + 3) = fg_simd_max(v)
  yout(gid*8 + 4) = fg_simd_min(v)
  yout(gid*8 + 5) = fg_simd_prefix_sum(v)
  yout(gid*8 + 6) = fg_simd_prefix_isum(v)
  yout(gid*8 + 7) = real(fg_simd_sum_i(iin(gid)), c_float)
end subroutine

! 三維派工：每條執行緒寫下自己看到的 12 個編號
subroutine k_ids(gid, iout) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: iout(0:*)
  integer(c_int) :: nx, ny, base
  nx = fg_tpg_x() * fg_ntg_x()
  ny = fg_tpg_y() * fg_ntg_y()
  base = ((fg_gid_z()*ny + fg_gid_y())*nx + gid) * 12
  iout(base + 0) = gid
  iout(base + 1) = fg_gid_y()
  iout(base + 2) = fg_gid_z()
  iout(base + 3) = fg_lid_x()
  iout(base + 4) = fg_lid_y()
  iout(base + 5) = fg_lid_z()
  iout(base + 6) = fg_tgid_x()
  iout(base + 7) = fg_tgid_y()
  iout(base + 8) = fg_tgid_z()
  iout(base + 9) = fg_tpg_x()
  iout(base + 10) = fg_tpg_y()
  iout(base + 11) = fg_ntg_z()
end subroutine

! 共享記憶體樹狀加總：迴圈裡每一輪都要 barrier
subroutine k_tree(gid, xin, yout) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: xin(0:*), yout(0:*)
  real(c_float), save :: tg_buf(1024)
  integer(c_int) :: lid, stride
  lid = fg_lid_x()
  tg_buf(lid + 1) = xin(gid)
  call fg_barrier()
  stride = fg_tpg_x() / 2
  do while (stride > 0)
     if (lid < stride) tg_buf(lid + 1) = tg_buf(lid + 1) + tg_buf(lid + stride + 1)
     call fg_barrier()
     stride = stride / 2
  end do
  if (lid == 0) yout(fg_tgid_x()) = tg_buf(1)
end subroutine

! 只用 SIMD 編號（純量），不用位置類編號：第一個參數維持純量
subroutine k_lanes(gid, iout) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: iout(0:*)
  iout(gid) = fg_lane() + 100*fg_sgid()
end subroutine
