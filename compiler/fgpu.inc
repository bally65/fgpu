! fgpu.inc — fgpu 的 GPU 內建函式。在核心的宣告區寫 include 'fgpu.inc'（放在 implicit none 之後）。
! 這些函式沒有 CPU 版本，由 f2air 翻成 Apple GPU 的內建參數與 air.* 指令。
!
! 編號（從 0 起）：
!   fg_gid_y/z    執行緒在整個網格的位置（x 就是核心的第一個參數）
!   fg_lid_x/y/z  執行緒在自己群組（threadgroup）內的位置
!   fg_tgid_x/y/z 群組在網格中的位置
!   fg_tpg_x/y/z  每個群組有幾條執行緒
!   fg_ntg_x/y/z  網格裡有幾個群組
!   fg_lane       在自己 SIMD 群組（32 條）內的編號
!   fg_sgid       自己的 SIMD 群組是群組裡的第幾個
! SIMD（32 條執行緒一起做）：
!   fg_simd_sum/max/min(v)、fg_simd_prefix_sum(v)（不含自己）、fg_simd_prefix_isum(v)（含自己）
!   fg_simd_shuffle_down/up/xor(v, k)、fg_simd_broadcast(v, lane)
!   整數版名字加 _i：fg_simd_sum_i(iv) 等
! 同步：
!   fg_barrier()       群組內所有執行緒到齊，共享記憶體的寫入彼此可見
!   fg_barrier_dev()   同上，但針對裝置記憶體（緩衝區）
!   fg_simd_barrier()  SIMD 群組內到齊
! 8×8 矩陣（每個 SIMD 群組 32 條執行緒合作持有一個）：用一個 real 變數當代號，不能拿來做一般運算
!   m = fg_mat_zero()、m = fg_mat_load(起點, 步距)、m = fg_mat_load_t(起點, 步距)（轉置載入）
!   d = fg_mat_mma(a, b, c)（d = a×b + c）、call fg_mat_store(m, 起點, 步距)
!   第 r 列第 c 行 = 起點[r*步距 + c]；起點可以是緩衝區或 tg_ 共享記憶體的元素
! 神經加速器（M5 GPU，Metal 4 tensor ops；fgpu 自動連結 fgnax.metal）：一次 C(16×32) += A(16×16)·B(16×32)，A、B 轉 half、C 用 float
!   a = fg_nax_load_a(起點, 步距)：A(m,k) = 起點[m*步距 + k]；fg_nax_load_a_t：A(m,k) = 起點[k*步距 + m]
!   b = fg_nax_load_b(起點, 步距)：B(k,n) = 起點[k*步距 + n]；fg_nax_load_b_t：B(k,n) = 起點[n*步距 + k]
!   c = fg_nax_zero()、c = fg_nax_mma(a, b, c)、call fg_nax_store(c, 起點, 步距)：C(m,n) → 起點[m*步距 + n]
!   bt = fg_nax_load_bt(起點, 步距)、c = fg_nax_mma_bt(a, bt, c)：同 load_b_t＋mma，但 B 沿 k 方向一次讀 4 個（較快）；兩者必須成對使用
!   c = fg_nax_scale_rows(c, 起點)：C(m,n) *= 起點[m]（每列乘自己的係數）
!   a = fg_nax_load_a_h(起點, 步距)：同 load_a，起點是 half 陣列（integer(c_short)，用 h = fg_f2h(x) 寫入）
!   x = fg_h2f(h)：half 的 16 位元（integer(c_short)）轉回 float
!   p = fg_nax_softmax(s, 狀態, q0, k0, sc)、a = fg_nax_load_a_c(c, 0 或 1)：注意力的線上 softmax（S 在暫存器）與「C 當 A」
!   a、b、c 都用 real 變數當代號；同一個 SIMD 群組的 32 條執行緒要一起呼叫
! 共享記憶體：在核心裡宣告 real(c_float), save :: tg_名字(大小)（名字一定要 tg_ 開頭），同一個群組共用。
interface
   integer(c_int) function fg_gid_y() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_gid_z() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_lid_x() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_lid_y() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_lid_z() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_tgid_x() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_tgid_y() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_tgid_z() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_tpg_x() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_tpg_y() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_tpg_z() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_ntg_x() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_ntg_y() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_ntg_z() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_lane() bind(C)
     import :: c_int
   end function
   integer(c_int) function fg_sgid() bind(C)
     import :: c_int
   end function

   real(c_float) function fg_simd_sum(v) bind(C)
     import :: c_float
     real(c_float), value :: v
   end function
   real(c_float) function fg_simd_max(v) bind(C)
     import :: c_float
     real(c_float), value :: v
   end function
   real(c_float) function fg_simd_min(v) bind(C)
     import :: c_float
     real(c_float), value :: v
   end function
   real(c_float) function fg_simd_prefix_sum(v) bind(C)
     import :: c_float
     real(c_float), value :: v
   end function
   real(c_float) function fg_simd_prefix_isum(v) bind(C)
     import :: c_float
     real(c_float), value :: v
   end function
   real(c_float) function fg_simd_shuffle_down(v, k) bind(C)
     import :: c_float, c_int
     real(c_float), value :: v
     integer(c_int), value :: k
   end function
   real(c_float) function fg_simd_shuffle_up(v, k) bind(C)
     import :: c_float, c_int
     real(c_float), value :: v
     integer(c_int), value :: k
   end function
   real(c_float) function fg_simd_shuffle_xor(v, k) bind(C)
     import :: c_float, c_int
     real(c_float), value :: v
     integer(c_int), value :: k
   end function
   real(c_float) function fg_simd_broadcast(v, k) bind(C)
     import :: c_float, c_int
     real(c_float), value :: v
     integer(c_int), value :: k
   end function
   integer(c_int) function fg_simd_sum_i(v) bind(C)
     import :: c_int
     integer(c_int), value :: v
   end function
   integer(c_int) function fg_simd_max_i(v) bind(C)
     import :: c_int
     integer(c_int), value :: v
   end function
   integer(c_int) function fg_simd_min_i(v) bind(C)
     import :: c_int
     integer(c_int), value :: v
   end function

   real(c_float) function fg_mat_zero() bind(C)
     import :: c_float
   end function
   real(c_float) function fg_mat_load(p, stride) bind(C)
     import :: c_float, c_int
     real(c_float) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_mat_load_t(p, stride) bind(C)
     import :: c_float, c_int
     real(c_float) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_mat_mma(a, b, c) bind(C)
     import :: c_float
     real(c_float), value :: a, b, c
   end function
   subroutine fg_mat_store(m, p, stride) bind(C)
     import :: c_float, c_int
     real(c_float), value :: m
     real(c_float) :: p
     integer(c_int), value :: stride
   end subroutine

   real(c_float) function fg_nax_zero() bind(C)
     import :: c_float
   end function
   real(c_float) function fg_nax_load_a(p, stride) bind(C)
     import :: c_float, c_int
     real(c_float) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_nax_load_a_t(p, stride) bind(C)
     import :: c_float, c_int
     real(c_float) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_nax_load_b(p, stride) bind(C)
     import :: c_float, c_int
     real(c_float) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_nax_load_b_t(p, stride) bind(C)
     import :: c_float, c_int
     real(c_float) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_nax_mma(a, b, c) bind(C)
     import :: c_float
     real(c_float), value :: a, b, c
   end function
   ! 權重以「輸出 × 輸入」存（B(k,n) = 起點[n*步距 + k]）時的快速版：load_bt 沿 k 一次讀 4 個，只能交給 mma_bt
   subroutine fg_nax_store_h(c, p, stride) bind(C)      ! 同 fg_nax_store，存成 half
     import :: c_float, c_short, c_int
     real(c_float), value :: c
     integer(c_short) :: p
     integer(c_int), value :: stride
   end subroutine
   real(c_float) function fg_nax_load_bt(p, stride) bind(C)
     import :: c_float, c_int
     real(c_float) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_nax_load_a_al(p, stride) bind(C)    ! 同 fg_nax_load_a，不檢查對齊（起點、步距要是 4 的倍數）
     import :: c_float, c_int
     real(c_float) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_nax_load_bt_al(p, stride) bind(C)   ! 同 fg_nax_load_bt，不檢查對齊
     import :: c_float, c_int
     real(c_float) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_nax_mma_bt(a, b, c) bind(C)
     import :: c_float
     real(c_float), value :: a, b, c
   end function
   real(c_float) function fg_h2f(h) bind(C)          ! half 的 16 位元（integer(c_short)）→ float
     import :: c_float, c_short
     integer(c_short), value :: h
   end function
   integer(c_short) function fg_f2h(x) bind(C)
     import :: c_float, c_short
     real(c_float), value :: x
   end function
   real(c_float) function fg_nax_load_a_h(p, stride) bind(C)
     import :: c_short, c_int, c_float
     integer(c_short) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_nax_load_a_h_al(p, stride) bind(C)   ! 同 fg_nax_load_a_h，不檢查對齊（起點、步距要是 4 的倍數）
     import :: c_short, c_int, c_float
     integer(c_short) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_nax_load_bt_h_al(p, stride) bind(C)  ! 同 fg_nax_load_bt_h，不檢查對齊
     import :: c_short, c_int, c_float
     integer(c_short) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_nax_glu(g, u) bind(C)              ! 逐元素 g·sigmoid(g)·u
     import :: c_float
     real(c_float), value :: g, u
   end function
   real(c_float) function fg_nax_load_b_h(p, stride) bind(C)    ! 同 fg_nax_load_b，起點是 half
     import :: c_short, c_int, c_float
     integer(c_short) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_nax_load_bt_h(p, stride) bind(C)   ! 同 fg_nax_load_bt，起點是 half
     import :: c_short, c_int, c_float
     integer(c_short) :: p
     integer(c_int), value :: stride
   end function
   real(c_float) function fg_nax_scale_rows(c, p) bind(C)
     import :: c_float
     real(c_float), value :: c
     real(c_float) :: p
   end function
   ! 注意力的線上 softmax：S 留在暫存器；st 是 48 個 float 的狀態（每列最大值、總和、O 的縮放係數；開始前設 -1e30、0），
   ! 第 r 列 = 位置 q0 + r、第 c 行 = 位置 k0 + c，k > q 遮掉；sc = 縮放 × log2(e)。回傳 P；之後 o = fg_nax_scale_rows(o, st(33 起))
   real(c_float) function fg_nax_softmax(s, st, q0, k0, sc) bind(C)
     import :: c_float, c_int
     real(c_float), value :: s, sc
     real(c_float) :: st
     integer(c_int), value :: q0, k0
   end function
   real(c_float) function fg_nax_softmax_lim(s, st, kmax, k0, sc) bind(C)   ! 同 fg_nax_softmax，但 key 位置 ≥ kmax 的遮掉（共用前綴）
     import :: c_float, c_int
     real(c_float), value :: s, sc
     real(c_float) :: st
     integer(c_int), value :: kmax, k0
   end function
   real(c_float) function fg_nax_sq_lo(a) bind(C)      ! A 片段：這條執行緒在第 fm 列的 4 個元素平方和（fm 見 fgnax.metal 檔頭）
     import :: c_float
     real(c_float), value :: a
   end function
   real(c_float) function fg_nax_sq_hi(a) bind(C)      ! 同上，第 fm+8 列
     import :: c_float
     real(c_float), value :: a
   end function
   real(c_float) function fg_nax_load_a_c(c, j) bind(C)       ! C 塊的左半（j = 0）或右半（j = 1）當 A
     import :: c_float, c_int
     real(c_float), value :: c
     integer(c_int), value :: j
   end function
   subroutine fg_nax_store(m, p, stride) bind(C)
     import :: c_float, c_int
     real(c_float), value :: m
     real(c_float) :: p
     integer(c_int), value :: stride
   end subroutine

   subroutine fg_barrier() bind(C)
   end subroutine
   subroutine fg_barrier_dev() bind(C)
   end subroutine
   subroutine fg_simd_barrier() bind(C)
   end subroutine
end interface
