! run_nax.f90 — 在 GPU 上跑 kernels/nax.metallib 的 9 個神經加速器測試核心（其中 6 個再用不對齊的位址各跑一次）和 fg_h2f，和 CPU 答案逐一比對
! 輸入都是小整數，乘加結果是精確的整數，可以用 == 比；softmax 的 exp2 是近似值，容許 1e-5
program run_nax
  use objc_rt
  implicit none
  integer, parameter :: mdim = 64, ndim = 256, kdim = 96
  type(c_ptr), target :: err
  type(c_ptr) :: dev, queue, lib, url, ba, bb, bc, bd, bh, bbh
  integer(c_short), pointer :: hv(:), hb(:)
  real(c_float), pointer :: av(:), bv(:), cv(:)
  integer(c_int), pointer :: dv(:)
  integer :: ii, jj, kk, nbad, nfail, sh
  real(8) :: ss

  call objc_init()
  dev = MTLCreateSystemDefaultDevice(); queue = msg(dev, sel('newCommandQueue')); err = c_null_ptr
  url = msg_p(cls('NSURL'), sel('fileURLWithPath:'), nsstring('kernels/nax.metallib'))
  lib = msg_pp(dev, sel('newLibraryWithURL:error:'), url, c_loc(err))
  if (.not. c_associated(lib)) error stop '載入 nax.metallib 失敗'
  nfail = 0
  ba = newbuf(4_8*mdim*kdim + 16); bb = newbuf(4_8*ndim*kdim + 16); bc = newbuf(4_8*mdim*ndim + 16); bd = newbuf(16_8); bh = newbuf(2_8*mdim*ndim + 16); bbh = newbuf(2_8*ndim*kdim + 16)
  call c_f_pointer(msg(ba, sel('contents')), av, [mdim*kdim + 4]); call c_f_pointer(msg(bb, sel('contents')), bv, [ndim*kdim + 4])
  call c_f_pointer(msg(bc, sel('contents')), cv, [mdim*ndim + 4]); call c_f_pointer(msg(bd, sel('contents')), dv, [4]); call c_f_pointer(msg(bh, sel('contents')), hv, [mdim*ndim + 8])
  call c_f_pointer(msg(bbh, sel('contents')), hb, [ndim*kdim + 8])
  do ii = 1, mdim*kdim + 4
     av(ii) = real(mod(ii*7, 11) - 5, 4)
  end do
  do ii = 1, ndim*kdim + 4
     bv(ii) = real(mod(ii*5, 13) - 6, 4)
  end do

  ! C = A·Btᵀ（A: M×K、Bt: N×K）；k_nax2 把同樣的記憶體當成 At(K×M)、B(K×N)
  dv(1:3) = [mdim, ndim, kdim]; sh = 0
  cv = -999
  call run('k_nax1', [ba, bb, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_c('k_nax1  裝置記憶體、Bt 轉置載入', .false.)
  cv = -999
  call run('k_nax2', [ba, bb, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_c('k_nax2  轉置載入 A、一般載入 B', .true.)
  cv = -999
  call run('k_nax3', [ba, bb, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_c('k_nax3  經過共享記憶體', .false.)
  cv = -999
  call run('k_nax4', [ba, bb, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_c('k_nax4  load_bt＋mma_bt', .false.)
  hv = -1
  call run('k_nax5', [ba, bb, bh, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_h('k_nax5  結果存成 half')
  call fill_hb()
  cv = -999
  call run('k_nax6', [ba, bbh, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_c('k_nax6  B 是 half（load_bt_h）', .false.)
  cv = -999
  call run('k_nax7', [ba, bbh, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_c('k_nax7  B 是 half（load_b_h）', .true.)
  cv = -999
  call run('k_nax8', [ba, bb, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_d('k_nax8  C 塊直接當 A（load_a_c）')
  cv = -999
  call run('k_nax9', [ba, bb, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_p('k_nax9  注意力 softmax（fg_nax_softmax）')
  cv = -999
  call run('k_h2f', [bbh, bc, bd], [mdim*ndim/64, 1, 1], [64, 1, 1])     ! 輸出緩衝區只有 mdim*ndim 個
  nbad = 0
  do ii = 1, mdim*ndim
     if (cv(ii) /= bv(ii)) nbad = nbad + 1
  end do
  call verdict('k_h2f   half 轉回 float（fg_h2f）', nbad, mdim*ndim)
  ! 錯開 1 個 float（4 位元組）→ 位址沒有 16 位元組對齊，走逐個讀寫的慢路徑
  sh = 1
  cv = -999
  call run('k_nax1', [ba, bb, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_c('k_nax1  不對齊（錯開 1 個）', .false.)
  cv = -999
  call run('k_nax2', [ba, bb, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_c('k_nax2  不對齊（錯開 1 個）', .true.)
  cv = -999
  call run('k_nax4', [ba, bb, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_c('k_nax4  不對齊（錯開 1 個）', .false.)
  hv = -1
  call run('k_nax5', [ba, bb, bh, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_h('k_nax5  不對齊（錯開 1 個）')
  call fill_hb()
  cv = -999
  call run('k_nax6', [ba, bbh, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_c('k_nax6  不對齊（錯開 1 個）', .false.)
  cv = -999
  call run('k_nax7', [ba, bbh, bc, bd], [ndim/128, mdim/16, 1], [128, 1, 1])
  call check_c('k_nax7  不對齊（錯開 1 個）', .true.)
  sh = 0

  if (nfail > 0) then
     print '(A,I0,A)', '有 ', nfail, ' 項不通過'; call exit(1)
  end if
  print '(A)', '全部通過'

contains
  subroutine fill_hb()                    ! bv 的 half 版；位址錯開 4 位元組 = 2 個 half，所以 hb 比 bv 多錯開 sh 個
    integer :: i2
    hb = 0
    do i2 = 1, ndim*kdim + 4 - sh
       hb(i2 + 2*sh - sh) = f2h_bits(bv(i2))
    end do
  end subroutine

  integer(c_short) function f2h_bits(x)   ! 小整數 → half 的位元（精確）
    real(c_float), intent(in) :: x
    integer :: e, m, b
    if (x == 0) then
       f2h_bits = 0; return
    end if
    e = exponent(abs(x)) - 1 + 15
    m = nint((abs(x) / 2.0**(e - 15) - 1) * 1024)
    b = ior(ishft(e, 10), m)
    if (x < 0) b = ior(b, 32768)
    f2h_bits = int(b - merge(65536, 0, b >= 32768), c_short)
  end function

  real(8) function cfirst(i2, c2)        ! k_nax8／9 的 C(i, c) = A[i, 0:16]·Bt[n0 + c, 0:16]（c 是全域行號）
    integer, intent(in) :: i2, c2
    integer :: k2
    cfirst = 0
    do k2 = 0, 15
       cfirst = cfirst + av(i2*kdim + k2 + 1) * bv(c2*kdim + k2 + 1)
    end do
  end function

  subroutine check_d(what)
    character(*), intent(in) :: what
    integer :: i2, j2, c2, n0, nb
    real(8) :: acc
    nb = 0
    do i2 = 0, mdim - 1
       do j2 = 0, ndim - 1
          n0 = (j2/32)*32; acc = 0
          do c2 = 0, 15
             acc = acc + cfirst(i2, n0 + c2) * bv(j2*kdim + 16 + c2 + 1) + cfirst(i2, n0 + 16 + c2) * bv(j2*kdim + 32 + c2 + 1)
          end do
          if (cv(i2*ndim + j2 + 1) /= real(acc, 4)) nb = nb + 1
       end do
    end do
    call verdict(what, nb, mdim*ndim)
  end subroutine

  subroutine check_p(what)
    character(*), intent(in) :: what
    integer :: i2, j2, c2, n0, rr, nb
    real(8) :: mx, ex
    nb = 0
    do i2 = 0, mdim - 1
       rr = mod(i2, 16)
       do j2 = 0, ndim - 1
          n0 = (j2/32)*32
          mx = -1d300
          do c2 = 0, min(31, 8 + rr)
             mx = max(mx, cfirst(i2, n0 + c2) * 0.0625d0)
          end do
          if (j2 - n0 > 8 + rr) then
             ex = 0
          else
             ex = 2d0**(cfirst(i2, j2) * 0.0625d0 - mx)
          end if
          if (abs(cv(i2*ndim + j2 + 1) - ex) > 1d-5) nb = nb + 1
       end do
    end do
    call verdict(what, nb, mdim*ndim)
  end subroutine

  subroutine check_c(what, alt)           ! alt：A 當 At(K×M)、Bt 當 B(K×N)
    character(*), intent(in) :: what
    logical, intent(in) :: alt
    integer :: i2, j2, k2, nb
    real(8) :: acc
    nb = 0
    do i2 = 0, mdim - 1
       do j2 = 0, ndim - 1
          acc = 0
          do k2 = 0, kdim - 1
             if (alt) then
                acc = acc + av(k2*mdim + i2 + 1 + sh) * bv(k2*ndim + j2 + 1 + sh)
             else
                acc = acc + av(i2*kdim + k2 + 1 + sh) * bv(j2*kdim + k2 + 1 + sh)
             end if
          end do
          if (cv(i2*ndim + j2 + 1 + sh) /= real(acc, 4)) nb = nb + 1
       end do
    end do
    call verdict(what, nb, mdim*ndim)
  end subroutine

  subroutine check_h(what)                ! half 結果：和 CPU 的值差不超過 half 的半格（相對 2^-11）
    character(*), intent(in) :: what
    integer :: i2, j2, k2, nb, hb, ex, mt
    real(8) :: acc, gv
    nb = 0
    do i2 = 0, mdim - 1
       do j2 = 0, ndim - 1
          acc = 0
          do k2 = 0, kdim - 1
             acc = acc + av(i2*kdim + k2 + 1 + sh) * bv(j2*kdim + k2 + 1 + sh)
          end do
          hb = iand(int(hv(i2*ndim + j2 + 1 + 2*sh)), 65535)       ! half 的位元 → 數值
          ex = iand(ishft(hb, -10), 31); mt = iand(hb, 1023)
          if (ex == 0) then
             gv = mt * 2d0**(-24)
          else
             gv = (1 + mt / 1024d0) * 2d0**(ex - 15)
          end if
          if (iand(hb, 32768) /= 0) gv = -gv
          if (ex == 31 .or. abs(gv - acc) > abs(acc) * 2d0**(-11) * 1.0001d0) nb = nb + 1
       end do
    end do
    call verdict(what, nb, mdim*ndim)
  end subroutine

  function newbuf(nb) result(b)
    integer(8), intent(in) :: nb
    type(c_ptr) :: b
    b = msg_ll(dev, sel('newBufferWithLength:options:'), int(nb, c_long), 0_c_long)
  end function

  subroutine run(kname, bufs, groups, tsize)
    character(*), intent(in) :: kname
    type(c_ptr), intent(in) :: bufs(:)
    integer, intent(in) :: groups(3), tsize(3)
    type(c_ptr) :: fn, pso, cmd, enc, cerr
    type(c_ptr), target :: err2
    type(MTLSize), target :: grid, group
    integer :: k
    err2 = c_null_ptr
    fn = msg_p(lib, sel('newFunctionWithName:'), nsstring(kname))
    if (.not. c_associated(fn)) error stop '找不到核心'
    pso = msg_pp(dev, sel('newComputePipelineStateWithFunction:error:'), fn, c_loc(err2))
    if (.not. c_associated(pso)) then
       print '(3A)', kname, ' 建立管線失敗：', cstring(msg(err2, sel('localizedDescription'))); stop 1
    end if
    cmd = msg(queue, sel('commandBuffer')); enc = msg(cmd, sel('computeCommandEncoder'))
    call send_pp(enc, sel('setComputePipelineState:'), pso, c_null_ptr)
    do k = 1, size(bufs)
       if (k < size(bufs)) then         ! 資料緩衝區照 sh 錯開；最後一個是 dims，不動
          call send_pll(enc, sel('setBuffer:offset:atIndex:'), bufs(k), int(4*sh, c_long), int(k-1, c_long))
       else
          call send_pll(enc, sel('setBuffer:offset:atIndex:'), bufs(k), 0_c_long, int(k-1, c_long))
       end if
    end do
    grid = MTLSize(int(groups(1), c_long), int(groups(2), c_long), int(groups(3), c_long))
    group = MTLSize(int(tsize(1), c_long), int(tsize(2), c_long), int(tsize(3), c_long))
    call send_pp(enc, sel('dispatchThreadgroups:threadsPerThreadgroup:'), c_loc(grid), c_loc(group))
    call send(enc, sel('endEncoding')); call send(cmd, sel('commit')); call send(cmd, sel('waitUntilCompleted'))
    cerr = msg(cmd, sel('error'))
    if (c_associated(cerr)) then
       print '(3A)', kname, ' 執行失敗：', cstring(msg(cerr, sel('localizedDescription'))); stop 1
    end if
  end subroutine

  subroutine verdict(what, nbad, ntot)
    character(*), intent(in) :: what
    integer, intent(in) :: nbad, ntot
    if (nbad == 0) then
       print '(A,A,I0,A,I0)', what, '：通過 ', ntot, '/', ntot
    else
       print '(A,A,I0,A,I0,A)', what, '：錯 ', nbad, '／', ntot, ' ✗'
       nfail = nfail + 1
    end if
  end subroutine
end program
