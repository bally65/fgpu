! run_mat.f90 — 在 GPU 上跑 kernels/mat.metallib 的 3 個矩陣指令測試核心，和 CPU 答案逐一比對
! 輸入都是小整數，乘加結果是精確的整數，可以用 == 比
program run_mat
  use objc_rt
  implicit none
  integer, parameter :: mdim = 128, ndim = 192, kdim = 96
  type(c_ptr), target :: err
  type(c_ptr) :: dev, queue, lib, url, ba, bb, bc, bd
  real(c_float), pointer :: av(:), bv(:), cv(:)
  integer(c_int), pointer :: dv(:)
  real(c_float), allocatable :: c0(:), want(:)
  integer :: ii, jj, kk, nbad, nfail
  real(8) :: ss

  call objc_init()
  dev = MTLCreateSystemDefaultDevice(); queue = msg(dev, sel('newCommandQueue')); err = c_null_ptr
  url = msg_p(cls('NSURL'), sel('fileURLWithPath:'), nsstring('kernels/mat.metallib'))
  lib = msg_pp(dev, sel('newLibraryWithURL:error:'), url, c_loc(err))
  if (.not. c_associated(lib)) error stop '載入 mat.metallib 失敗'
  nfail = 0
  ba = newbuf(4_8*mdim*kdim); bb = newbuf(4_8*ndim*kdim); bc = newbuf(4_8*mdim*ndim); bd = newbuf(16_8)
  call c_f_pointer(msg(ba, sel('contents')), av, [mdim*kdim]); call c_f_pointer(msg(bb, sel('contents')), bv, [ndim*kdim])
  call c_f_pointer(msg(bc, sel('contents')), cv, [mdim*ndim]); call c_f_pointer(msg(bd, sel('contents')), dv, [4])
  do ii = 1, mdim*kdim
     av(ii) = real(mod(ii*7, 11) - 5, 4)
  end do
  do ii = 1, ndim*kdim
     bv(ii) = real(mod(ii*5, 13) - 6, 4)
  end do

  ! ---- 1. 單一個 8×8：c = a×b + c，以及轉置載入 ----
  allocate(c0(128), want(128))
  do ii = 1, 128
     cv(ii) = real(mod(ii*3, 7) - 3, 4)
  end do
  c0 = cv(1:128)
  call run('k_mm8', [ba, bb, bc], [1, 1, 1], [32, 1, 1])
  do ii = 0, 7                                   ! 列優先：第 ii 列第 jj 行 = 位置 ii*8 + jj
     do jj = 0, 7
        ss = c0(ii*8 + jj + 1)
        do kk = 0, 7
           ss = ss + av(ii*8 + kk + 1) * bv(kk*8 + jj + 1)
        end do
        want(ii*8 + jj + 1) = real(ss, 4)
        want(64 + ii*8 + jj + 1) = bv(jj*8 + ii + 1)      ! 轉置
     end do
  end do
  nbad = count(cv(1:128) /= want)
  call verdict('k_mm8   8×8 乘加＋轉置載入', nbad, 128)

  ! ---- 2. 矩陣乘法 C = A·Btᵀ（128×192，K = 96）----
  cv = -999
  dv(1:3) = [mdim, ndim, kdim]
  call run('k_gemm', [ba, bb, bc, bd], [mdim/64, ndim/64, 1], [128, 1, 1])
  nbad = 0
  do ii = 0, mdim - 1
     do jj = 0, ndim - 1
        ss = 0
        do kk = 0, kdim - 1
           ss = ss + av(ii*kdim + kk + 1) * bv(jj*kdim + kk + 1)
        end do
        if (cv(ii*ndim + jj + 1) /= real(ss, 4)) nbad = nbad + 1
     end do
  end do
  call verdict('k_gemm  128×192×96 矩陣乘法', nbad, mdim*ndim)

  ! ---- 3. 從共享記憶體（常數位移）載入 ----
  cv = -999
  call run('k_tgmat', [ba, bc], [1, 1, 1], [32, 1, 1])
  nbad = 0
  do ii = 0, 7
     do jj = 0, 7
        if (cv(ii*8 + jj + 1) /= av(ii*16 + 8 + jj + 1)) nbad = nbad + 1
     end do
  end do
  call verdict('k_tgmat 共享記憶體載入', nbad, 64)

  if (nfail > 0) then
     print '(A,I0,A)', '有 ', nfail, ' 項不通過'; call exit(1)
  end if
  print '(A)', '全部通過'

contains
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
       call send_pll(enc, sel('setBuffer:offset:atIndex:'), bufs(k), 0_c_long, int(k-1, c_long))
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
