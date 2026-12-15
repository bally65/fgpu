! run_simd.f90 — 在 GPU 上跑 kernels/simd.metallib 的 5 個測試核心，逐一和 CPU 算的答案比對
! 用 dispatchThreadgroups（指定群組大小與群組數，可以三維）
program run_simd
  use objc_rt
  implicit none
  integer, parameter :: ngrp = 64, gsz = 256, nthr = ngrp*gsz
  type(c_ptr), target :: err
  type(c_ptr) :: dev, queue, lib, url, bx, bi, by, bo
  real(c_float), pointer :: xv(:), yv(:)
  integer(c_int), pointer :: iv(:), ov(:)
  integer :: it, ig, il, lane, ln, sg, nbad, nfail, ix, iy, iz, k, base
  real(8) :: ref, emax
  integer, parameter :: tgx = 8, tgy = 4, tgz = 2, ngx = 5, ngy = 3, ngz = 2
  integer :: expect(12)

  call objc_init()
  dev = MTLCreateSystemDefaultDevice(); queue = msg(dev, sel('newCommandQueue')); err = c_null_ptr
  url = msg_p(cls('NSURL'), sel('fileURLWithPath:'), nsstring('kernels/simd.metallib'))
  lib = msg_pp(dev, sel('newLibraryWithURL:error:'), url, c_loc(err))
  if (.not. c_associated(lib)) error stop '載入 simd.metallib 失敗'
  nfail = 0

  bx = newbuf(4_8*nthr); bi = newbuf(4_8*nthr); by = newbuf(4_8*nthr*8); bo = newbuf(4_8*12*nthr)
  call c_f_pointer(msg(bx, sel('contents')), xv, [nthr]); call c_f_pointer(msg(bi, sel('contents')), iv, [nthr])
  call c_f_pointer(msg(by, sel('contents')), yv, [nthr*8]); call c_f_pointer(msg(bo, sel('contents')), ov, [12*nthr])
  do it = 1, nthr                                ! 整數或 1/8 的倍數：加總不會有捨入誤差，可以精確比對
     xv(it) = real(mod(it*37, 101) - 50, 4) / 8
     iv(it) = mod(it*13, 29) - 14
  end do

  ! ---- 1. 群組加總（SIMD 加總＋共享記憶體＋barrier）----
  yv = -999
  call run('k_grpsum', [bx, by], [ngrp, 1, 1], [gsz, 1, 1])
  nbad = 0
  do ig = 0, ngrp - 1
     if (yv(ig+1) /= sum(xv(ig*gsz+1:(ig+1)*gsz))) nbad = nbad + 1
  end do
  call verdict('k_grpsum  群組加總', nbad, ngrp)

  ! ---- 2. SIMD 運算 8 種 ----
  yv = -999
  call run('k_simdops', [bx, bi, by], [ngrp, 1, 1], [gsz, 1, 1])
  nbad = 0
  do it = 0, nthr - 1
     lane = mod(it, 32); base = it - lane          ! 這條執行緒所在 SIMD 群組的第 0 條
     if (lane < 31) call chk(yv(it*8+1), xv(it+2), nbad)                        ! shuffle_down 1（最後一條不比）
     call chk(yv(it*8+2), xv(base + ieor(lane, 3) + 1), nbad)                   ! shuffle_xor 3
     call chk(yv(it*8+3), xv(base + 5 + 1), nbad)                               ! broadcast 第 5 條
     call chk(yv(it*8+4), maxval(xv(base+1:base+32)), nbad)
     call chk(yv(it*8+5), minval(xv(base+1:base+32)), nbad)
     call chk(yv(it*8+6), sum(xv(base+1:base+lane)), nbad)                      ! 不含自己
     call chk(yv(it*8+7), sum(xv(base+1:base+lane+1)), nbad)                    ! 含自己
     call chk(yv(it*8+8), real(sum(iv(base+1:base+32)), 4), nbad)
  end do
  call verdict('k_simdops SIMD 8 種運算', nbad, nthr*8 - nthr/32)

  ! ---- 3. 三維派工：12 個編號 ----
  ov = -1
  call run('k_ids', [bo], [ngx, ngy, ngz], [tgx, tgy, tgz])
  nbad = 0
  do iz = 0, ngz*tgz - 1
     do iy = 0, ngy*tgy - 1
        do ix = 0, ngx*tgx - 1
           expect = [ix, iy, iz, mod(ix, tgx), mod(iy, tgy), mod(iz, tgz), ix/tgx, iy/tgy, iz/tgz, tgx, tgy, ngz]
           base = ((iz*ngy*tgy + iy)*ngx*tgx + ix)*12
           do k = 1, 12
              if (ov(base + k) /= expect(k)) nbad = nbad + 1
           end do
        end do
     end do
  end do
  call verdict('k_ids     三維派工 12 個編號', nbad, 12*ngx*ngy*ngz*tgx*tgy*tgz)

  ! ---- 4. 共享記憶體樹狀加總（迴圈裡的 barrier）----
  yv = -999
  call run('k_tree', [bx, by], [ngrp, 1, 1], [gsz, 1, 1])
  nbad = 0
  do ig = 0, ngrp - 1
     if (yv(ig+1) /= sum(xv(ig*gsz+1:(ig+1)*gsz))) nbad = nbad + 1
  end do
  call verdict('k_tree    樹狀加總', nbad, ngrp)

  ! ---- 5. 只用 SIMD 編號 ----
  ov = -1
  call run('k_lanes', [bo], [ngrp, 1, 1], [gsz, 1, 1])
  nbad = 0
  do it = 0, nthr - 1
     il = mod(it, gsz); ln = mod(il, 32); sg = il / 32
     if (ov(it+1) /= ln + 100*sg) nbad = nbad + 1
  end do
  call verdict('k_lanes   SIMD 編號', nbad, nthr)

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

  subroutine chk(got, want, nbad)
    real(c_float), intent(in) :: got, want
    integer, intent(inout) :: nbad
    if (got /= want) nbad = nbad + 1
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
