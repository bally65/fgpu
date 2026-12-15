! run_matvec.f90 — 跑 FORTRAN 編出來的 matvec 核心，和 CPU 核對、量速度
program run_matvec
  use objc_rt
  implicit none
  integer :: nbad_mv
  integer, parameter :: nin = 4096, nout = 16384
  character(512) :: path
  type(c_ptr), target :: err
  type(c_ptr) :: dev, queue, url, lib, fn, pso, bW, bx, by, bn, cmd, enc
  type(MTLSize), target :: grid, group
  real(c_float), pointer :: W(:,:), x(:), y(:)
  integer(c_int), pointer :: pn(:)
  real(c_float), allocatable :: yref(:)
  integer :: j, o, reps
  integer(8) :: c0, c1, rate
  real(8) :: t

  call get_command_argument(1, path)
  call objc_init()
  dev = MTLCreateSystemDefaultDevice(); queue = msg(dev, sel('newCommandQueue')); err = c_null_ptr
  url = msg_p(cls('NSURL'), sel('fileURLWithPath:'), nsstring(trim(path)))
  lib = msg_pp(dev, sel('newLibraryWithURL:error:'), url, c_loc(err))
  if (.not. c_associated(lib)) then; print '(2A)', '驅動拒絕：', cstring(msg(err, sel('localizedDescription'))); stop 1; end if
  fn = msg_p(lib, sel('newFunctionWithName:'), nsstring('matvec'))
  pso = msg_pp(dev, sel('newComputePipelineStateWithFunction:error:'), fn, c_loc(err))
  if (.not. c_associated(pso)) then; print '(2A)', '管線失敗：', cstring(msg(err, sel('localizedDescription'))); stop 1; end if

  bW = msg_ll(dev, sel('newBufferWithLength:options:'), int(4_8*nin*nout, c_long), 0_c_long)
  bx = msg_ll(dev, sel('newBufferWithLength:options:'), int(4*nin, c_long), 0_c_long)
  by = msg_ll(dev, sel('newBufferWithLength:options:'), int(4*nout, c_long), 0_c_long)
  bn = msg_ll(dev, sel('newBufferWithLength:options:'), 4_c_long, 0_c_long)
  call c_f_pointer(msg(bW, sel('contents')), W, [nin, nout])
  call c_f_pointer(msg(bx, sel('contents')), x, [nin])
  call c_f_pointer(msg(by, sel('contents')), y, [nout])
  call c_f_pointer(msg(bn, sel('contents')), pn, [1])
  pn(1) = nin
  do o = 1, nout
     do j = 1, nin
        W(j, o) = real(mod(j*7 + o*13, 17) - 8, c_float) / 16
     end do
  end do
  do j = 1, nin
     x(j) = real(mod(j*5, 11) - 5, c_float) / 8
  end do
  allocate(yref(nout))
  do o = 1, nout
     yref(o) = dot_product(W(:, o), x)
  end do

  grid = MTLSize(nout, 1, 1); group = MTLSize(256, 1, 1)
  call system_clock(c0, rate); reps = 0
  do
     cmd = msg(queue, sel('commandBuffer')); enc = msg(cmd, sel('computeCommandEncoder'))
     call send_pp(enc, sel('setComputePipelineState:'), pso, c_null_ptr)
     call send_pll(enc, sel('setBuffer:offset:atIndex:'), bW, 0_c_long, 0_c_long)
     call send_pll(enc, sel('setBuffer:offset:atIndex:'), bx, 0_c_long, 1_c_long)
     call send_pll(enc, sel('setBuffer:offset:atIndex:'), by, 0_c_long, 2_c_long)
     call send_pll(enc, sel('setBuffer:offset:atIndex:'), bn, 0_c_long, 3_c_long)
     call send_pp(enc, sel('dispatchThreads:threadsPerThreadgroup:'), c_loc(grid), c_loc(group))
     call send(enc, sel('endEncoding')); call send(cmd, sel('commit')); call send(cmd, sel('waitUntilCompleted'))
     reps = reps + 1; call system_clock(c1); t = real(c1-c0, 8)/rate
     if (t > 1d0) exit
  end do
  t = t / reps
  print '(A,I0,A,I0)', '答對的輸出：', count(y == yref), ' / ', nout
  nbad_mv = count(y /= yref)                         ! 要全部逐值相同（結束時用這個當結束碼）
  print '(A,4F10.4)', 'GPU 前 4 個：', y(1:4)
  print '(A,4F10.4)', 'CPU 前 4 個：', yref(1:4)
  print '(A,F8.3,A,F7.1,A)', '每次 ', t*1d3, ' ms，等效讀取 ', 4d0*nin*nout/t/1d9, ' GB/s'
  if (nbad_mv > 0) call exit(1)
end program
