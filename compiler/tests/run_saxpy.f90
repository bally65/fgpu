! run_saxpy.f90 — FORTRAN 主程式：載入 .metallib，在 GPU 跑 saxpy（y = a*x + y），和 CPU 答案核對
! 用法：run_saxpy <metallib 檔> <核心函式名>
program run_saxpy
  use objc_rt
  implicit none
  integer, parameter :: n = 1000000
  character(512) :: path, kname
  type(c_ptr), target :: err
  type(c_ptr) :: dev, queue, url, lib, fn, pso, bx, by, ba, cmd, enc
  type(MTLSize), target :: grid, group
  real(c_float), pointer :: x(:), y(:), a(:)
  real(c_float), allocatable :: yref(:)
  integer :: i

  call get_command_argument(1, path); call get_command_argument(2, kname)
  call objc_init()
  dev = MTLCreateSystemDefaultDevice(); queue = msg(dev, sel('newCommandQueue'))
  err = c_null_ptr
  url = msg_p(cls('NSURL'), sel('fileURLWithPath:'), nsstring(trim(path)))
  lib = msg_pp(dev, sel('newLibraryWithURL:error:'), url, c_loc(err))
  if (.not. c_associated(lib)) then
     print '(2A)', 'GPU 驅動拒絕這個 metallib：', cstring(msg(err, sel('localizedDescription'))); stop 1
  end if
  fn = msg_p(lib, sel('newFunctionWithName:'), nsstring(trim(kname)))
  if (.not. c_associated(fn)) then; print *, '找不到核心函式'; stop 1; end if
  pso = msg_pp(dev, sel('newComputePipelineStateWithFunction:error:'), fn, c_loc(err))
  if (.not. c_associated(pso)) then
     print '(2A)', '建立管線失敗：', cstring(msg(err, sel('localizedDescription'))); stop 1
  end if

  bx = msg_ll(dev, sel('newBufferWithLength:options:'), int(4*n, c_long), 0_c_long)
  by = msg_ll(dev, sel('newBufferWithLength:options:'), int(4*n, c_long), 0_c_long)
  ba = msg_ll(dev, sel('newBufferWithLength:options:'), 4_c_long, 0_c_long)
  call c_f_pointer(msg(bx, sel('contents')), x, [n])
  call c_f_pointer(msg(by, sel('contents')), y, [n])
  call c_f_pointer(msg(ba, sel('contents')), a, [1])
  do i = 1, n
     x(i) = real(mod(i, 97), c_float) / 4
     y(i) = real(mod(i, 13), c_float) / 2
  end do
  a(1) = 3.0
  yref = a(1)*x + y                                  ! CPU 標準答案

  grid = MTLSize(n, 1, 1); group = MTLSize(256, 1, 1)
  cmd = msg(queue, sel('commandBuffer')); enc = msg(cmd, sel('computeCommandEncoder'))
  call send_pp(enc, sel('setComputePipelineState:'), pso, c_null_ptr)
  call send_pll(enc, sel('setBuffer:offset:atIndex:'), bx, 0_c_long, 0_c_long)
  call send_pll(enc, sel('setBuffer:offset:atIndex:'), by, 0_c_long, 1_c_long)
  call send_pll(enc, sel('setBuffer:offset:atIndex:'), ba, 0_c_long, 2_c_long)
  call send_pp(enc, sel('dispatchThreads:threadsPerThreadgroup:'), c_loc(grid), c_loc(group))
  call send(enc, sel('endEncoding')); call send(cmd, sel('commit')); call send(cmd, sel('waitUntilCompleted'))

  print '(A,I0,A,I0)', '答對的元素：', count(y == yref), ' / ', n
  if (count(y == yref) /= n) call exit(1)              ! 要全部逐值相同
  print '(A,3F9.2)', 'GPU 前 3 個：', y(1:3)
  print '(A,3F9.2)', 'CPU 前 3 個：', yref(1:3)
end program
