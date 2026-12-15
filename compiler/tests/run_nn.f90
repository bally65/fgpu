! run_nn.f90 — 跑 FORTRAN 編出來的 softmax / GELU / RMSNorm GPU 核心，和 CPU 雙精度答案比誤差、比速度
program run_nn
  use objc_rt
  implicit none
  integer :: nbad_nn = 0
  integer, parameter :: rows = 8192, ncol = 1024, ng = 4*1024*1024
  type(c_ptr), target :: err
  type(c_ptr) :: dev, queue, lib, url
  type(c_ptr) :: bS, bn, bx, by, bw, beps
  real(c_float), pointer :: S(:,:), x(:), y(:), w(:), X2(:,:), peps(:)
  integer(c_int), pointer :: pn(:)
  real(c_float), allocatable :: S0(:,:), X0(:,:)
  real(8), allocatable :: ref(:)
  real(8) :: m, z, emax, tg, tc, ss
  integer :: r, j, i
  integer(8) :: c0, c1, rate

  call objc_init()
  dev = MTLCreateSystemDefaultDevice(); queue = msg(dev, sel('newCommandQueue')); err = c_null_ptr
  url = msg_p(cls('NSURL'), sel('fileURLWithPath:'), nsstring('kernels/nn.metallib'))
  lib = msg_pp(dev, sel('newLibraryWithURL:error:'), url, c_loc(err))
  if (.not. c_associated(lib)) error stop '載入 nn.metallib 失敗'
  call system_clock(c0, rate)

  ! ---------- softmax ----------
  bS = newbuf(4_8*rows*ncol); bn = newbuf(4_8)
  call c_f_pointer(msg(bS, sel('contents')), S, [ncol, rows]); call c_f_pointer(msg(bn, sel('contents')), pn, [1])
  pn(1) = ncol
  allocate(S0(ncol, rows))
  do r = 1, rows
     do j = 1, ncol
        S0(j, r) = 8 * sin(0.37 * j + 1.3 * r) + 0.01 * j      ! 分數範圍約 -8～18，exp 會很懸殊
     end do
  end do
  S = S0
  tg = run('softmax', [bS, bn], rows)
  allocate(ref(ncol)); emax = 0
  do r = 1, rows
     m = maxval(real(S0(:, r), 8)); ref = exp(real(S0(:, r), 8) - m); ref = ref / sum(ref)
     emax = max(emax, maxval(abs(real(S(:, r), 8) - ref)))
  end do
  call system_clock(c0)
  !$omp parallel do private(m, z)
  do r = 1, rows
     m = maxval(S0(:, r)); S0(:, r) = exp(S0(:, r) - real(m, 4)); z = sum(S0(:, r)); S0(:, r) = S0(:, r) / real(z, 4)
  end do
  call system_clock(c1); tc = real(c1 - c0, 8) / rate
  call report('softmax（8192 列 × 1024）', emax, '最大絕對誤差', tg, tc)
  if (emax > 1d-6) nbad_nn = nbad_nn + 1             ! 門檻：絕對誤差 1e-6（實測約 5e-8）
  print '(A,F12.9)', '      列總和偏離 1 最多：', maxval(abs(sum(real(S, 8), dim=1) - 1))

  ! ---------- GELU ----------
  bx = newbuf(4_8*ng); by = newbuf(4_8*ng)
  call c_f_pointer(msg(bx, sel('contents')), x, [ng]); call c_f_pointer(msg(by, sel('contents')), y, [ng])
  do i = 1, ng
     x(i) = real(-8 + 16 * (i - 0.5d0) / ng, 4)
  end do
  tg = run('gelu', [bx, by], ng)
  emax = 0
  do i = 1, ng
     m = x(i); m = 0.5d0 * m * (1 + tanh(0.7978845608d0 * (m + 0.044715d0 * m**3)))
     emax = max(emax, abs(y(i) - m) / max(abs(m), 1d-3))
  end do
  call system_clock(c0)
  !$omp parallel do
  do i = 1, ng
     y(i) = 0.5 * x(i) * (1 + tanh(0.7978845608 * (x(i) + 0.044715 * x(i)**3)))
  end do
  call system_clock(c1); tc = real(c1 - c0, 8) / rate
  call report('GELU（400 萬個數）', emax, '最大相對誤差', tg, tc)
  if (emax > 1d-3) nbad_nn = nbad_nn + 1             ! 門檻：相對誤差 1e-3（實測約 3e-4）

  ! ---------- RMSNorm ----------
  bw = newbuf(4_8*ncol); beps = newbuf(4_8)
  call c_f_pointer(msg(bS, sel('contents')), X2, [ncol, rows])
  call c_f_pointer(msg(bw, sel('contents')), w, [ncol]); call c_f_pointer(msg(beps, sel('contents')), peps, [1])
  peps(1) = 1e-6
  do j = 1, ncol
     w(j) = 0.5 + 0.001 * j
  end do
  allocate(X0(ncol, rows))
  do r = 1, rows
     do j = 1, ncol
        X0(j, r) = cos(0.11 * j * r) * (1 + mod(r, 7))
     end do
  end do
  X2 = X0
  tg = run('rmsnorm', [bS, bw, bn, beps], rows)
  emax = 0
  do r = 1, rows
     ss = 1 / sqrt(sum(real(X0(:, r), 8)**2) / ncol + 1d-6)
     emax = max(emax, maxval(abs(real(X2(:, r), 8) - real(X0(:, r), 8) * ss * w) / (abs(real(X0(:, r), 8) * ss * w) + 1d-6)))
  end do
  call system_clock(c0)
  !$omp parallel do private(ss)
  do r = 1, rows
     ss = 1 / sqrt(sum(X0(:, r)**2) / ncol + 1e-6); X0(:, r) = X0(:, r) * real(ss, 4) * w
  end do
  call system_clock(c1); tc = real(c1 - c0, 8) / rate
  call report('RMSNorm（8192 × 1024）', emax, '最大相對誤差', tg, tc)
  if (emax > 1d-5) nbad_nn = nbad_nn + 1             ! 門檻：相對誤差 1e-5（實測約 1e-6）
  if (nbad_nn > 0) then
     print '(A,I0,A)', '有 ', nbad_nn, ' 項超過門檻'; call exit(1)
  end if

contains
  function newbuf(nbytes) result(b)
    integer(8), intent(in) :: nbytes
    type(c_ptr) :: b
    b = msg_ll(dev, sel('newBufferWithLength:options:'), int(nbytes, c_long), 0_c_long)
  end function

  real(8) function run(name, bufs, nthreads)          ! 派一次工作，回傳 GPU 耗時（秒）
    character(*), intent(in) :: name
    type(c_ptr), intent(in) :: bufs(:)
    integer, intent(in) :: nthreads
    type(c_ptr) :: fn, pso, cmd, enc
    type(MTLSize), target :: grid, group
    integer :: k
    integer(8) :: t0, t1
    fn = msg_p(lib, sel('newFunctionWithName:'), nsstring(name))
    pso = msg_pp(dev, sel('newComputePipelineStateWithFunction:error:'), fn, c_loc(err))
    if (.not. c_associated(pso)) then
       print '(4A)', name, ' 管線失敗：', cstring(msg(err, sel('localizedDescription'))); stop 1
    end if
    grid = MTLSize(nthreads, 1, 1); group = MTLSize(64, 1, 1)
    call system_clock(t0)
    cmd = msg(queue, sel('commandBuffer')); enc = msg(cmd, sel('computeCommandEncoder'))
    call send_pp(enc, sel('setComputePipelineState:'), pso, c_null_ptr)
    do k = 1, size(bufs)
       call send_pll(enc, sel('setBuffer:offset:atIndex:'), bufs(k), 0_c_long, int(k - 1, c_long))
    end do
    call send_pp(enc, sel('dispatchThreads:threadsPerThreadgroup:'), c_loc(grid), c_loc(group))
    call send(enc, sel('endEncoding')); call send(cmd, sel('commit')); call send(cmd, sel('waitUntilCompleted'))
    call system_clock(t1); run = real(t1 - t0, 8) / rate
  end function

  subroutine report(title, e, ename, tg, tc)
    character(*), intent(in) :: title, ename
    real(8), intent(in) :: e, tg, tc
    print '(A)', title
    print '(3A,ES9.2,A,F7.2,A,F7.2,A)', '      ', ename, ' ', e, '   GPU ', tg*1d3, ' ms   CPU 全核心 ', tc*1d3, ' ms'
  end subroutine
end program
