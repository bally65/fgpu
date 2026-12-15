! run_unary.f90 — 逐一執行 y = f(x) 的 GPU 核心，和雙精度標準答案比，算 ulp 誤差
! 用法：run_unary <metallib> <函式名…>（函式名不含 k_ 前綴）
! 設 FG_MAX_ULP=4 時，GPU 誤差超過就算失敗；找不到核心、管線失敗也算失敗（結束碼 = 失敗數）
program run_unary
  use objc_rt
  implicit none
  integer, parameter :: n = 1000000
  character(64) :: nm
  character(512) :: path
  type(c_ptr), target :: err
  type(c_ptr) :: dev, queue, url, lib, fn, pso, bx, by, cmd, enc
  type(MTLSize), target :: grid, group
  real(c_float), pointer :: x(:), y(:)
  real(8) :: lo, hi, ref, eg, ec, emaxg, emaxc
  real(4) :: cpu
  integer :: i, k, nbad, envlen
  real(8) :: maxulp
  character(32) :: ebuf

  call get_command_argument(1, path)
  nbad = 0; maxulp = -1
  call get_environment_variable('FG_MAX_ULP', ebuf, length=envlen)
  if (envlen > 0) read(ebuf, *) maxulp
  call objc_init()
  dev = MTLCreateSystemDefaultDevice(); queue = msg(dev, sel('newCommandQueue')); err = c_null_ptr
  url = msg_p(cls('NSURL'), sel('fileURLWithPath:'), nsstring(trim(path)))
  lib = msg_pp(dev, sel('newLibraryWithURL:error:'), url, c_loc(err))
  if (.not. c_associated(lib)) then; print '(2A)', '驅動拒絕：', cstring(msg(err, sel('localizedDescription'))); stop 1; end if
  bx = msg_ll(dev, sel('newBufferWithLength:options:'), int(4*n, c_long), 0_c_long)
  by = msg_ll(dev, sel('newBufferWithLength:options:'), int(4*n, c_long), 0_c_long)
  call c_f_pointer(msg(bx, sel('contents')), x, [n]); call c_f_pointer(msg(by, sel('contents')), y, [n])
  print '(A)', '函式        輸入範圍              GPU 最大誤差(ulp)   CPU float 最大誤差(ulp)'

  do k = 2, command_argument_count()
     call get_command_argument(k, nm)
     select case (trim(nm))
     case ('log', 'log10', 'sqrt', 'pow15'); lo = 1d-3; hi = 100
     case ('asin', 'acos');                  lo = -1;   hi = 1
     case ('sinh', 'cosh', 'exp');           lo = -10;  hi = 10
     case default;                           lo = -10;  hi = 10
     end select
     do i = 1, n
        x(i) = real(lo + (hi - lo) * (i - 0.5d0) / n, 4)
     end do
     fn = msg_p(lib, sel('newFunctionWithName:'), nsstring('k_'//trim(nm)))
     if (.not. c_associated(fn)) then; print '(3A)', '  ', trim(nm), '：metallib 裡沒有這個核心'; nbad = nbad + 1; cycle; end if
     pso = msg_pp(dev, sel('newComputePipelineStateWithFunction:error:'), fn, c_loc(err))
     if (.not. c_associated(pso)) then; print '(4A)', '  ', trim(nm), ' 管線失敗：', cstring(msg(err, sel('localizedDescription'))); nbad = nbad + 1; cycle; end if
     grid = MTLSize(n, 1, 1); group = MTLSize(256, 1, 1)
     cmd = msg(queue, sel('commandBuffer')); enc = msg(cmd, sel('computeCommandEncoder'))
     call send_pp(enc, sel('setComputePipelineState:'), pso, c_null_ptr)
     call send_pll(enc, sel('setBuffer:offset:atIndex:'), bx, 0_c_long, 0_c_long)
     call send_pll(enc, sel('setBuffer:offset:atIndex:'), by, 0_c_long, 1_c_long)
     call send_pp(enc, sel('dispatchThreads:threadsPerThreadgroup:'), c_loc(grid), c_loc(group))
     call send(enc, sel('endEncoding')); call send(cmd, sel('commit')); call send(cmd, sel('waitUntilCompleted'))

     emaxg = 0; emaxc = 0
     do i = 1, n
        call refs(trim(nm), x(i), ref, cpu)
        eg = abs(real(y(i), 8) - ref) / max(real(spacing(real(ref, 4)), 8), 1d-45)
        ec = abs(real(cpu, 8) - ref)  / max(real(spacing(real(ref, 4)), 8), 1d-45)
        emaxg = max(emaxg, eg); emaxc = max(emaxc, ec)
     end do
     print '(2X,A10,F8.3,A,F8.3,F16.2,F22.2)', nm, lo, ' ～', hi, emaxg, emaxc
     if (maxulp >= 0 .and. emaxg > maxulp) then
        print '(3A,F6.1,A)', '  ✗ ', trim(nm), ' 超過 ', maxulp, ' ulp'; nbad = nbad + 1
     end if
  end do
  if (nbad > 0) call exit(nbad)
contains
  subroutine refs(f, a, r, c)       ! r：雙精度標準答案；c：CPU 單精度結果
    character(*), intent(in) :: f
    real(4), intent(in) :: a
    real(8), intent(out) :: r
    real(4), intent(out) :: c
    real(8) :: d
    d = a
    select case (f)
    case ('exp');    r = exp(d);    c = exp(a)
    case ('log');    r = log(d);    c = log(a)
    case ('sqrt');   r = sqrt(d);   c = sqrt(a)
    case ('tanh');   r = tanh(d);   c = tanh(a)
    case ('sin');    r = sin(d);    c = sin(a)
    case ('cos');    r = cos(d);    c = cos(a)
    case ('tan');    r = tan(d);    c = tan(a)
    case ('atan');   r = atan(d);   c = atan(a)
    case ('asin');   r = asin(d);   c = asin(a)
    case ('acos');   r = acos(d);   c = acos(a)
    case ('sinh');   r = sinh(d);   c = sinh(a)
    case ('cosh');   r = cosh(d);   c = cosh(a)
    case ('log10');  r = log10(d);  c = log10(a)
    case ('pow15');  r = d**1.5d0;  c = a**1.5
    case ('atan2');  r = atan2(d, 2d0); c = atan2(a, 2.0)
    case ('hypot');  r = hypot(d, 2d0); c = hypot(a, 2.0)
    case ('mod');    r = mod(d, real(0.3, 8));    c = mod(a, 0.3)
    case ('modulo'); r = modulo(d, real(0.3, 8)); c = modulo(a, 0.3)
    case ('nint');   r = nint(a);   c = real(nint(a))
    case ('int');    r = int(a);    c = real(int(a))
    case ('floor');  r = floor(a);  c = real(floor(a))
    case ('abs');    r = abs(d);    c = abs(a)
    case ('max');    r = max(d, 0.5d0); c = max(a, 0.5)
    case ('min');    r = min(d, 0.5d0); c = min(a, 0.5)
    case ('sign');   r = sign(2d0, d);  c = sign(2.0, a)
    case default;    r = 0; c = 0
    end select
  end subroutine
end program
