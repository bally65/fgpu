! Same adapter and model as the Qwen3 draft path, synthetic input.
program bench
  use core_adapter
  implicit none
  integer(c_int16_t),target :: x(1024,64)
  real(c_float),target :: y(1024,64),ref(1024,64)
  integer :: i,j,cpu,status,pass
  integer(8) :: a,b,rate
  character(1024) :: model
  call get_command_argument(1,model)
  do j=1,64
     do i=1,1024
        ! finite FP16 values around +/- 0.125, reproducible across runs
        x(i,j)=int(12288+mod(i*73+j*51,1024)-32768*mod(i+j,2),c_int16_t)
     end do
  end do
  do pass=1,6
     cpu=mod(pass,2)
     status=fg_load(trim(model)//c_null_char,cpu)
     if (status/=0) error stop 'model load failed'
     do i=1,55
        if (i==6) call system_clock(a,rate)
        status=fg_predict(c_loc(x),c_loc(y),64)
        if (status/=0) error stop 'prediction failed'
     end do
     call system_clock(b)
     if (cpu==1) ref=y
     write(*,'(A,I1,A,F10.5,A,F10.6)') 'cpu_only=',cpu,' ms/call=',(b-a)*20d0/rate, &
       ' rel_L2_vs_cpu=',sqrt(sum((real(y,8)-ref)**2)/sum(real(ref,8)**2))
  end do
end program
