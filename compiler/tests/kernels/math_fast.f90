! 每個數學函式各一個 GPU 核心：y(i) = f(x(i))
subroutine k_exp(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = exp(a)
end subroutine
subroutine k_log(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = log(a)
end subroutine
subroutine k_sqrt(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = sqrt(a)
end subroutine
subroutine k_tanh(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = tanh(a)
end subroutine
subroutine k_sin(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = sin(a)
end subroutine
subroutine k_cos(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = cos(a)
end subroutine
subroutine k_tan(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = tan(a)
end subroutine
subroutine k_atan(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = atan(a)
end subroutine
subroutine k_asin(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = asin(a)
end subroutine
subroutine k_acos(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = acos(a)
end subroutine
subroutine k_sinh(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = sinh(a)
end subroutine
subroutine k_cosh(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = cosh(a)
end subroutine
subroutine k_log10(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = log10(a)
end subroutine
subroutine k_pow15(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = a**1.5
end subroutine
subroutine k_atan2(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = atan2(a, 2.0)
end subroutine
subroutine k_hypot(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = hypot(a, 2.0)
end subroutine
subroutine k_mod(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = mod(a, 0.3)
end subroutine
subroutine k_modulo(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = modulo(a, 0.3)
end subroutine
subroutine k_nint(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = real(nint(a))
end subroutine
subroutine k_int(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = real(int(a))
end subroutine
subroutine k_floor(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = real(floor(a))
end subroutine
subroutine k_abs(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = abs(a)
end subroutine
subroutine k_max(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = max(a, 0.5)
end subroutine
subroutine k_min(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = min(a, 0.5)
end subroutine
subroutine k_sign(i, x, y) bind(C)
  use iso_c_binding
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = sign(2.0, a)
end subroutine
