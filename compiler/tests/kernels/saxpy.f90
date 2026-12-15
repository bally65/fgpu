! GPU 核心寫法規則：第一個參數（value 傳的整數）= 執行緒編號，從 0 起算
subroutine saxpy(i, x, y, a) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*)
  real(c_float) :: a
  y(i) = a * x(i) + y(i)
end subroutine
