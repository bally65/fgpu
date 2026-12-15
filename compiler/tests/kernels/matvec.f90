subroutine matvec(o, W, x, y, n) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: o            ! 執行緒編號 = 第幾個輸出
  real(c_float) :: W(0:*), x(0:*), y(0:*)
  integer(c_int) :: n
  real(c_float) :: s
  integer(c_int) :: j
  s = 0
  do j = 0, n - 1
     s = s + W(o*n + j) * x(j)
  end do
  y(o) = s
end subroutine
