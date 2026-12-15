! 邊角案例：負常數、整數陣列、巢狀迴圈、分支、型別轉換
subroutine edge(i, x, k, y, n) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*)
  integer(c_int) :: k(0:*), n
  integer(c_int) :: a, b
  real(c_float) :: s
  s = -0.3 * x(i) - 1.0e-7
  do a = 0, n - 1
     do b = 0, mod(a, 3)
        if (x(i) > 0.5) then
           s = s + real(k(a)) * 0.125 - real(b)
        else
           s = s - abs(x(i)) * 2.5e+3
        end if
     end do
  end do
  k(i) = int(s / 7.0)
  y(i) = max(s, -1.5) + min(real(k(i)), 3.25)
end subroutine
