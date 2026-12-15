! 神經網路常用運算，全部用 FORTRAN 寫、編譯到 Apple GPU

! softmax：每條執行緒負責一列（注意力分數那種），三趟迴圈：找最大值 → 指數加總 → 正規化
subroutine softmax(r, S, ncol) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: r
  real(c_float) :: S(0:*)
  integer(c_int) :: ncol
  integer(c_int) :: j, base
  real(c_float) :: m, z
  base = r * ncol
  m = S(base)
  do j = 1, ncol - 1
     m = max(m, S(base + j))
  end do
  z = 0
  do j = 0, ncol - 1
     S(base + j) = exp(S(base + j) - m)
     z = z + S(base + j)
  end do
  do j = 0, ncol - 1
     S(base + j) = S(base + j) / z
  end do
end subroutine

! GELU（GPT 系列用的 tanh 近似版）
subroutine gelu(i, x, y) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*), a
  a = x(i)
  y(i) = 0.5 * a * (1 + tanh(0.7978845608 * (a + 0.044715 * a**3)))
end subroutine

! RMSNorm（Qwen3 用的）：每條執行緒正規化一個向量
subroutine rmsnorm(r, x, w, d, eps) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: r
  real(c_float) :: x(0:*), w(0:*)
  integer(c_int) :: d
  real(c_float) :: eps
  integer(c_int) :: j
  real(c_float) :: ss
  ss = 0
  do j = 0, d - 1
     ss = ss + x(r*d + j)**2
  end do
  ss = 1 / sqrt(ss / d + eps)
  do j = 0, d - 1
     x(r*d + j) = x(r*d + j) * ss * w(j)
  end do
end subroutine
