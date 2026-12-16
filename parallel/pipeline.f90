! Single request at a time. Map token-major FP16 bit patterns into ANE channels.
module pipeline
  use iso_c_binding
  implicit none
  interface
    function project_block(src,dst) bind(c) result(rc)
      import
      integer(c_int16_t) :: src(*),dst(*)
      integer(c_int) :: rc
    end function
  end interface
contains
  integer(c_int) function partial(n,src,dst) bind(c)
    integer(c_int),value :: n
    integer(c_int16_t),intent(in) :: src(8192,*)
    integer(c_int16_t),intent(out) :: dst(4096,*)
    integer(c_int16_t),save :: x(16,8192),y(16,4096)
    integer :: i
    partial=-1
    if (n<1.or.n>16) return
    x=0
    do i=1,n
       x(i,:)=src(:,i)
    end do
    partial=project_block(x,y)
    if (partial/=0) return
    do i=1,n
       dst(:,i)=y(i,:)
    end do
  end function

  ! Commit only the matching prefix and one authoritative correction/bonus.
  integer(c_int) function commit_count(n,guess,actual,eos) bind(c)
    integer(c_int),value :: n,eos
    integer(c_int),intent(in) :: guess(*),actual(*)
    integer :: i
    do i=1,n
       if (actual(i)==eos.or.actual(i)/=guess(i)) then
          commit_count=i
          return
       end if
    end do
    commit_count=n+1
  end function
end module
