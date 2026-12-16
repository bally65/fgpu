! Alternate build with no Objective-C Core ML bridge or Core ML linkage.
module core_adapter
  use iso_c_binding
  implicit none
contains
  integer function fg_load(path,cpu)
    character(*),intent(in) :: path
    integer,intent(in) :: cpu
    error stop 'Rebuild with WITH_COREML=1 to use the Core ML adapter'
  end function
  integer function fg_predict(src,dst,n)
    type(c_ptr),intent(in) :: src,dst
    integer,intent(in) :: n
    error stop 'Core ML disabled'
  end function
end module
