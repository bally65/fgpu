module core_adapter
  use iso_c_binding
  implicit none
  interface
     integer(c_int) function fg_load(path,cpu) bind(c)
       import
       character(c_char) :: path(*)
       integer(c_int),value :: cpu
     end function
     integer(c_int) function fg_predict(src,dst,n) bind(c)
       import
       type(c_ptr),value :: src,dst
       integer(c_int),value :: n
     end function
  end interface
end module
