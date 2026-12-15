module objc_rt
  use iso_c_binding
  implicit none

  interface
     function MTLCreateSystemDefaultDevice() bind(C, name='MTLCreateSystemDefaultDevice')
       import; type(c_ptr) :: MTLCreateSystemDefaultDevice
     end function
     function objc_getClass(name) bind(C, name='objc_getClass')
       import; character(kind=c_char) :: name(*); type(c_ptr) :: objc_getClass
     end function
     function sel_registerName(name) bind(C, name='sel_registerName')
       import; character(kind=c_char) :: name(*); type(c_ptr) :: sel_registerName
     end function
     function dlsym(handle, name) bind(C, name='dlsym')
       import; type(c_ptr), value :: handle; character(kind=c_char) :: name(*); type(c_funptr) :: dlsym
     end function
  end interface

  ! objc_msgSend 在 arm64 上必須用「確切的參數型別」呼叫，所以為每種用法各宣告一個介面
  abstract interface
     function f_id(self, op) bind(C)                       ! id   f(id, SEL)
       import; type(c_ptr), value :: self, op; type(c_ptr) :: f_id
     end function
     function f_id_p(self, op, a) bind(C)                  ! id   f(id, SEL, ptr)
       import; type(c_ptr), value :: self, op, a; type(c_ptr) :: f_id_p
     end function
     function f_id_pp(self, op, a, b) bind(C)              ! id   f(id, SEL, ptr, ptr)
       import; type(c_ptr), value :: self, op, a, b; type(c_ptr) :: f_id_pp
     end function
     function f_id_ppp(self, op, a, b, c) bind(C)          ! id   f(id, SEL, ptr, ptr, ptr)
       import; type(c_ptr), value :: self, op, a, b, c; type(c_ptr) :: f_id_ppp
     end function
     function f_id_ll(self, op, a, b) bind(C)              ! id   f(id, SEL, NSUInteger, NSUInteger)
       import; type(c_ptr), value :: self, op; integer(c_long), value :: a, b; type(c_ptr) :: f_id_ll
     end function
     subroutine s_v(self, op) bind(C)                      ! void f(id, SEL)
       import; type(c_ptr), value :: self, op
     end subroutine
     subroutine s_pll(self, op, p, a, b) bind(C)           ! void f(id, SEL, ptr, NSUInteger, NSUInteger)
       import; type(c_ptr), value :: self, op, p; integer(c_long), value :: a, b
     end subroutine
     subroutine s_pp(self, op, a, b) bind(C)               ! void f(id, SEL, ptr, ptr)
       import; type(c_ptr), value :: self, op, a, b
     end subroutine
  end interface

  procedure(f_id),     pointer :: msg      => null()
  procedure(f_id_p),   pointer :: msg_p    => null()
  procedure(f_id_pp),  pointer :: msg_pp   => null()
  procedure(f_id_ppp), pointer :: msg_ppp  => null()
  procedure(f_id_ll),  pointer :: msg_ll   => null()
  procedure(s_v),      pointer :: send     => null()
  procedure(s_pll),    pointer :: send_pll => null()
  procedure(s_pp),     pointer :: send_pp  => null()

  type, bind(C) :: MTLSize                                  ! 3 個 NSUInteger = 24 bytes
     integer(c_long) :: w, h, d
  end type

contains
  subroutine objc_init()
    type(c_funptr) :: fp
    type(c_ptr) :: rtld_default
    rtld_default = transfer(-2_c_intptr_t, rtld_default)    ! macOS 的 RTLD_DEFAULT = (void*)-2
    fp = dlsym(rtld_default, 'objc_msgSend'//c_null_char)
    if (.not. c_associated(fp)) error stop '找不到 objc_msgSend'
    call c_f_procpointer(fp, msg);    call c_f_procpointer(fp, msg_p)
    call c_f_procpointer(fp, msg_pp); call c_f_procpointer(fp, msg_ppp)
    call c_f_procpointer(fp, msg_ll); call c_f_procpointer(fp, send)
    call c_f_procpointer(fp, send_pll); call c_f_procpointer(fp, send_pp)
  end subroutine

  function sel(name)                                        ! 方法名 → SEL
    character(*), intent(in) :: name
    type(c_ptr) :: sel
    sel = sel_registerName(name//c_null_char)
  end function

  function cls(name)
    character(*), intent(in) :: name
    type(c_ptr) :: cls
    cls = objc_getClass(name//c_null_char)
  end function

  function nsstring(s)                                      ! FORTRAN 字串 → NSString
    character(*), intent(in) :: s
    type(c_ptr) :: nsstring
    character(kind=c_char, len=:), allocatable, target, save :: buf
    buf = s//c_null_char
    nsstring = msg_p(cls('NSString'), sel('stringWithUTF8String:'), c_loc(buf))
  end function

  function cstring(nsstr) result(s)                         ! NSString → FORTRAN 字串（印錯誤訊息用）
    type(c_ptr), intent(in) :: nsstr
    character(:), allocatable :: s
    character(kind=c_char), pointer :: p(:)
    integer :: n
    call c_f_pointer(msg(nsstr, sel('UTF8String')), p, [100000])
    n = 0
    do while (p(n+1) /= c_null_char); n = n + 1; end do
    allocate(character(n) :: s)
    s = transfer(p(1:n), s)
  end function
end module
