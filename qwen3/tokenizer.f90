! Qwen3 byte-level BPE for the dense 4-bit checkpoints.
! Merges are ordered by token ID (256 + zero-based rank).
! System ICU handles NFC and Unicode regex splitting; no Python runtime.
module tokenizer
  use iso_c_binding
  implicit none
  private
  public :: load_bpe, encode_chat, print_text
  integer,parameter :: sizeh=524287, last=151642, maxlen=128
  character(maxlen),save :: bytes(0:last)
  integer,save :: lens(0:last),words(0:sizeh-1),pairs(0:sizeh-1),left(0:last),right(0:last),byteid(0:255)
  interface
    function from8(dest,cap,n,src,l,err) bind(c,name="u_strFromUTF8") result(p)
      import
      integer(c_int16_t) :: dest(*)
      integer(c_int),value :: cap,l
      integer(c_int) :: n,err
      character(c_char) :: src(*)
      type(c_ptr) :: p
    end function
    function to8(dest,cap,n,src,l,err) bind(c,name="u_strToUTF8") result(p)
      import
      character(c_char) :: dest(*)
      integer(c_int),value :: cap,l
      integer(c_int) :: n,err
      integer(c_int16_t) :: src(*)
      type(c_ptr) :: p
    end function
    function nfc(err) bind(c,name="unorm2_getNFCInstance") result(p)
      import
      integer(c_int) :: err
      type(c_ptr) :: p
    end function
    function normalize(form,src,l,dest,cap,err) bind(c,name="unorm2_normalize") result(n)
      import
      type(c_ptr),value :: form
      integer(c_int16_t) :: src(*),dest(*)
      integer(c_int),value :: l,cap
      integer(c_int) :: n,err
    end function
    function regex_open(pattern,flags,parse,err) bind(c,name="uregex_openC") result(p)
      import
      character(c_char) :: pattern(*)
      integer(c_int),value :: flags
      type(c_ptr),value :: parse
      integer(c_int) :: err
      type(c_ptr) :: p
    end function
    subroutine set_text(p,text,n,err) bind(c,name="uregex_setText")
      import
      type(c_ptr),value :: p
      integer(c_int16_t) :: text(*)
      integer(c_int),value :: n
      integer(c_int) :: err
    end subroutine
    function find_next(p,err) bind(c,name="uregex_findNext") result(ok)
      import
      type(c_ptr),value :: p
      integer(c_int) :: err
      integer(c_int8_t) :: ok
    end function
    function match_end(p,group,err) bind(c,name="uregex_end") result(idx)
      import
      type(c_ptr),value :: p
      integer(c_int),value :: group
      integer(c_int) :: err,idx
    end function
    subroutine regex_close(p) bind(c,name="uregex_close")
      import
      type(c_ptr),value :: p
    end subroutine
  end interface
contains
  integer function slot(s) result(h)
    character(*),intent(in)::s
    integer :: j,w
    h=0
    do j=1,len(s)
       h=mod(h*257+iachar(s(j:j)),sizeh)
    end do
    do
       w=words(h)
       if (w<0) return
       if (lens(w)==len(s) .and. bytes(w)==s) return
       h=mod(h+1,sizeh)
    end do
  end function

  integer function pair_slot(a,b) result(h)
    integer,intent(in)::a,b
    integer :: w
    h=int(mod(151643_8*a+b,int(sizeh,8)))
    do
       w=pairs(h)
       if (w<0) return
       if (left(w)==a .and. right(w)==b) return
       h=mod(h+1,sizeh)
    end do
  end function

  integer function symbol(s,rev) result(w)
    character(*),intent(in)::s
    integer,intent(in)::rev(0:511)
    character(maxlen)::tmp
    integer :: i,n,u
    n=0; i=1
    do while(i<=len(s))
       u=iachar(s(i:i)); i=i+1
       if (u>127) then
          if (i>len(s) .or. u>199) error stop 'unsupported merges'
          u=64*mod(u,32)+mod(iachar(s(i:i)),64); i=i+1
       end if
       if (u>511) error stop 'invalid byte alphabet'
       if (rev(u)<0 .or. n>=maxlen) error stop 'bad merge symbol'
       n=n+1; tmp(n:n)=achar(rev(u))
    end do
    w=words(slot(tmp(:n)))
    if (w<0) error stop 'unknown merge input'
  end function

  subroutine load_bpe(dir)
    character(*),intent(in)::dir
    integer :: rev(0:511),w,i,j,unit,a,b,pass,h,stat
    character(1024)::line
    logical :: visible
    words=-1; pairs=-1; rev=-1; w=0; j=256
    do pass=1,2
       do i=0,255
          visible=(i>=33.and.i<=126).or.(i>=161.and.i<=172).or.i>=174
          if (visible.neqv.(pass==1)) cycle
          if (visible) then
             rev(i)=i
          else
             rev(j)=i; j=j+1
          end if
          bytes(w)=achar(i); lens(w)=1; byteid(i)=w
          h=slot(bytes(w)(:1)); words(h)=w; w=w+1
       end do
    end do
    open(newunit=unit,file=dir//'/merges.txt',status='old',action='read')
    read(unit,'(A)') line
    do w=256,last
       read(unit,'(A)') line
       i=index(line,' ')
       if (i<2) error stop 'bad merges.txt'
       a=symbol(line(:i-1),rev); b=symbol(trim(line(i+1:)),rev)
       lens(w)=lens(a)+lens(b)
       if (lens(w)>maxlen) error stop 'merge too long'
       bytes(w)=bytes(a)(:lens(a))//bytes(b)(:lens(b))
       h=slot(bytes(w)(:lens(w))); words(h)=w
       left(w)=a; right(w)=b
       h=pair_slot(a,b); pairs(h)=w
    end do
    read(unit,'(A)',iostat=stat) line
    if (stat==0 .or. bytes(872)/='user' .or. bytes(77091)/='assistant') error stop 'wrong Qwen3 vocab'
    close(unit)
  end subroutine

  subroutine bpe(s,ids,n)
    character(*),intent(in)::s
    integer,intent(inout)::ids(:),n
    integer :: i,m,best,w,j,idx
    integer :: v(len(s))
    m=len(s)
    do i=1,m
       v(i)=byteid(iachar(s(i:i)))
    end do
    do while(m>1)
       best=last+1
       do i=1,m-1
          w=pairs(pair_slot(v(i),v(i+1)))
          if (w>=0 .and. w<best) best=w
       end do
       if (best>last) exit
       j=1; idx=0
       do while(j<=m)
          idx=idx+1
          if (j<m) then
             if (v(j)==left(best) .and. v(j+1)==right(best)) then
                v(idx)=best; j=j+2; cycle
             end if
          end if
          v(idx)=v(j); j=j+1
       end do
       m=idx
    end do
    ids(n+1:n+m)=v(:m); n=n+m
  end subroutine

  subroutine encode_chat(prompt,ids)
    character(*),intent(in)::prompt
    integer,allocatable,intent(out)::ids(:)
    character(*),parameter :: pattern="(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    type(c_ptr) :: form,rx,tmp
    integer :: cap,err,n,l,b,e,nbytes
    integer(c_int16_t),allocatable :: raw(:),txt(:)
    character(:),allocatable :: src,piece
    integer,allocatable :: v(:)
    if (index(prompt,'<|')>0.or.index(prompt,'<think>')>0.or.index(prompt,'</think>')>0) error stop 'reserved control token'
    src='user'//achar(10)//prompt
    cap=4*len(src)+32; allocate(raw(cap),txt(cap),v(4*cap+16))
    allocate(character(4*cap)::piece)
    err=0; tmp=from8(raw,cap,l,src,len(src),err)
    if (err>0) error stop 'bad UTF-8'
    form=nfc(err); l=normalize(form,raw,l,txt,cap,err)
    rx=regex_open(pattern//c_null_char,0,c_null_ptr,err)
    if (err>0) error stop 'ICU init'
    call set_text(rx,txt,l,err)
    n=1; v(1)=151644; b=0
    do while(find_next(rx,err)/=0)
       e=match_end(rx,0,err)
       tmp=to8(piece,len(piece),nbytes,txt(b+1),e-b,err)
       if (err>0) error stop 'UTF-8 conversion'
       call bpe(piece(:nbytes),v,n); b=e
    end do
    call regex_close(rx)
    if (err>0.or.b/=l) error stop 'incomplete tokenization'
    ids=[v(:n),151645,198,151644,77091,198,151667,271,151668,271]
  end subroutine

  subroutine print_text(ids)
    integer,intent(in)::ids(:)
    integer :: w,i
    do i=1,size(ids)
       w=ids(i)
       if (w>=0.and.w<=last) then
          write(*,'(A)',advance='no') bytes(w)(:lens(w))
       else if (w/=151645.and.w/=151643) then
          write(*,'(A,I0,A)',advance='no') '<token ',w,'>'
       end if
    end do
    write(*,*)
  end subroutine
end module
