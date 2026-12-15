! f2air.f90 — FORTRAN 版的 f2air：把 flang 產生的 LLVM IR 改寫成 Apple GPU 吃的 AIR 文字格式
! 最早由一個 Python 原型移植而來，移植時對所有測試核心的輸出用 cmp 比對逐字元相同（原型不在此 repo）。
!
! 用法：f2air [--fast] <輸入.ll> <輸出.air.ll>
!
! FORTRAN GPU 核心的寫法規則：
!   * bind(C) 的 subroutine 就是一個 GPU 核心
!   * 第一個參數必須是 integer(c_int), value：執行緒編號（從 0 起）
!   * 其餘參數一律傳參考：依序對應 GPU 緩衝區 buffer(0)、buffer(1)、…
!
! 轉換策略：
!   * 所有指標一律表示成 i8 addrspace(1)*，遇到 load / store / getelementptr 才臨時 bitcast
!   * 刪掉舊版 LLVM 不認得的新語法；浮點常數改寫成 64 位元十六進位
!   * 數學函式 llvm.X.f32 → air.X.f32；MOD / MODULO / NINT / HYPOT 展開
!   * 換掉 target triple / datalayout，補上 !air.kernel 等後設資料

module f2air_m
  implicit none
  private
  public :: run_f2air

  character(*), parameter :: P = 'i8 addrspace(1)*'
  character(*), parameter :: LAYOUT = &
       'e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-' // &
       'v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-' // &
       'v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32'
  character(*), parameter :: TRIPLE = 'air64_v29-apple-macosx27.2.0'

  type str
     character(:), allocatable :: v
  end type
  type strlist
     type(str), allocatable :: a(:)
     integer :: n = 0
  end type

  character(*), parameter :: TGPTR = 'i8 addrspace(3)*'   ! 共享記憶體（threadgroup）上的指標
  character(*), parameter :: CONV_ATTR = 'attributes #90 = { convergent nounwind willreturn }'

  type(strlist) :: out, decls, globs, keep, used_nm, used_dc, knames
  type(strlist) :: kkind            ! 每個核心的參數種類字串（見 arg_kinds）
  type(strlist) :: tg_name, tg_type ! 共享記憶體陣列：全域名字（含 @）、陣列型別
  type(strlist) :: tgset            ! 目前函式裡指向共享記憶體的 SSA 名字
  type(strlist) :: matset           ! 目前函式裡代表 8×8 矩陣的 SSA 名字（FORTRAN 端是 real，AIR 端是 <64 x float>）
  type(strlist) :: mattyp           ! matset 每個名字的 AIR 型別（8×8 矩陣 <64 x float>；神經加速器 <8 x half>／<16 x half>／<16 x float>）
  character(*), parameter :: MATTY = '<64 x float>'
  character(*), parameter :: NXA = '<8 x half>', NXB = '<16 x half>', NXC = '<16 x float>'
  character(:), allocatable :: gid_param   ! 目前函式第一個參數的名字（執行緒編號）
  character(1) :: last_as = '1'     ! cast_to 最後一次用的位址空間
  logical :: any_conv = .false.     ! 有沒有用到 SIMD／barrier（要加 convergent 屬性）
  integer :: ntmp = 0
  logical :: fast = .false.

contains

  ! ================= 字串工具 =================

  subroutine add(L, s)
    type(strlist), intent(inout) :: L
    character(*), intent(in) :: s
    type(str), allocatable :: t(:)
    if (.not. allocated(L%a)) allocate(L%a(64))
    if (L%n == size(L%a)) then
       allocate(t(2*size(L%a)))
       t(1:L%n) = L%a(1:L%n)
       call move_alloc(t, L%a)
    end if
    L%n = L%n + 1
    L%a(L%n)%v = s
  end subroutine

  integer function find(L, s)
    type(strlist), intent(in) :: L
    character(*), intent(in) :: s
    integer :: k
    find = 0
    do k = 1, L%n
       if (L%a(k)%v == s .and. len(L%a(k)%v) == len(s)) then
          find = k; return
       end if
    end do
  end function

  function join(L, sep) result(r)
    type(strlist), intent(in) :: L
    character(*), intent(in) :: sep
    character(:), allocatable :: r
    integer :: k
    r = ''
    do k = 1, L%n
       if (k > 1) r = r // sep
       r = r // L%a(k)%v
    end do
  end function

  pure logical function isw(c)                 ! 正規表示式的 \w
    character, intent(in) :: c
    isw = (c >= 'a' .and. c <= 'z') .or. (c >= 'A' .and. c <= 'Z') .or. (c >= '0' .and. c <= '9') .or. c == '_'
  end function
  pure logical function isd(c)
    character, intent(in) :: c
    isd = c >= '0' .and. c <= '9'
  end function
  pure logical function ishex(c)
    character, intent(in) :: c
    ishex = isd(c) .or. (c >= 'a' .and. c <= 'f') .or. (c >= 'A' .and. c <= 'F')
  end function
  pure logical function issp(c)
    character, intent(in) :: c
    issp = c == ' ' .or. c == achar(9) .or. c == achar(10) .or. c == achar(11) .or. c == achar(12) .or. c == achar(13)
  end function

  logical function starts(s, p)
    character(*), intent(in) :: s, p
    starts = .false.
    if (len(s) >= len(p)) starts = s(1:len(p)) == p
  end function

  function strip(s) result(r)
    character(*), intent(in) :: s
    character(:), allocatable :: r
    integer :: a, b
    a = 1; b = len(s)
    do while (a <= b)
       if (.not. issp(s(a:a))) exit
       a = a + 1
    end do
    do while (b >= a)
       if (.not. issp(s(b:b))) exit
       b = b - 1
    end do
    r = s(a:b)
  end function

  function rstrip(s) result(r)
    character(*), intent(in) :: s
    character(:), allocatable :: r
    integer :: b
    b = len(s)
    do while (b >= 1)
       if (.not. issp(s(b:b))) exit
       b = b - 1
    end do
    r = s(1:b)
  end function

  function leading_ws(s) result(r)
    character(*), intent(in) :: s
    character(:), allocatable :: r
    integer :: a
    a = 1
    do while (a <= len(s))
       if (.not. issp(s(a:a))) exit
       a = a + 1
    end do
    r = s(1:a-1)
  end function

  function itoa(i) result(s)
    integer, intent(in) :: i
    character(:), allocatable :: s
    character(24) :: b
    write(b, '(I0)') i
    s = trim(b)
  end function

  ! 從位置 i 起吃掉一串 [\w.]，回傳結束位置的下一格
  integer function eat_name(s, i, extra)
    character(*), intent(in) :: s, extra
    integer, intent(in) :: i
    eat_name = i
    do while (eat_name <= len(s))
       if (.not. (isw(s(eat_name:eat_name)) .or. index(extra, s(eat_name:eat_name)) > 0)) exit
       eat_name = eat_name + 1
    end do
  end function

  ! 整個單字替換（等同 re.sub(r"\bw\b", r, s)，w 頭尾都是 \w 字元）
  function replace_word(s, w, r) result(o)
    character(*), intent(in) :: s, w, r
    character(:), allocatable :: o
    integer :: i, j
    o = ''; i = 1
    do while (i <= len(s))
       j = i + len(w) - 1
       if (j <= len(s)) then
          if (s(i:j) == w .and. bnd_before(s, i) .and. bnd_after(s, j)) then
             o = o // r; i = j + 1; cycle
          end if
       end if
       o = o // s(i:i); i = i + 1
    end do
  end function

  logical function has_word(s, w)
    character(*), intent(in) :: s, w
    integer :: i, j
    has_word = .false.
    do i = 1, len(s) - len(w) + 1
       j = i + len(w) - 1
       if (s(i:j) == w .and. bnd_before(s, i) .and. bnd_after(s, j)) then
          has_word = .true.; return
       end if
    end do
  end function

  logical function bnd_before(s, i)
    character(*), intent(in) :: s
    integer, intent(in) :: i
    bnd_before = i == 1
    if (i > 1) bnd_before = .not. isw(s(i-1:i-1))
  end function
  logical function bnd_after(s, j)
    character(*), intent(in) :: s
    integer, intent(in) :: j
    bnd_after = j == len(s)
    if (j < len(s)) bnd_after = .not. isw(s(j+1:j+1))
  end function

  ! 以最外層逗號切開（括號內的逗號不切），每段去頭尾空白
  subroutine split_top(s, L)
    character(*), intent(in) :: s
    type(strlist), intent(out) :: L
    character(:), allocatable :: cur
    integer :: i, depth
    character :: ch
    depth = 0; cur = ''
    do i = 1, len(s)
       ch = s(i:i)
       if (index('([{<', ch) > 0) depth = depth + 1
       if (index(')]}>', ch) > 0) depth = depth - 1
       if (ch == ',' .and. depth == 0) then
          call add(L, strip(cur)); cur = ''
       else
          cur = cur // ch
       end if
    end do
    if (len(strip(cur)) > 0) call add(L, strip(cur))
  end subroutine

  function first_tok(s) result(t)
    character(*), intent(in) :: s
    character(:), allocatable :: t, u
    integer :: k
    u = strip(s); k = index(u, ' ')
    if (k == 0) then
       t = u
    else
       t = u(1:k-1)
    end if
  end function
  function last_tok(s) result(t)
    character(*), intent(in) :: s
    character(:), allocatable :: t, u
    integer :: k
    u = strip(s); k = index(u, ' ', back=.true.)
    t = u(k+1:)
  end function

  subroutine fail(msg)
    character(*), intent(in) :: msg
    write(0, '(A)') 'f2air：不支援 — ' // msg
    call exit(1)
  end subroutine

  ! ================= 浮點常數 =================

  function hex64(d) result(h)              ! 64 位元十六進位寫法：0xXXXXXXXXXXXXXXXX
    real(8), intent(in) :: d
    character(:), allocatable :: h
    character(16) :: b
    integer(8) :: bits
    bits = transfer(d, bits)
    write(b, '(Z16.16)') bits
    h = '0x' // b
  end function

  ! 新版的 f0xXXXXXXXX（float 的 32 位元）→ 舊版 64 位元寫法
  function fix_f0x(s) result(o)
    character(*), intent(in) :: s
    character(:), allocatable :: o
    integer :: i, k
    integer(8) :: v8
    integer(4) :: v4
    logical :: ok
    o = ''; i = 1
    do while (i <= len(s))
       ok = .false.
       if (i + 10 <= len(s)) then
          if (s(i:i+2) == 'f0x' .and. bnd_before(s, i) .and. bnd_after(s, i+10)) then
             ok = .true.
             do k = i + 3, i + 10
                if (.not. ishex(s(k:k))) ok = .false.
             end do
          end if
       end if
       if (ok) then
          read(s(i+3:i+10), '(Z8)') v8
          if (v8 >= 2_8**31) v8 = v8 - 2_8**32
          v4 = int(v8, 4)
          o = o // hex64(real(transfer(v4, 1.0_4), 8))
          i = i + 11
       else
          o = o // s(i:i); i = i + 1
       end if
    end do
  end function

  ! 科學記號的浮點常數 → 先捨入成 float，再寫成 64 位元十六進位
  ! 等同 re.sub(r"(?<![\w.%@])(-?\d+\.\d+e[+-]\d+)\b", ...)
  function fix_sci(s) result(o)
    character(*), intent(in) :: s
    character(:), allocatable :: o
    integer :: i, e
    real(8) :: d
    logical :: ok
    o = ''; i = 1
    do while (i <= len(s))
       ok = .true.
       if (i > 1) then
          if (isw(s(i-1:i-1)) .or. index('.%@', s(i-1:i-1)) > 0) ok = .false.
       end if
       e = 0
       if (ok) e = sci_end(s, i)
       if (e > 0) then
          read(s(i:e), *) d
          o = o // hex64(real(real(d, 4), 8))
          i = e + 1
       else
          o = o // s(i:i); i = i + 1
       end if
    end do
  end function

  integer function sci_end(s, i)          ! 從 i 起比對 -?\d+\.\d+e[+-]\d+\b，成功回傳結尾位置，否則 0
    character(*), intent(in) :: s
    integer, intent(in) :: i
    integer :: j, k
    sci_end = 0; j = i
    if (s(j:j) == '-') j = j + 1
    k = j
    do while (j <= len(s))
       if (.not. isd(s(j:j))) exit
       j = j + 1
    end do
    if (j == k .or. j > len(s)) return
    if (s(j:j) /= '.') return
    j = j + 1; k = j
    do while (j <= len(s))
       if (.not. isd(s(j:j))) exit
       j = j + 1
    end do
    if (j == k .or. j + 1 > len(s)) return
    if (s(j:j) /= 'e' .or. index('+-', s(j+1:j+1)) == 0) return
    j = j + 2; k = j
    do while (j <= len(s))
       if (.not. isd(s(j:j))) exit
       j = j + 1
    end do
    if (j == k) return
    if (.not. bnd_after(s, j-1)) return
    sci_end = j - 1
  end function

  ! ================= 刪掉新語法 =================

  function drop_word_sp(s, w) result(o)    ! re.sub(r"\bw ", "", s)
    character(*), intent(in) :: s, w
    character(:), allocatable :: o
    integer :: i, j
    o = ''; i = 1
    do while (i <= len(s))
       j = i + len(w)
       if (j <= len(s)) then
          if (s(i:j) == w // ' ' .and. bnd_before(s, i)) then
             i = j + 1; cycle
          end if
       end if
       o = o // s(i:i); i = i + 1
    end do
  end function

  function fix_trunc(s) result(o)          ! re.sub(r"\btrunc (nuw |nsw )+", "trunc ", s)
    character(*), intent(in) :: s
    character(:), allocatable :: o
    integer :: i, k
    o = ''; i = 1
    do while (i <= len(s))
       if (starts(s(i:), 'trunc ') .and. bnd_before(s, i)) then
          k = i + 6
          do
             if (starts(s(k:), 'nuw ') .or. starts(s(k:), 'nsw ')) then
                k = k + 4
             else
                exit
             end if
          end do
          if (k > i + 6) then
             o = o // 'trunc '; i = k; cycle
          end if
       end if
       o = o // s(i:i); i = i + 1
    end do
  end function

  function drop_md(s) result(o)            ! re.sub(r"(, !(?:[\w.]+) !\d+)+", "", s)
    character(*), intent(in) :: s
    character(:), allocatable :: o
    integer :: i, j, k, q
    o = ''; i = 1
    do while (i <= len(s))
       if (starts(s(i:), ', !')) then
          j = i + 3
          k = eat_name(s, j, '.')
          if (k > j .and. starts(s(k:), ' !')) then
             q = k + 2
             do while (q <= len(s))
                if (.not. isd(s(q:q))) exit
                q = q + 1
             end do
             if (q > k + 2) then
                i = q; cycle
             end if
          end if
       end if
       o = o // s(i:i); i = i + 1
    end do
  end function

  function strip_new(s) result(o)
    character(*), intent(in) :: s
    character(:), allocatable :: o
    o = fix_f0x(s)
    o = fix_sci(o)
    o = drop_word_sp(o, 'nneg')
    o = drop_word_sp(o, 'samesign')
    o = drop_word_sp(o, 'disjoint')
    o = fix_trunc(o)
    o = drop_md(o)
  end function

  ! ================= 指令解析 =================

  logical function lead_name(s, name, k)   ! s 開頭是 %[\w.]+；k = 名字後一格
    character(*), intent(in) :: s
    character(:), allocatable, intent(out) :: name
    integer, intent(out) :: k
    lead_name = .false.; k = 0
    if (len(s) < 2) return
    if (s(1:1) /= '%') return
    k = eat_name(s, 2, '.')
    if (k == 2) return
    name = s(1:k-1); lead_name = .true.
  end function

  ! 在 r 裡找最左邊的 ", ptr %名字"（之前至少 1 個字元）；need_comma 時名字後還要接 ", " 和至少 1 個字元
  logical function find_ptr(r, q, pname, e, need_comma)
    character(*), intent(in) :: r
    logical, intent(in) :: need_comma
    integer, intent(out) :: q, e
    character(:), allocatable, intent(out) :: pname
    integer :: j, b0
    find_ptr = .false.
    j = 1
    do
       q = index(r(j:), ', ptr '); if (q == 0) return
       q = q + j - 1
       if (q + 6 > len(r)) return
       if (index('%@', r(q+6:q+6)) == 0) then       ! 指標要是 %區域名 或 @全域名
          j = q + 1; cycle
       end if
       b0 = q + 6
       e = eat_name(r, b0 + 1, '.')
       if (q > 1 .and. e > b0 + 1) then
          if (.not. need_comma) then
             pname = r(b0:e-1); find_ptr = .true.; return
          else if (starts(r(e:), ', ') .and. len(r) >= e + 2) then
             pname = r(b0:e-1); find_ptr = .true.; return
          end if
       end if
       j = q + 1
    end do
  end function

  ! 把指標轉成 ty 的指標；裝置記憶體是 addrspace(1)，共享記憶體是 addrspace(3)（結果記在 last_as）
  function cast_to(ptr, ty, ind) result(t)
    character(*), intent(in) :: ptr, ty, ind
    character(:), allocatable :: t
    integer :: k
    t = tmp()
    k = find(tg_name, ptr)
    if (k > 0) then
       last_as = '3'
       call add(out, ind // t // ' = bitcast ' // tg_type%a(k)%v // ' addrspace(3)* ' // ptr // ' to ' // ty // ' addrspace(3)*')
    else if (find(tgset, ptr) > 0) then
       last_as = '3'
       call add(out, ind // t // ' = bitcast ' // TGPTR // ' ' // ptr // ' to ' // ty // ' addrspace(3)*')
    else
       last_as = '1'
       call add(out, ind // t // ' = bitcast ' // P // ' ' // ptr // ' to ' // ty // ' addrspace(1)*')
    end if
  end function

  function ptr_of(as) result(r)              ! 位址空間 → 統一的位元組指標型別
    character(*), intent(in) :: as
    character(:), allocatable :: r
    if (as == '3') then
       r = TGPTR
    else
       r = P
    end if
  end function

  function tmp() result(t)
    character(:), allocatable :: t
    ntmp = ntmp + 1
    t = '%__t' // itoa(ntmp)
  end function

  subroutine body_line(line)
    character(*), intent(in) :: line
    character(:), allocatable :: ind, s, r, res, ty, base, idx, c, t, vol, pp, rest, v
    type(strlist) :: parts
    integer :: k, q, e

    ind = leading_ws(line)
    s = strip_new(strip(line))

    ! ---- getelementptr ----
    if (lead_name(s, res, k)) then
       if (starts(s(k:), ' = getelementptr ')) then
          r = s(k+17:)
          do
             if (starts(r, 'inbounds ')) then
                r = r(10:)
             else if (starts(r, 'nusw ')) then
                r = r(6:)
             else if (starts(r, 'nuw ')) then
                r = r(5:)
             else if (starts(r, 'inrange(')) then
                q = index(r, ')')
                if (q > 0 .and. len(r) > q) then
                   if (r(q+1:q+1) == ' ') then
                      r = r(q+2:); cycle
                   end if
                end if
                exit
             else
                exit
             end if
          end do
          if (find_ptr(r, q, base, e, .true.)) then
             ty = r(1:q-1); idx = r(e+2:)
             call split_top(idx, parts)
             if (parts%n /= 1) call fail('多重索引的 getelementptr：' // s)
             c = cast_to(base, ty, ind)
             t = tmp()
             call add(out, ind // t // ' = getelementptr ' // ty // ', ' // ty // ' addrspace(' // last_as // ')* ' // c // ', ' // idx)
             call add(out, ind // res // ' = bitcast ' // ty // ' addrspace(' // last_as // ')* ' // t // ' to ' // ptr_of(last_as))
             return
          end if
       end if
    end if

    ! ---- load ----
    if (lead_name(s, res, k)) then
       if (starts(s(k:), ' = load ')) then
          r = s(k+8:); vol = ''
          if (starts(r, 'volatile ')) then
             vol = 'volatile '; r = r(10:)
          end if
          if (find_ptr(r, q, pp, e, .false.)) then
             ty = r(1:q-1); rest = r(e:)
             c = cast_to(pp, ty, ind)
             call add(out, ind // res // ' = load ' // vol // ty // ', ' // ty // ' addrspace(' // last_as // ')* ' // c // rest)
             return
          end if
       end if
    end if

    ! ---- store ----
    if (starts(s, 'store ')) then
       r = s(7:); vol = ''
       if (starts(r, 'volatile ')) then
          vol = 'volatile '; r = r(10:)
       end if
       if (store_split(r, ty, v, pp, rest)) then
          c = cast_to(pp, ty, ind)
          call add(out, ind // 'store ' // vol // ty // ' ' // v // ', ' // ty // ' addrspace(' // last_as // ')* ' // c // rest)
          return
       end if
    end if

    ! ---- call ----
    if (do_call(s, ind)) return

    if (has_word(s, 'double')) call fail('Apple GPU 不支援雙精度（double / real(8)），請改用 real(c_float)：' // s)
    if (lead_name(s, res, k)) then                 ! 矩陣的 phi／select：float → <64 x float>
       if (find(matset, res) > 0) then
          call add(out, ind // replace_word(s, 'float', mattyp%a(find(matset, res))%v)); return
       end if
    end if
    if (lead_name(s, res, k)) then                 ! phi／select 產生的指標若指向共享記憶體，用 addrspace(3)
       if (find(tgset, res) > 0) then
          call add(out, ind // replace_word(s, 'ptr', TGPTR)); return
       end if
    end if
    if (index(s, 'ptr @') > 0) then
       do k = 1, tg_name%n
          if (index(s, 'ptr ' // tg_name%a(k)%v) > 0) call fail('這種寫法的共享記憶體存取還不支援：' // s)
       end do
    end if
    call add(out, ind // replace_word(s, 'ptr', P))
  end subroutine

  ! store 的 (.+) (\S+), ptr (%[\w.]+)(.*)$：貪婪 → 取最右邊符合的 ", ptr %"
  logical function store_split(r, ty, v, p, rest)
    character(*), intent(in) :: r
    character(:), allocatable, intent(out) :: ty, v, p, rest
    integer :: q, e, sp, j
    store_split = .false.
    j = len(r)
    do
       q = max(index(r(1:j), ', ptr %', back=.true.), index(r(1:j), ', ptr @', back=.true.))
       if (q == 0) return
       e = eat_name(r, q + 7, '.')
       if (e > q + 7) then
          sp = index(r(1:q-1), ' ', back=.true.)
          if (sp >= 2 .and. sp < q - 1) then
             ty = r(1:sp-1); v = r(sp+1:q-1); p = r(q+6:e-1); rest = r(e:)
             store_split = .true.; return
          end if
       end if
       if (q == 1) return
       j = q + 5
    end do
  end function

  ! ---- 函式呼叫（含數學函式對應）----
  logical function do_call(s, ind)
    character(*), intent(in) :: s, ind
    character(:), allocatable :: res, r, fmf, ret, fname, args, lhs, mid, nm, air, fn, rr, cc, t, vlist
    character(:), allocatable :: tr, tnz, trn, tpn, tsd, tfix, trp, taa, tbb, ts2
    type(strlist) :: parts, vals
    integer :: k, sp, e, L
    character(8), parameter :: fmfs(8) = [character(8) :: 'fast', 'nnan', 'ninf', 'nsz', 'arcp', 'contract', 'afn', 'reassoc']
    logical :: again

    do_call = .false.
    res = ''; r = s
    if (starts(s, '%')) then
       if (.not. lead_name(s, res, k)) return
       if (.not. starts(s(k:), ' = ')) return
       r = s(k+3:)
    end if
    if (starts(r, 'tail ')) then
       r = r(6:)
    else if (starts(r, 'musttail ')) then
       r = r(10:)
    else if (starts(r, 'notail ')) then
       r = r(8:)
    end if
    if (.not. starts(r, 'call ')) return
    r = r(6:)
    fmf = ''
    do
       again = .false.
       do k = 1, size(fmfs)
          if (starts(r, trim(fmfs(k)) // ' ')) then
             fmf = fmf // trim(fmfs(k)) // ' '; r = r(len_trim(fmfs(k))+2:); again = .true.; exit
          end if
       end do
       if (.not. again) exit
    end do
    sp = index(r, ' ')
    if (sp <= 1) return
    if (.not. starts(r(sp+1:), '@')) return
    ret = r(1:sp-1)
    rr = r(sp+2:)
    e = eat_name(rr, 1, '.$')
    if (e == 1) return
    if (.not. starts(rr(e:), '(')) return
    fname = rr(1:e-1)
    L = index(rr(e+1:), ')', back=.true.)
    if (L == 0) return
    args = rr(e+1:e+L-1)
    do_call = .true.

    lhs = ''
    if (len(res) > 0) lhs = res // ' = '
    call split_top(args, parts)
    do k = 1, parts%n
       call add(vals, last_tok(parts%a(k)%v))
    end do
    vlist = ''
    do k = 1, vals%n
       if (k > 1) vlist = vlist // ', '
       vlist = vlist // 'float ' // vals%a(k)%v
    end do

    mid = ''
    if (starts(fname, 'llvm.') .and. len(fname) > 9) then
       if (fname(len(fname)-3:) == '.f32') then
          mid = fname(6:len(fname)-4)
          if (eat_name(mid, 1, '') /= len(mid) + 1) mid = ''
       end if
    end if

    nm = precise_map(mid)
    if (len(mid) > 0 .and. len(nm) > 0) then
       if (fast .and. has_fast(nm)) then
          air = 'air.fast_' // nm // '.f32'
       else
          air = 'air.' // nm // '.f32'
       end if
       fn = use_air(air, 'float', floats(vals%n))
       call add(out, ind // lhs // 'call ' // fmf // 'float ' // fn // '(' // vlist // ')')
    else if (len(mid) > 0 .and. is_exact(mid)) then
       fn = use_air('air.fast_' // mid // '.f32', 'float', floats(vals%n))
       call add(out, ind // lhs // 'call float ' // fn // '(' // vlist // ')')
    else if (fname == 'llvm.fptosi.sat.i32.f32') then
       fn = use_air('air.convert.s.i32.f.f32', 'i32', 'float')
       call add(out, ind // lhs // 'call i32 ' // fn // '(float ' // vals%a(1)%v // ')')
    else if (fname == 'llvm.lround.i32.f32') then
       rr = use_air('air.fast_round.f32', 'float', 'float')
       cc = use_air('air.convert.s.i32.f.f32', 'i32', 'float')
       t = tmp()
       call add(out, ind // t // ' = call float ' // rr // '(float ' // vals%a(1)%v // ')')
       call add(out, ind // lhs // 'call i32 ' // cc // '(float ' // t // ')')
    else if (fname == '_FortranAModReal4') then
       fn = use_air('air.fmod.f32', 'float', 'float, float')
       call add(out, ind // lhs // 'call float ' // fn // '(float ' // vals%a(1)%v // ', float ' // vals%a(2)%v // ')')
    else if (fname == '_FortranAModuloReal4') then
       fn = use_air('air.fmod.f32', 'float', 'float, float')
       tr = tmp(); tnz = tmp(); trn = tmp(); tpn = tmp(); tsd = tmp(); tfix = tmp(); trp = tmp()
       call add(out, ind // tr // ' = call float ' // fn // '(float ' // vals%a(1)%v // ', float ' // vals%a(2)%v // ')')
       call add(out, ind // tnz // ' = fcmp une float ' // tr // ', 0.0')
       call add(out, ind // trn // ' = fcmp olt float ' // tr // ', 0.0')
       call add(out, ind // tpn // ' = fcmp olt float ' // vals%a(2)%v // ', 0.0')
       call add(out, ind // tsd // ' = xor i1 ' // trn // ', ' // tpn)
       call add(out, ind // tfix // ' = and i1 ' // tnz // ', ' // tsd)
       call add(out, ind // trp // ' = fadd float ' // tr // ', ' // vals%a(2)%v)
       call add(out, ind // lhs // 'select i1 ' // tfix // ', float ' // trp // ', float ' // tr)
    else if (fname == 'hypotf') then
       fn = use_air('air.sqrt.f32', 'float', 'float')
       taa = tmp(); tbb = tmp(); ts2 = tmp()
       call add(out, ind // taa // ' = fmul float ' // vals%a(1)%v // ', ' // vals%a(1)%v)
       call add(out, ind // tbb // ' = fmul float ' // vals%a(2)%v // ', ' // vals%a(2)%v)
       call add(out, ind // ts2 // ' = fadd float ' // taa // ', ' // tbb)
       call add(out, ind // lhs // 'call float ' // fn // '(float ' // ts2 // ')')
    else if (starts(fname, 'fg_')) then
       do k = 1, parts%n                          ! 參數是常數位移的共享記憶體指標（例如 tg_x(33)）：先展開成指令
          if (index(parts%a(k)%v, 'getelementptr') > 0) vals%a(k)%v = const_gep(parts%a(k)%v, ind)
       end do
       call fg_call(fname, ret, lhs, vals, ind)
    else if (starts(fname, 'llvm.')) then
       if (find(keep, fname) == 0) call add(keep, fname)
       call add(out, ind // replace_word(s, 'ptr', P))
    else
       call fail('GPU 上沒有這個函式：' // fname // '（FORTRAN 執行環境或 C 數學庫的呼叫無法在 GPU 上執行）')
    end if
  end function

  ! ---- fgpu 內建函式（宣告在 fgpu.inc）----
  ! 編號：fg_lid_x/y/z、fg_tgid_x/y/z、fg_gid_y/z、fg_tpg_x/y/z、fg_ntg_x/y/z、fg_lane、fg_sgid
  ! SIMD：fg_simd_sum/max/min/prefix_sum/prefix_isum(v)、fg_simd_shuffle_down/up/xor/broadcast(v, k)
  ! 同步：fg_barrier()（共享記憶體）、fg_barrier_dev()（裝置記憶體）、fg_simd_barrier()
  subroutine fg_call(fname, ret, lhs, vals, ind)
    character(*), intent(in) :: fname, ret, lhs, ind
    type(strlist), intent(in) :: vals
    character(:), allocatable :: base, suf, fn, t, vec
    integer :: comp
    character(1) :: code

    code = id_code(fname, comp)
    if (code /= ' ') then
       if (len(lhs) == 0) call fail(fname // ' 的回傳值沒有用到')
       select case (code)
       case ('l')
          call add(out, ind // lhs // 'add i32 %__lane, 0')
       case ('s')
          call add(out, ind // lhs // 'add i32 %__sgid, 0')
       case default
          vec = vec_name(code)
          call add(out, ind // lhs // 'extractelement <3 x i32> ' // vec // ', i64 ' // itoa(comp))
       end select
       return
    end if

    if (fname == 'fg_h2f') then                  ! half 的 16 位元（integer(c_short)）→ float
       if (vals%n /= 1 .or. len(lhs) == 0) call fail('fg_h2f 要一個參數，回傳值要用到')
       t = tmp()
       call add(out, ind // t // ' = bitcast i16 ' // vals%a(1)%v // ' to half')
       call add(out, ind // lhs // 'fpext half ' // t // ' to float')
       return
    end if
    if (fname == 'fg_f2h') then                  ! float → half 的 16 位元（FORTRAN 端用 integer(c_short) 存）
       if (vals%n /= 1 .or. len(lhs) == 0) call fail('fg_f2h 要一個參數，回傳值要用到')
       t = tmp()
       call add(out, ind // t // ' = fptrunc float ' // vals%a(1)%v // ' to half')
       call add(out, ind // lhs // 'bitcast half ' // t // ' to i16')
       return
    end if

    select case (fname)
    case ('fg_barrier', 'fg_barrier_dev', 'fg_simd_barrier')
       any_conv = .true.
       if (fname == 'fg_simd_barrier') then
          fn = use_air_c('air.simdgroup.barrier', 'void', 'i32, i32, i32')
          call add(out, ind // 'call void ' // fn // '(i32 2, i32 5, i32 4)')
       else if (fname == 'fg_barrier_dev') then
          fn = use_air_c('air.wg.barrier', 'void', 'i32, i32, i32')
          call add(out, ind // 'call void ' // fn // '(i32 1, i32 5, i32 1)')
       else
          fn = use_air_c('air.wg.barrier', 'void', 'i32, i32, i32')
          call add(out, ind // 'call void ' // fn // '(i32 2, i32 5, i32 1)')
       end if
       return
    end select

    if (starts(fname, 'fg_mat_')) then
       call mat_call(fname, lhs, vals, ind)
       return
    end if
    if (starts(fname, 'fg_nax_')) then
       call nax_call(fname, lhs, vals, ind)
       return
    end if
    if (.not. starts(fname, 'fg_simd_')) call fail('不認得的 fgpu 內建函式：' // fname)
    any_conv = .true.
    select case (ret)
    case ('float'); suf = '.f32'
    case ('i32');   suf = '.s.i32'
    case default;   call fail(fname // '：只支援 real(c_float) 或 integer(c_int)')
    end select
    base = fname(4:)
    if (ret == 'i32' .and. len(base) > 2) then          ! 整數版寫成 fg_simd_sum_i 等
       if (base(len(base)-1:) == '_i') base = base(1:len(base)-2)
    end if
    select case (base)
    case ('simd_sum', 'simd_max', 'simd_min')
       fn = use_air_c('air.' // base // suf, ret, ret)
       call add(out, ind // lhs // 'call ' // ret // ' ' // fn // '(' // ret // ' ' // vals%a(1)%v // ')')
    case ('simd_prefix_sum', 'simd_prefix_isum')
       if (base == 'simd_prefix_sum') then
          base = 'simd_prefix_exclusive_sum'
       else
          base = 'simd_prefix_inclusive_sum'
       end if
       fn = use_air_c('air.' // base // suf, ret, ret)
       call add(out, ind // lhs // 'call ' // ret // ' ' // fn // '(' // ret // ' ' // vals%a(1)%v // ')')
    case ('simd_shuffle_down', 'simd_shuffle_up', 'simd_shuffle_xor', 'simd_broadcast')
       if (vals%n /= 2) call fail(fname // ' 要兩個參數')
       t = tmp()
       call add(out, ind // t // ' = trunc i32 ' // vals%a(2)%v // ' to i16')
       fn = use_air_c('air.' // base // suf, ret, ret // ', i16')
       call add(out, ind // lhs // 'call ' // ret // ' ' // fn // '(' // ret // ' ' // vals%a(1)%v // ', i16 ' // t // ')')
    case default
       call fail('不認得的 SIMD 函式：' // fname)
    end select
  end subroutine

  ! ---- 神經加速器（M5，Metal 4 tensor ops）：呼叫 fgnax.metal 的輔助函式（fgpu 會把它連結進來）----
  ! 一次乘法 C(16×32) += A(16×16)·B(16×32)；A、B 載入時轉成 half，C 是 float
  ! a = fg_nax_load_a(起點, 步距)：A(m,k) = 起點[m*步距 + k]；fg_nax_load_a_t：A(m,k) = 起點[k*步距 + m]
  ! b = fg_nax_load_b(起點, 步距)：B(k,n) = 起點[k*步距 + n]；fg_nax_load_b_t：B(k,n) = 起點[n*步距 + k]
  ! c = fg_nax_zero()、c = fg_nax_mma(a, b, c)、call fg_nax_store(c, 起點, 步距)：C(m,n) → 起點[m*步距 + n]
  ! c = fg_nax_scale_rows(c, 起點)：C(m,n) *= 起點[m]
  ! a = fg_nax_load_a_h(起點, 步距)：同 load_a，但起點是 half（integer(c_short) 陣列，用 fg_f2h 寫入）
  ! fg_nax_load_b_h、fg_nax_load_bt_h：同 load_b、load_bt，起點是 half
  ! call fg_nax_store_h(c, 起點, 步距)：同 fg_nax_store，但存成 half（起點是 integer(c_short) 陣列）
  ! bt = fg_nax_load_bt(起點, 步距)、c = fg_nax_mma_bt(a, bt, c)：B(k,n) = 起點[n*步距 + k]，用轉置描述子，B 可以沿 k 一次讀 4 個
  ! fg_nax_load_a_al、fg_nax_load_a_h_al、fg_nax_load_bt_al：同名不帶 _al 的版本，但不檢查對齊（呼叫端保證起點、步距都是 4 個元素的倍數）
  ! p = fg_nax_softmax(s, 狀態, q0, k0, 縮放×log2e)：注意力的線上 softmax（因果遮罩），S 在暫存器、每列狀態放在 48 個 float（共享記憶體）
  ! a = fg_nax_load_a_c(c, 0 或 1)：C 塊的左／右半直接當 A
  ! c = fg_nax_glu(g, u)：逐元素 g·sigmoid(g)·u（gate、up 兩個 C 塊）
  ! fg_nax_load_bt_h_al：同 fg_nax_load_bt_h，不檢查對齊
  subroutine nax_call(fname, lhs, vals, ind)
    character(*), intent(in) :: fname, lhs, ind
    type(strlist), intent(in) :: vals
    character(:), allocatable :: fn, c, as, rt
    any_conv = .true.
    select case (fname)
    case ('fg_nax_zero')
       call add(out, ind // lhs // 'bitcast ' // NXC // ' zeroinitializer to ' // NXC)
    case ('fg_nax_glu')
       if (vals%n /= 2) call fail('fg_nax_glu 要兩個參數')
       fn = use_air_c(fname, NXC, NXC // ', ' // NXC)
       call add(out, ind // lhs // 'call ' // NXC // ' ' // fn // '(' // NXC // ' ' // vals%a(1)%v // ', ' // &
            NXC // ' ' // vals%a(2)%v // ')')
    case ('fg_nax_mma', 'fg_nax_mma_bt')
       if (vals%n /= 3) call fail(fname // ' 要三個參數')
       fn = use_air_c(fname, NXC, NXA // ', ' // NXB // ', ' // NXC)
       call add(out, ind // lhs // 'call ' // NXC // ' ' // fn // '(' // NXA // ' ' // vals%a(1)%v // ', ' // &
            NXB // ' ' // vals%a(2)%v // ', ' // NXC // ' ' // vals%a(3)%v // ')')
    case ('fg_nax_load_a', 'fg_nax_load_a_t', 'fg_nax_load_b', 'fg_nax_load_b_t', 'fg_nax_load_bt', 'fg_nax_load_a_al', 'fg_nax_load_bt_al')
       if (vals%n /= 2) call fail(fname // ' 要兩個參數')
       c = cast_to(vals%a(1)%v, 'float', ind); as = last_as
       if (starts(fname, 'fg_nax_load_a')) then
          rt = NXA
       else
          rt = NXB
       end if
       fn = use_air_c(fname // '_p' // as, rt, 'float addrspace(' // as // ')*, i32')
       call add(out, ind // lhs // 'call ' // rt // ' ' // fn // '(float addrspace(' // as // ')* ' // c // ', i32 ' // &
            vals%a(2)%v // ')')
    case ('fg_nax_load_a_h', 'fg_nax_load_b_h', 'fg_nax_load_bt_h', 'fg_nax_load_a_h_al', 'fg_nax_load_bt_h_al')   ! 從 half（integer(c_short) 陣列）載入
       if (vals%n /= 2) call fail(fname // ' 要兩個參數')
       c = cast_to(vals%a(1)%v, 'half', ind); as = last_as
       rt = NXB
       if (starts(fname, 'fg_nax_load_a')) rt = NXA
       fn = use_air_c(fname // '_p' // as, rt, 'half addrspace(' // as // ')*, i32')
       call add(out, ind // lhs // 'call ' // rt // ' ' // fn // '(half addrspace(' // as // ')* ' // c // ', i32 ' // &
            vals%a(2)%v // ')')
    case ('fg_nax_scale_rows')
       if (vals%n /= 2) call fail('fg_nax_scale_rows 要兩個參數')
       c = cast_to(vals%a(2)%v, 'float', ind); as = last_as
       fn = use_air_c('fg_nax_scale_rows_p' // as, NXC, NXC // ', float addrspace(' // as // ')*')
       call add(out, ind // lhs // 'call ' // NXC // ' ' // fn // '(' // NXC // ' ' // vals%a(1)%v // ', float addrspace(' // &
            as // ')* ' // c // ')')
    case ('fg_nax_store_h')                       ! 存成 half（integer(c_short) 陣列）
       if (vals%n /= 3) call fail('fg_nax_store_h 要三個參數')
       c = cast_to(vals%a(2)%v, 'half', ind); as = last_as
       fn = use_air_c('fg_nax_store_h_p' // as, 'void', NXC // ', half addrspace(' // as // ')*, i32')
       call add(out, ind // 'call void ' // fn // '(' // NXC // ' ' // vals%a(1)%v // ', half addrspace(' // as // &
            ')* ' // c // ', i32 ' // vals%a(3)%v // ')')
    case ('fg_nax_softmax')                       ! 注意力線上 softmax（S 在暫存器），每列狀態放在 48 個 float
       if (vals%n /= 5) call fail('fg_nax_softmax 要五個參數')
       c = cast_to(vals%a(2)%v, 'float', ind); as = last_as
       fn = use_air_c('fg_nax_softmax_p' // as, NXC, NXC // ', float addrspace(' // as // ')*, i32, i32, float')
       call add(out, ind // lhs // 'call ' // NXC // ' ' // fn // '(' // NXC // ' ' // vals%a(1)%v // ', float addrspace(' // &
            as // ')* ' // c // ', i32 ' // vals%a(3)%v // ', i32 ' // vals%a(4)%v // ', float ' // vals%a(5)%v // ')')
    case ('fg_nax_softmax_lim')                   ! 同上，但遮罩是「key 位置 ≥ kmax」（共用前綴用）
       if (vals%n /= 5) call fail('fg_nax_softmax_lim 要五個參數')
       c = cast_to(vals%a(2)%v, 'float', ind); as = last_as
       fn = use_air_c('fg_nax_softmax_lim_p' // as, NXC, NXC // ', float addrspace(' // as // ')*, i32, i32, float')
       call add(out, ind // lhs // 'call ' // NXC // ' ' // fn // '(' // NXC // ' ' // vals%a(1)%v // ', float addrspace(' // &
            as // ')* ' // c // ', i32 ' // vals%a(3)%v // ', i32 ' // vals%a(4)%v // ', float ' // vals%a(5)%v // ')')
    case ('fg_nax_sq_lo', 'fg_nax_sq_hi')         ! A 片段第 fm 列（lo）／第 fm+8 列（hi）那 4 個元素的平方和
       if (vals%n /= 1) call fail(fname // ' 要一個參數')
       fn = use_air_c(fname, 'float', NXA)
       call add(out, ind // lhs // 'call float ' // fn // '(' // NXA // ' ' // vals%a(1)%v // ')')
    case ('fg_nax_load_a_c')                      ! C 塊的左／右半當 A
       if (vals%n /= 2) call fail('fg_nax_load_a_c 要兩個參數')
       fn = use_air_c(fname, NXA, NXC // ', i32')
       call add(out, ind // lhs // 'call ' // NXA // ' ' // fn // '(' // NXC // ' ' // vals%a(1)%v // ', i32 ' // &
            vals%a(2)%v // ')')
    case ('fg_nax_store')
       if (vals%n /= 3) call fail('fg_nax_store 要三個參數')
       c = cast_to(vals%a(2)%v, 'float', ind); as = last_as
       fn = use_air_c('fg_nax_store_p' // as, 'void', NXC // ', float addrspace(' // as // ')*, i32')
       call add(out, ind // 'call void ' // fn // '(' // NXC // ' ' // vals%a(1)%v // ', float addrspace(' // as // &
            ')* ' // c // ', i32 ' // vals%a(3)%v // ')')
    case default
       call fail('不認得的神經加速器函式：' // fname)
    end select
  end subroutine

  ! ---- 8×8 矩陣（simdgroup_matrix）----
  ! fg_mat_zero()、fg_mat_load(起點, 步距)、fg_mat_load_t(起點, 步距)（轉置）、fg_mat_mma(a, b, c) = a×b + c、
  ! call fg_mat_store(m, 起點, 步距)。第 r 列第 c 行 = 起點[r*步距 + c]
  subroutine mat_call(fname, lhs, vals, ind)
    character(*), intent(in) :: fname, lhs, ind
    type(strlist), intent(in) :: vals
    character(:), allocatable :: fn, c, as, s64, sv, mv, pp, st
    any_conv = .true.
    select case (fname)
    case ('fg_mat_zero')
       call add(out, ind // lhs // 'bitcast ' // MATTY // ' zeroinitializer to ' // MATTY)
    case ('fg_mat_mma')
       if (vals%n /= 3) call fail('fg_mat_mma 要三個參數')
       fn = use_air_c('air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32', MATTY, &
            MATTY // ', ' // MATTY // ', ' // MATTY)
       call add(out, ind // lhs // 'call ' // MATTY // ' ' // fn // '(' // MATTY // ' ' // vals%a(1)%v // ', ' // &
            MATTY // ' ' // vals%a(2)%v // ', ' // MATTY // ' ' // vals%a(3)%v // ')')
    case ('fg_mat_load', 'fg_mat_load_t', 'fg_mat_store')
       if (fname == 'fg_mat_store') then
          if (vals%n /= 3) call fail('fg_mat_store 要三個參數')
          mv = vals%a(1)%v; pp = vals%a(2)%v; st = vals%a(3)%v
       else
          if (vals%n /= 2) call fail(fname // ' 要兩個參數')
          pp = vals%a(1)%v; st = vals%a(2)%v
       end if
       c = cast_to(pp, 'float', ind); as = last_as
       s64 = tmp(); sv = tmp()
       call add(out, ind // s64 // ' = sext i32 ' // st // ' to i64')
       if (fname == 'fg_mat_load_t') then
          call add(out, ind // sv // ' = insertelement <2 x i64> <i64 0, i64 1>, i64 ' // s64 // ', i32 0')
       else
          call add(out, ind // sv // ' = insertelement <2 x i64> <i64 1, i64 0>, i64 ' // s64 // ', i32 1')
       end if
       if (fname == 'fg_mat_store') then
          fn = use_air_c('air.simdgroup_matrix_8x8_store.v64f32.p' // as // 'f32', 'void', &
               MATTY // ', float addrspace(' // as // ')*, <2 x i64>, <2 x i64>, <2 x i64>')
          call add(out, ind // 'call void ' // fn // '(' // MATTY // ' ' // mv // ', float addrspace(' // as // ')* ' // c // &
               ', <2 x i64> <i64 8, i64 8>, <2 x i64> ' // sv // ', <2 x i64> zeroinitializer)')
       else
          fn = use_air_c('air.simdgroup_matrix_8x8_load.v64f32.p' // as // 'f32', MATTY, &
               'float addrspace(' // as // ')*, <2 x i64>, <2 x i64>, <2 x i64>')
          call add(out, ind // lhs // 'call ' // MATTY // ' ' // fn // '(float addrspace(' // as // ')* ' // c // &
               ', <2 x i64> <i64 8, i64 8>, <2 x i64> ' // sv // ', <2 x i64> zeroinitializer)')
       end if
    case default
       call fail('不認得的矩陣函式：' // fname)
    end select
  end subroutine

  ! "ptr getelementptr inbounds nuw (i8, ptr @tg_…, i64 128)" → 展開成指令，回傳新的 SSA 名字（記進 tgset）
  function const_gep(arg, ind) result(r)
    character(*), intent(in) :: arg, ind
    character(:), allocatable :: r, inner, ety, gname, c, t
    type(strlist) :: pp
    integer :: ob, cb
    ob = index(arg, '('); cb = index(arg, ')', back=.true.)
    if (ob == 0 .or. cb <= ob) call fail('看不懂的常數指標：' // arg)
    inner = arg(ob+1:cb-1)
    call split_top(inner, pp)
    if (pp%n /= 3) call fail('看不懂的常數指標：' // arg)
    ety = pp%a(1)%v; gname = last_tok(pp%a(2)%v)
    if (find(tg_name, gname) == 0) call fail('常數指標只支援共享記憶體陣列：' // arg)
    c = cast_to(gname, ety, ind)
    t = tmp(); r = tmp()
    call add(out, ind // t // ' = getelementptr ' // ety // ', ' // ety // ' addrspace(3)* ' // c // ', ' // pp%a(3)%v)
    call add(out, ind // r // ' = bitcast ' // ety // ' addrspace(3)* ' // t // ' to ' // TGPTR)
    call add(tgset, r)
  end function

  ! 編號函式 → 參數種類代碼（空白 = 不是編號函式），comp = 第幾個分量
  !   G 執行緒在整個網格的位置  L 在群組內的位置  T 群組在網格的位置
  !   S 每個群組的執行緒數      N 網格裡的群組數  l SIMD 內的編號  s 群組內第幾個 SIMD
  character(1) function id_code(fname, comp)
    character(*), intent(in) :: fname
    integer, intent(out) :: comp
    character(:), allocatable :: stem
    character(1) :: last
    id_code = ' '; comp = 0
    if (fname == 'fg_lane') then
       id_code = 'l'; return
    end if
    if (fname == 'fg_sgid') then
       id_code = 's'; return
    end if
    if (len(fname) < 6) return
    last = fname(len(fname):len(fname))
    if (fname(len(fname)-1:len(fname)-1) /= '_' .or. index('xyz', last) == 0) return
    comp = index('xyz', last) - 1
    stem = fname(1:len(fname)-2)
    select case (stem)
    case ('fg_gid')
       if (comp == 0) call fail('fg_gid_x 就是核心的第一個參數，直接用它')
       id_code = 'G'
    case ('fg_lid');  id_code = 'L'
    case ('fg_tgid'); id_code = 'T'
    case ('fg_tpg');  id_code = 'S'
    case ('fg_ntg');  id_code = 'N'
    end select
  end function

  function vec_name(code) result(r)          ! 參數種類代碼 → 隱藏參數的名字
    character(1), intent(in) :: code
    character(:), allocatable :: r
    select case (code)
    case ('G'); r = gid_param
    case ('L'); r = '%__lid3'
    case ('T'); r = '%__tgid3'
    case ('S'); r = '%__tpg3'
    case ('N'); r = '%__ntg3'
    case ('l'); r = '%__lane'
    case ('s'); r = '%__sgid'
    case default; r = ''
    end select
  end function

  function use_air_c(name, ret, args) result(fn)   ! 同 use_air，但宣告加上 convergent（SIMD／barrier 不能被搬動）
    character(*), intent(in) :: name, ret, args
    character(:), allocatable :: fn
    integer :: k
    k = find(used_nm, name)
    if (k == 0) then
       call add(used_nm, name); call add(used_dc, 'declare ' // ret // ' @' // name // '(' // args // ') #90')
    end if
    fn = '@' // name
  end function

  function floats(n) result(r)
    integer, intent(in) :: n
    character(:), allocatable :: r
    integer :: k
    r = ''
    do k = 1, n
       if (k > 1) r = r // ', '
       r = r // 'float'
    end do
  end function

  function precise_map(m) result(r)          ! llvm.X.f32 的 X → air 名字（空字串 = 不在表上）
    character(*), intent(in) :: m
    character(:), allocatable :: r
    select case (m)
    case ('exp', 'exp2', 'log', 'log2', 'log10', 'sqrt', 'sin', 'cos', 'tan', 'asin', 'acos', &
          'atan', 'atan2', 'sinh', 'cosh', 'tanh', 'pow', 'fma')
       r = m
    case ('fmuladd'); r = 'fma'
    case ('maxnum');  r = 'fmax'
    case ('minnum');  r = 'fmin'
    case default;     r = ''
    end select
  end function

  logical function has_fast(m)
    character(*), intent(in) :: m
    select case (m)
    case ('exp', 'exp2', 'log', 'log2', 'log10', 'sqrt', 'sin', 'cos', 'tan', 'tanh', 'pow', 'fmax', 'fmin')
       has_fast = .true.
    case default
       has_fast = .false.
    end select
  end function

  logical function is_exact(m)               ! 沒有誤差的函式：AIR 只有 fast_ 名字
    character(*), intent(in) :: m
    select case (m)
    case ('fabs', 'floor', 'ceil', 'trunc', 'rint', 'round')
       is_exact = .true.
    case default
       is_exact = .false.
    end select
  end function

  function use_air(name, ret, args) result(fn)   ! 登記用到的 air.* 函式，回傳 "@名字"
    character(*), intent(in) :: name, ret, args
    character(:), allocatable :: fn
    integer :: k
    k = find(used_nm, name)
    if (k == 0) then
       call add(used_nm, name); call add(used_dc, 'declare ' // ret // ' @' // name // '(' // args // ')')
    else
       used_dc%a(k)%v = 'declare ' // ret // ' @' // name // '(' // args // ')'
    end if
    fn = '@' // name
  end function

  ! ================= 主流程 =================

  subroutine run_f2air(src, dst, fast_mode)
    character(*), intent(in) :: src, dst
    logical, intent(in) :: fast_mode
    character(:), allocatable :: text, line, l, ls, ret, name, params, sig, fty
    type(strlist) :: lines, plist_t, plist_n, parts, md, argmd, krefs
    integer :: u, n, i, a, b, at, sp, e, ob, cp, k, j, nk, mdn, empty, args, ver, lang, sc, np
    integer, allocatable :: order(:)
    character(:), allocatable :: kinds, kinds_extra
    logical :: vec_pos, uses_gvec
    integer :: nbuf

    fast = fast_mode
    open(newunit=u, file=src, access='stream', form='unformatted', status='old', action='read')
    inquire(unit=u, size=n)
    allocate(character(n) :: text)
    read(u) text
    close(u)
    a = 1
    do b = 1, n
       if (text(b:b) == achar(10)) then
          call add(lines, text(a:b-1)); a = b + 1
       end if
    end do
    if (a <= n) call add(lines, text(a:n))

    do k = 1, lines%n                          ! 共享記憶體陣列：名字是 tg_ 開頭的 save 陣列（flang 命名 _QF核心Etg_名字）
       line = lines%a(k)%v
       if (starts(line, '@')) then
          name = first_tok(line)
          if (is_tg_name(name)) then
             at = index(line, ' global ')
             e = index(line, ' zeroinitializer')
             if (at == 0 .or. e <= at) call fail('看不懂的共享記憶體宣告：' // line)
             call add(tg_name, name); call add(tg_type, line(at+8:e-1))
          end if
       end if
    end do

    nk = 0
    i = 1
    do while (i <= lines%n)
       line = lines%a(i)%v
       if (starts(line, 'target datalayout')) then
          call add(out, 'target datalayout = "' // LAYOUT // '"')
       else if (starts(line, 'target triple')) then
          call add(out, 'target triple = "' // TRIPLE // '"')
       else if (starts(line, 'define ')) then
          at = index(line, ' @')
          if (at == 0) call fail('看不懂的函式宣告：' // line)
          sp = index(line(1:at-1), ' ', back=.true.)
          ret = line(sp+1:at-1)
          e = eat_name(line, at + 2, '')
          if (e == at + 2) call fail('看不懂的函式宣告：' // line)
          if (.not. starts(line(e:), '(')) call fail('看不懂的函式宣告：' // line)
          name = line(at+2:e-1)
          ob = index(line(e:), '{')
          if (ob == 0) call fail('看不懂的函式宣告：' // line)
          ob = ob + e - 1
          cp = index(line(1:ob), ')', back=.true.)
          if (cp <= e) call fail('看不懂的函式宣告：' // line)
          params = line(e+1:cp-1)
          call split_top(params, parts)
          plist_t%n = 0; plist_n%n = 0
          do k = 1, parts%n
             call add(plist_t, first_tok(parts%a(k)%v)); call add(plist_n, last_tok(parts%a(k)%v))
          end do
          call scan_body(lines, i + 1, kinds_extra, uses_gvec)
          if (ret /= 'void' .or. len(ret) /= 4) call fail(name // '：GPU 核心必須是 subroutine')
          if (plist_t%n == 0) call fail(name // '：第一個參數必須是 integer(c_int), value（執行緒編號）')
          if (plist_t%a(1)%v /= 'i32' .or. len(plist_t%a(1)%v) /= 3) &
               call fail(name // '：第一個參數必須是 integer(c_int), value（執行緒編號）')
          do k = 2, plist_t%n
             if (plist_t%a(k)%v /= 'ptr' .or. len(plist_t%a(k)%v) /= 3) &
                  call fail(name // '：除了執行緒編號，其餘參數都要傳參考（不要加 value）')
          end do
          gid_param = plist_n%a(1)%v
          vec_pos = uses_gvec .or. scan(kinds_extra, 'LTSN') > 0   ! 位置類編號要嘛全是純量、要嘛全是三維向量
          kinds = 'g'
          if (vec_pos) kinds = 'G'
          do k = 2, plist_t%n
             kinds = kinds // 'b'
          end do
          kinds = kinds // kinds_extra
          sig = ''
          do k = 1, plist_t%n
             if (k > 1) sig = sig // ', '
             if (k == 1) then
                if (vec_pos) then
                   sig = sig // '<3 x i32> ' // plist_n%a(k)%v
                else
                   sig = sig // 'i32 ' // plist_n%a(k)%v
                end if
             else
                sig = sig // P // ' ' // plist_n%a(k)%v
             end if
          end do
          do k = 1, len(kinds_extra)
             if (kinds_extra(k:k) == 'l' .or. kinds_extra(k:k) == 's') then
                sig = sig // ', i32 ' // vec_name(kinds_extra(k:k))
             else
                sig = sig // ', <3 x i32> ' // vec_name(kinds_extra(k:k))
             end if
          end do
          call add(out, 'define void @' // name // '(' // sig // ') {')
          if (vec_pos) call add(out, '  %__gid = extractelement <3 x i32> ' // gid_param // ', i64 0')
          nk = nk + 1; call add(knames, name); call add(kkind, kinds)
          i = i + 1
          do while (.not. starts(lines%a(i)%v, '}'))
             l = lines%a(i)%v
             ls = strip(l)
             if (starts(ls, '#dbg_') .or. len(ls) == 0) then
                continue
             else if (is_label(l)) then
                sc = index(l, ';')
                if (sc > 0) then
                   call add(out, rstrip(l(1:sc-1)))
                else
                   call add(out, rstrip(l))
                end if
             else
                if (vec_pos) l = replace_word(l, gid_param, '%__gid')
                call body_line(l)
             end if
             i = i + 1
          end do
          call add(out, '}')
       else if (starts(line, 'declare ')) then
          call add(decls, line)
       else if (starts(line, '@')) then
          k = find(tg_name, first_tok(line))
          if (k > 0) then
             e = index(line, ', align')
             if (e > 0) then
                call add(out, tg_name%a(k)%v // ' = internal unnamed_addr addrspace(3) global ' // tg_type%a(k)%v // &
                     ' undef' // line(e:))
             else
                call add(out, tg_name%a(k)%v // ' = internal unnamed_addr addrspace(3) global ' // tg_type%a(k)%v // ' undef')
             end if
          else
             call add(globs, first_tok(line))
          end if
       else if (starts(line, 'attributes') .or. starts(line, '!') .or. starts(line, '; ModuleID') &
                .or. starts(line, 'source_filename') .or. len(strip(line)) == 0) then
          continue
       else
          call add(out, line)
       end if
       i = i + 1
    end do

    ! ---- 函式宣告 ----
    do k = 1, decls%n
       line = decls%a(k)%v
       at = index(line, '@')
       e = eat_name(line, at + 1, '.$')
       if (find(keep, line(at+1:e-1)) > 0) call add(out, drop_hash(replace_word(line, 'ptr', P)))
    end do
    allocate(order(used_nm%n))
    order = [(k, k = 1, used_nm%n)]
    do k = 1, used_nm%n - 1                    ! 依名字排序
       do j = k + 1, used_nm%n
          if (llt(used_nm%a(order(j))%v, used_nm%a(order(k))%v)) then
             np = order(k); order(k) = order(j); order(j) = np
          end if
       end do
    end do
    do k = 1, used_nm%n
       call add(out, used_dc%a(order(k))%v)
    end do
    if (any_conv) call add(out, CONV_ATTR)
    do k = 1, globs%n
       do j = 1, out%n
          if (index(out%a(j)%v, globs%a(k)%v) > 0) call fail('核心用到了全域變數 ' // globs%a(k)%v // '（GPU 版尚未支援）')
       end do
    end do

    ! ---- AIR 後設資料 ----
    mdn = 100
    do k = 1, nk
       argmd%n = 0
       kinds = kkind%a(k)%v
       nbuf = 0
       fty = 'void ('
       do j = 0, len(kinds) - 1
          if (j > 0) fty = fty // ', '
          select case (kinds(j+1:j+1))
          case ('g')
             call add(md, '!' // itoa(mdn) // ' = !{i32 0, !"air.thread_position_in_grid", !"air.arg_type_name", ' // &
                  '!"uint", !"air.arg_name", !"tid"}')
             fty = fty // 'i32'
          case ('b')
             call add(md, '!' // itoa(mdn) // ' = !{i32 ' // itoa(j) // ', !"air.buffer", !"air.location_index", i32 ' // &
                  itoa(nbuf) // ', i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, ' // &
                  '!"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"char", !"air.arg_name", !"arg' // itoa(j) // '"}')
             nbuf = nbuf + 1
             fty = fty // P
          case ('l', 's')
             call add(md, '!' // itoa(mdn) // ' = !{i32 ' // itoa(j) // ', !"' // builtin_attr(kinds(j+1:j+1)) // &
                  '", !"air.arg_type_name", !"uint", !"air.arg_name", !"b' // itoa(j) // '"}')
             fty = fty // 'i32'
          case default
             call add(md, '!' // itoa(mdn) // ' = !{i32 ' // itoa(j) // ', !"' // builtin_attr(kinds(j+1:j+1)) // &
                  '", !"air.arg_type_name", !"uint3", !"air.arg_name", !"b' // itoa(j) // '"}')
             fty = fty // '<3 x i32>'
          end select
          call add(argmd, '!' // itoa(mdn)); mdn = mdn + 1
       end do
       fty = fty // ')*'
       call add(md, '!' // itoa(mdn) // ' = !{}'); empty = mdn; mdn = mdn + 1
       call add(md, '!' // itoa(mdn) // ' = !{' // join(argmd, ', ') // '}'); args = mdn; mdn = mdn + 1
       call add(md, '!' // itoa(mdn) // ' = !{' // fty // ' @' // knames%a(k)%v // ', !' // itoa(empty) // ', !' // itoa(args) // '}')
       call add(krefs, '!' // itoa(mdn)); mdn = mdn + 1
    end do
    call add(md, '!' // itoa(mdn) // ' = !{i32 2, i32 9, i32 0}'); ver = mdn; mdn = mdn + 1
    call add(md, '!' // itoa(mdn) // ' = !{!"Metal", i32 4, i32 1, i32 0}'); lang = mdn; mdn = mdn + 1
    call add(out, '')
    call add(out, '!air.kernel = !{' // join(krefs, ', ') // '}')
    call add(out, '!air.version = !{!' // itoa(ver) // '}')
    call add(out, '!air.language_version = !{!' // itoa(lang) // '}')
    do k = 1, md%n
       call add(out, md%a(k)%v)
    end do

    open(newunit=u, file=dst, status='replace', action='write', form='formatted')
    do k = 1, out%n
       write(u, '(A)') out%a(k)%v
    end do
    close(u)
    write(0, '(A)') 'f2air：轉出 ' // itoa(nk) // ' 個 GPU 核心：' // join(knames, ', ')
  end subroutine

  logical function is_tg_name(nm)            ! @tg_… 或 flang 的 @_QF核心Etg_…
    character(*), intent(in) :: nm
    is_tg_name = starts(nm, '@tg_') .or. index(nm, 'Etg_') > 0
  end function

  function builtin_attr(code) result(r)
    character(1), intent(in) :: code
    character(:), allocatable :: r
    select case (code)
    case ('G'); r = 'air.thread_position_in_grid'
    case ('L'); r = 'air.thread_position_in_threadgroup'
    case ('T'); r = 'air.threadgroup_position_in_grid'
    case ('S'); r = 'air.threads_per_threadgroup'
    case ('N'); r = 'air.threadgroups_per_grid'
    case ('l'); r = 'air.thread_index_in_simdgroup'
    case ('s'); r = 'air.simdgroup_index_in_threadgroup'
    case default; r = ''
    end select
  end function

  ! 掃一個函式的本體（從第 i0 行到 "}"）：
  !   * 用到哪些編號函式 → extra（固定順序 L T S N l s；G 由第一個參數負責，只回報 uses_g）
  !   * 哪些 SSA 指標指向共享記憶體 → tgset（反覆掃到不再增加，處理迴圈裡的 phi）
  subroutine scan_body(lines, i0, extra, uses_g)
    type(strlist), intent(in) :: lines
    integer, intent(in) :: i0
    character(:), allocatable, intent(out) :: extra
    logical, intent(out) :: uses_g
    character(:), allocatable :: s, res, nm, tyj
    character(8) :: seen
    integer :: i, k, at, e, comp, j
    character(1) :: code
    logical :: grew, hit
    character(6), parameter :: ORDERED = 'LTSNls'
    seen = ''; uses_g = .false.
    tgset%n = 0
    i = i0
    do while (.not. starts(lines%a(i)%v, '}'))
       s = lines%a(i)%v
       j = 1
       do
          at = index(s(j:), '@fg_'); if (at == 0) exit
          at = at + j - 1
          e = eat_name(s, at + 1, '')
          nm = s(at+1:e-1)
          code = id_code(nm, comp)
          if (code == 'G') then
             uses_g = .true.
          else if (code /= ' ' .and. index(seen, code) == 0) then
             seen = trim(seen) // code
          end if
          j = e
       end do
       i = i + 1
    end do
    extra = ''
    do k = 1, len(ORDERED)
       if (index(seen, ORDERED(k:k)) > 0) extra = extra // ORDERED(k:k)
    end do
    matset%n = 0; mattyp%n = 0                 ! 矩陣：fg_mat_*／fg_nax_* 的回傳值，以及接著它們的 phi／select
    i = i0
    do while (.not. starts(lines%a(i)%v, '}'))
       s = strip(lines%a(i)%v)
       if (lead_name(s, res, k)) then
          if (index(s, ' call ') > 0) then
             if (index(s, '@fg_mat_') > 0) then
                call add(matset, res); call add(mattyp, MATTY)
             else if (index(s, '@fg_nax_load_a') > 0) then
                call add(matset, res); call add(mattyp, NXA)
             else if (index(s, '@fg_nax_load_b') > 0) then
                call add(matset, res); call add(mattyp, NXB)
             else if (index(s, '@fg_nax_') > 0) then
                call add(matset, res); call add(mattyp, NXC)
             end if
          end if
       end if
       i = i + 1
    end do
    do
       grew = .false.
       i = i0
       do while (.not. starts(lines%a(i)%v, '}'))
          s = strip(lines%a(i)%v)
          if (lead_name(s, res, k)) then
             if (find(matset, res) == 0 .and. (starts(s(k:), ' = phi float ') .or. &
                  (starts(s(k:), ' = select ') .and. index(s, ' float ') > 0))) then
                hit = .false.
                do j = 1, matset%n
                   if (.not. hit .and. has_name(s(k:), matset%a(j)%v)) then
                      hit = .true.
                      tyj = mattyp%a(j)%v           ! 先複製：add 會重新配置 mattyp%a，直接傳元素會指到釋放的記憶體
                      call add(matset, res); call add(mattyp, tyj); grew = .true.
                   end if
                end do
             end if
          end if
          i = i + 1
       end do
       if (.not. grew) exit
    end do
    if (tg_name%n == 0) return
    do
       grew = .false.
       i = i0
       do while (.not. starts(lines%a(i)%v, '}'))
          s = strip(lines%a(i)%v)
          if (lead_name(s, res, k)) then
             if (find(tgset, res) == 0 .and. (starts(s(k:), ' = getelementptr ') .or. starts(s(k:), ' = phi ptr ') &
                  .or. (starts(s(k:), ' = select ') .and. index(s, ' ptr ') > 0))) then
                hit = .false.
                do j = 1, tg_name%n
                   if (has_name(s(k:), tg_name%a(j)%v)) hit = .true.
                end do
                do j = 1, tgset%n
                   if (has_name(s(k:), tgset%a(j)%v)) hit = .true.
                end do
                if (hit) then
                   call add(tgset, res); grew = .true.
                end if
             end if
          end if
          i = i + 1
       end do
       if (.not. grew) exit
    end do
  end subroutine

  logical function has_name(s, nm)          ! s 裡有完整的名字 nm（後面不接 [\w.]）
    character(*), intent(in) :: s, nm
    integer :: j, at, e
    has_name = .false.
    j = 1
    do
       at = index(s(j:), nm); if (at == 0) return
       at = at + j - 1
       e = at + len(nm)
       if (e > len(s)) then
          has_name = .true.; return
       end if
       if (.not. (isw(s(e:e)) .or. s(e:e) == '.')) then
          has_name = .true.; return
       end if
       j = at + 1
    end do
  end function

  logical function is_label(l)               ! ^[\w.]+:
    character(*), intent(in) :: l
    integer :: e
    e = eat_name(l, 1, '.')
    is_label = .false.
    if (e > 1 .and. e <= len(l)) is_label = l(e:e) == ':'
  end function

  function drop_hash(s) result(o)            ! re.sub(r"#\d+", "", s)
    character(*), intent(in) :: s
    character(:), allocatable :: o
    integer :: i, q
    o = ''; i = 1
    do while (i <= len(s))
       if (s(i:i) == '#') then
          q = i + 1
          do while (q <= len(s))
             if (.not. isd(s(q:q))) exit
             q = q + 1
          end do
          if (q > i + 1) then
             i = q; cycle
          end if
       end if
       o = o // s(i:i); i = i + 1
    end do
  end function
end module

program f2air
  use f2air_m
  implicit none
  character(4096) :: a, src, dst
  integer :: k, got
  logical :: fast_mode
  fast_mode = .false.; got = 0
  do k = 1, command_argument_count()
     call get_command_argument(k, a)
     if (trim(a) == '--fast') then
        fast_mode = .true.
     else
        got = got + 1
        if (got == 1) src = a
        if (got == 2) dst = a
     end if
  end do
  if (got /= 2) then
     write(0, '(A)') '用法：f2air [--fast] <輸入.ll> <輸出.air.ll>'
     call exit(2)
  end if
  call run_f2air(trim(src), trim(dst), fast_mode)
end program
