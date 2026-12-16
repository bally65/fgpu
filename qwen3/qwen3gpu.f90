! qwen3gpu.f90 — Qwen3 推論，運算全部在 Apple GPU 上跑
! 主程式是 FORTRAN（經 objc_msgSend 直接指揮 Metal），GPU 核心也是 FORTRAN（qwen_kernels.f90，由 fgpu 編譯）。
! 權重維持 4-bit，放在 GPU 記憶體（Apple 晶片 CPU、GPU 共用記憶體，讀檔直接寫進 GPU 緩衝區）。
! 每生成一個字：把所有層的工作排進同一張工作單，一次交給 GPU，中途 CPU 不插手。
!
! 用法：qwen3gpu <模型資料夾> <最多生成幾個 token> [logits 輸出檔]；標準輸入第一行是 token 數，第二行是 token 編號（chat.py 會處理）
! 編譯：見 build.sh（gfortran -O2 ../compiler/objc_rt.f90 qwen3gpu.f90 -framework Metal -framework Foundation -o qwen3gpu
! 執行檔旁邊要有 qwen_kernels.metallib（../compiler/fgpu qwen_kernels.f90 產生）

module st_gpu                                    ! safetensors 讀檔：直接寫進 GPU 緩衝區
  use objc_rt
  implicit none
  integer, private :: st_unit
  integer(8), private :: hdr_len
  character(:), allocatable, private :: hdr
  type(c_ptr) :: g_dev

  type gq4                                       ! GPU 上的 4-bit 線性層
     type(c_ptr) :: bpk = c_null_ptr, bsc = c_null_ptr, bbi = c_null_ptr
     integer :: n_in = 0, n_out = 0
  end type
contains
  function new_buf(nbytes) result(buf)
    integer(8), intent(in) :: nbytes
    type(c_ptr) :: buf
    buf = msg_ll(g_dev, sel('newBufferWithLength:options:'), int(max(nbytes, 16_8), c_long), 0_c_long)
    if (.not. c_associated(buf)) error stop 'GPU 記憶體配置失敗'
  end function

  subroutine st_open(path)
    character(*), intent(in) :: path
    open(newunit=st_unit, file=path, access='stream', form='unformatted', status='old', action='read')
    read(st_unit) hdr_len
    allocate(character(hdr_len) :: hdr)
    read(st_unit) hdr
  end subroutine

  logical function st_has(tname)
    character(*), intent(in) :: tname
    st_has = index(hdr, '"' // tname // '"') > 0
  end function

  subroutine st_find(tname, fpos, nbytes)
    character(*), intent(in) :: tname
    integer(8), intent(out) :: fpos, nbytes
    integer :: ip, iq, ir
    integer(8) :: off_a, off_b
    ip = index(hdr, '"' // tname // '"')
    if (ip == 0) error stop 'safetensors 裡找不到張量'
    iq = index(hdr(ip:), '"data_offsets"') + ip - 1
    iq = index(hdr(iq:), '[') + iq
    ir = index(hdr(iq:), ']') + iq - 2
    read(hdr(iq:ir), *) off_a, off_b
    fpos = 8 + hdr_len + off_a + 1
    nbytes = off_b - off_a
  end subroutine

  function load_bf16(tname, nval) result(buf)    ! bf16 → float32，放進新的 GPU 緩衝區
    character(*), intent(in) :: tname
    integer, intent(in) :: nval
    type(c_ptr) :: buf
    real(c_float), pointer :: vals(:)
    integer(2), allocatable :: raw(:)
    integer(8) :: fpos, nbytes
    integer :: iv
    call st_find(tname, fpos, nbytes)
    if (nbytes /= 2_8*nval) error stop 'bf16 張量大小不符'
    allocate(raw(nval))
    read(st_unit, pos=fpos) raw
    buf = new_buf(4_8*nval)
    call c_f_pointer(msg(buf, sel('contents')), vals, [nval])
    do iv = 1, nval
       vals(iv) = transfer(shiftl(iand(int(raw(iv), 4), 65535), 16), 1.0_c_float)
    end do
  end function

  ! bf16 張量 (ngrp, n_out) 讀進來轉置成 (n_out, ngrp)，維持 16 位元放進 GPU（核心裡才還原成 float）
  ! bf16 張量 (ngrp, n_out) 原樣讀進 GPU，維持 16 位元（核心裡才還原成 float）
  function load_bf16_raw(tname, ngrp, n_out) result(buf)
    character(*), intent(in) :: tname
    integer, intent(in) :: ngrp, n_out
    type(c_ptr) :: buf
    integer(2), pointer, contiguous :: g16(:)
    integer(2), allocatable :: raw(:)
    integer(8) :: fpos, nbytes
    call st_find(tname, fpos, nbytes)
    if (nbytes /= 2_8*ngrp*n_out) error stop 'bf16 張量大小不符'
    buf = new_buf(2_8*ngrp*n_out)
    call c_f_pointer(msg(buf, sel('contents')), g16, [int(ngrp, 8)*n_out])
    allocate(raw(int(ngrp, 8)*n_out))           ! 先讀進一般陣列再複製：直接讀進 GPU 緩衝區很慢
    read(st_unit, pos=fpos) raw
    g16 = raw
  end function

  ! 4-bit 權重原樣讀進 GPU（檔案排法 (n_in/8, n_out)，和 MLX 相同）
  subroutine load_gq4(tname, n_in, n_out, gm)
    character(*), intent(in) :: tname
    integer, intent(in) :: n_in, n_out
    type(gq4), intent(out) :: gm
    integer(c_int), pointer, contiguous :: pk_gpu(:)
    integer(c_int), allocatable :: pk(:)
    integer(8) :: fpos, nbytes, nword
    gm%n_in = n_in; gm%n_out = n_out
    if (mod(n_in, 512) /= 0 .or. mod(n_out, 8) /= 0) error stop '矩陣大小要是 n_in%512==0、n_out%8==0'
    nword = int(n_in/8, 8) * n_out
    call st_find(tname // '.weight', fpos, nbytes)
    if (nbytes /= 4_8*nword) error stop '4-bit 權重大小不符'
    gm%bpk = new_buf(4_8*nword)
    call c_f_pointer(msg(gm%bpk, sel('contents')), pk_gpu, [nword])
    allocate(pk(nword))
    read(st_unit, pos=fpos) pk
    pk_gpu = pk
    gm%bsc = load_bf16_raw(tname // '.scales', n_in/64, n_out)
    gm%bbi = load_bf16_raw(tname // '.biases', n_in/64, n_out)
  end subroutine
end module

module qwen_gpu
  use st_gpu
  use core_adapter
  implicit none
  interface
     function objc_autoreleasePoolPush() bind(C, name='objc_autoreleasePoolPush')
       import; type(c_ptr) :: objc_autoreleasePoolPush
     end function
     subroutine objc_autoreleasePoolPop(pool) bind(C, name='objc_autoreleasePoolPop')
       import; type(c_ptr), value :: pool
     end subroutine
  end interface

  abstract interface
     function f_dbl(self, op) bind(C)               ! double f(id, SEL)
       import; type(c_ptr), value :: self, op; real(c_double) :: f_dbl
     end function
  end interface
  procedure(f_dbl), pointer :: msg_dbl => null()
  real(8) :: prof_gpu = 0, prof_wall = 0, prof_enc = 0, prof_batch = 0
  integer :: prof_n = 0
  logical :: prof_on = .false.
  ! QG_KPROF=1：整批讀 prompt 時逐核心計時（每次派工單獨送出、等完成，量 GPU 時間；會比平常慢）
  integer, parameter :: KP_MAX = 64
  logical :: kprof_on = .false., kprof_active = .false.
  type(c_ptr) :: kp_pso(KP_MAX)
  character(24) :: kp_name(KP_MAX)
  real(8) :: kp_time(KP_MAX) = 0
  integer :: kp_cnt(KP_MAX) = 0, kp_n = 0, kp_cur = 0
  character(32) :: skip_kind = ''

  integer :: d_model, n_layer, n_head, n_kv, head_dim, d_ff, n_vocab, max_tok, nq, nkvd
  real(8) :: rope_theta
  real(c_float) :: rms_eps
  logical :: tied_head
  type(gq4) :: g_embed, g_lmhead
  type(gq4), allocatable :: g_wq(:), g_wk(:), g_wv(:), g_wo(:), g_wgate(:), g_wup(:), g_wdown(:)
  type(c_ptr), allocatable :: b_lnin(:), b_lnpost(:), b_qnorm(:), b_knorm(:), b_kc(:), b_vc(:)
  type(c_ptr) :: b_lnf, b_x, b_xn, b_tmp, b_q, b_k, b_v, b_att, b_gate, b_up, b_logits, b_scratch, b_cos, b_sin, b_qh
  type(c_ptr) :: b_xnh, b_atth, b_gateh        ! 整批讀 prompt 的 half 版矩陣乘輸入
  real(c_float), pointer :: p_logits(:), p_cos(:), p_sin(:)
  real(c_float), allocatable :: verify_scratch(:)
  logical :: external_ffn=.false.
  integer :: lanes = 1
  type(c_ptr) :: pso_verify, shared(3:5)
  integer :: rope_pos = 0                ! 目前這段／這個字的起始位置（RoPE 表的列）
  ! 逐字生成管線化（預設；QG_NOPIPE=1 關掉）：下一個字由 GPU 的 k_argmax 寫進 b_toks，下一步的 k_embed 直接從那裡讀，
  ! CPU 不必等這一步做完、把 logits 拿回來挑字，就能先把下一步排好送出 → GPU 不會在兩步之間閒著
  type(c_ptr) :: b_toks, g_last = c_null_ptr
  integer(c_int), pointer :: p_toks(:)
  integer :: tok_slot = -1, amax_slot = -1  ! forward：≥0 時 embed 從 b_toks 第 tok_slot 格讀字／最後把 argmax 寫進第 amax_slot 格
  logical :: async_step = .false.          ! forward：送出後不等，工作單留在 g_last（之後用 finish_step 等）
  logical :: nopipe = .false.
  integer(8) :: t_last = 0
  integer :: n_enc = 0                     ! 量測：「CPU 排工作」的樣本數（和 prof_n 分開算）
  real(8) :: gend_last = 0                 ! 量測：上一張工作單的 GPUEndTime（兩張同時在飛時，下一張的起點不早於它）

  type(c_ptr) :: g_queue, g_lib, g_cmd, g_enc
  type(c_ptr) :: pso_qmv, pso_embed, pso_sqsum, pso_rmsapply, pso_rope, pso_kvstore, pso_add, pso_silu
  type(c_ptr) :: pso_scores, pso_softmax, pso_attnout, b_part
  type(c_ptr) :: pso_rmsnorm1, pso_addnorm, pso_qkprep, pso_attn1, pso_qmm, pso_qmm2, pso_attnf, pso_qmm3, pso_attnn
  type(c_ptr) :: pso_qmm3h, pso_attnnh, pso_rmsnorm1h, pso_addnormh, pso_siluh, pso_qkpreph, pso_attn1h, pso_glu, pso_qk4, pso_attnqh, pso_argmax
  logical :: nowarm = .false.           ! QG_NOWARM：載入後不暖機
  logical :: noprune = .false.          ! QG_NOPRUNE：不剪最後一層（每段都整層算完）
  logical :: noglu = .false.            ! QG_NOGLU：gate／up／SiLU 不融合（舊的三次派工）
  logical :: xh = .true.               ! 整批時矩陣乘的輸入用 half，K、V 快取也存 half（預設）；QG_F32=1、QG_UNFUSED=1 或改用舊核心時用 float
  logical :: attnflash = .false.       ! QG_ATTNF=1：整批注意力用 k_attn_flash（8×8 矩陣指令）對照
  logical :: attn1 = .false.           ! QG_ATTN1=1：整批時用舊的逐字注意力對照
  logical :: oldqk = .false.           ! QG_OLDQK=1：QK 前處理用舊的 k_qk_preph（每頭 128 執行緒＋兩次群組同步、q 存 float）對照
  integer, parameter :: qmm_bn = 64, qmm_bm = 64   ! k_qmm2 一個群組負責幾個輸出 × 幾個字（要和 gen_qmm.py 一致）
  integer, parameter :: qmm3_bn = 64, qmm3_bm = 64  ! k_qmm3（神經加速器）一個群組負責幾個輸出 × 幾個字（要和 gen_qmm3.py 一致）
  integer, parameter :: glu_bn = 32, glu_bm = 128  ! k_qmm_gluh 一個群組負責幾個輸出 × 幾個字（gen_glu.py 產生核心時會同步改寫這一行）
  logical :: qmm2only = .false.        ! QG_QMM2=1：用 k_qmm2（8×8 矩陣指令、float32）對照
  logical :: qmm1 = .false.            ! QG_QMM1=1：用舊的（不用矩陣指令的）qmm 對照
  integer :: chunk = 1024               ! 整批讀 prompt：每段最多幾個字（2026-12-14 量：0.6B／1.7B 比 512 快 2–5%、8B 持平）（要是 128 的倍數：qmm、注意力以 64 字、GLU 以 128 字為一個群組，會讀寫滿整個區塊）；QG_CHUNK 可改
  logical :: nobatch = .false.         ! QG_NOBATCH=1：prompt 改回一個字一個字讀（對照用）
  logical :: unfused = .false.          ! QG_UNFUSED=1：改用舊的（未融合）流程對照
  type(c_ptr) :: sel_setpso, sel_setbuf, sel_setbytes, sel_dispatch, sel_dispatch_tg
contains
  integer function cfg_int(cfg, key)
    character(*), intent(in) :: cfg, key
    integer :: ip, iq, ie
    ip = index(cfg, '"' // key // '"'); if (ip == 0) error stop 'config 缺欄位'
    iq = index(cfg(ip:), ':') + ip
    ie = scan(cfg(iq:), ',}') + iq - 2
    read(cfg(iq:ie), *) cfg_int
  end function
  real(8) function cfg_real(cfg, key)
    character(*), intent(in) :: cfg, key
    integer :: ip, iq, ie
    ip = index(cfg, '"' // key // '"'); if (ip == 0) error stop 'config 缺欄位'
    iq = index(cfg(ip:), ':') + ip
    ie = scan(cfg(iq:), ',}') + iq - 2
    read(cfg(iq:ie), *) cfg_real
  end function

  function make_pso(kname) result(pso)
    character(*), intent(in) :: kname
    type(c_ptr) :: pso, fn
    type(c_ptr), target :: err
    err = c_null_ptr
    fn = msg_p(g_lib, sel('newFunctionWithName:'), nsstring(kname))
    if (.not. c_associated(fn)) then
       print '(2A)', 'metallib 裡沒有核心：', kname; stop 1
    end if
    pso = msg_pp(g_dev, sel('newComputePipelineStateWithFunction:error:'), fn, c_loc(err))
    if (.not. c_associated(pso)) then
       print '(4A)', kname, ' 建立管線失敗：', cstring(msg(err, sel('localizedDescription'))); stop 1
    end if
    if (kp_n < KP_MAX) then                        ! 逐核心計時用：記住管線對應的核心名字
       kp_n = kp_n + 1; kp_pso(kp_n) = pso; kp_name(kp_n) = kname
    end if
  end function

  subroutine gpu_init(lib_path)
    use ieee_exceptions, only: ieee_get_flag, ieee_set_flag, ieee_overflow
    logical :: overflow_at_entry
    character(*), intent(in) :: lib_path
    type(c_ptr) :: url
    type(c_ptr), target :: err
    ! Metal setup raises a host overflow flag before any model data exists.
    ! Preserve the caller's flag, leaving inference diagnostics untouched.
    call ieee_get_flag(ieee_overflow,overflow_at_entry)
    call objc_init()
    block
      interface
         function dlsym2(handle, name) bind(C, name='dlsym')
           import; type(c_ptr), value :: handle; character(kind=c_char) :: name(*); type(c_funptr) :: dlsym2
         end function
      end interface
      type(c_ptr) :: rtld_default
      integer :: envlen
      character(16) :: cbuf
      rtld_default = transfer(-2_c_intptr_t, rtld_default)
      call c_f_procpointer(dlsym2(rtld_default, 'objc_msgSend'//c_null_char), msg_dbl)
      call get_environment_variable('QG_PROFILE', length=envlen); prof_on = envlen > 0
      call get_environment_variable('QG_KPROF', length=envlen); kprof_on = envlen > 0
      call get_environment_variable('QG_SKIP', skip_kind)
      call get_environment_variable('QG_UNFUSED', length=envlen); unfused = envlen > 0
      call get_environment_variable('QG_NOBATCH', length=envlen); nobatch = envlen > 0
      call get_environment_variable('QG_QMM1', length=envlen); qmm1 = envlen > 0
      call get_environment_variable('QG_QMM2', length=envlen); qmm2only = envlen > 0
      call get_environment_variable('QG_ATTNF', length=envlen); attnflash = envlen > 0
      call get_environment_variable('QG_ATTN1', length=envlen); attn1 = envlen > 0
      call get_environment_variable('QG_OLDQK', length=envlen); oldqk = envlen > 0
      call get_environment_variable('QG_NOPIPE', length=envlen); nopipe = envlen > 0
      call get_environment_variable('QG_CHUNK', cbuf, length=envlen)
      if (envlen > 0) then
         read(cbuf, *) chunk
         if (chunk < max(qmm3_bm, glu_bm) .or. mod(chunk, max(qmm3_bm, glu_bm)) /= 0) error stop 'QG_CHUNK 要是 128 的倍數（qmm 與 GLU 的字區塊）'
      end if
      call get_environment_variable('QG_NOGLU', length=envlen); noglu = envlen > 0
      call get_environment_variable('QG_NOPRUNE', length=envlen); noprune = envlen > 0
      call get_environment_variable('QG_NOWARM', length=envlen); nowarm = envlen > 0
      call get_environment_variable('QG_F32', length=envlen)
      xh = envlen == 0 .and. .not. (qmm1 .or. qmm2only .or. attn1 .or. attnflash .or. unfused)   ! 舊核心只吃 float
    end block
    g_dev = MTLCreateSystemDefaultDevice()
    if (.not. c_associated(g_dev)) error stop '沒有 Metal 裝置'
    g_queue = msg(g_dev, sel('newCommandQueue'))
    err = c_null_ptr
    url = msg_p(cls('NSURL'), sel('fileURLWithPath:'), nsstring(lib_path))
    g_lib = msg_pp(g_dev, sel('newLibraryWithURL:error:'), url, c_loc(err))
    if (.not. c_associated(g_lib)) then
       print '(2A)', '載入 GPU 程式庫失敗：', cstring(msg(err, sel('localizedDescription'))); stop 1
    end if
    shared(3)=make_pso('k_shared3'); shared(4)=make_pso('k_shared4'); shared(5)=make_pso('k_shared5')
    pso_verify = make_pso('k_verify'); pso_qmv = make_pso('k_qmv');           pso_embed = make_pso('k_embed')
    pso_sqsum = make_pso('k_sqsum');       pso_rmsapply = make_pso('k_rmsapply'); pso_rope = make_pso('k_rope')
    pso_kvstore = make_pso('k_kvstore');   pso_add = make_pso('k_add');          pso_silu = make_pso('k_silu_mul')
    pso_scores = make_pso('k_scores');     pso_softmax = make_pso('k_softmax');  pso_attnout = make_pso('k_attnout')
    pso_rmsnorm1 = make_pso('k_rmsnorm1'); pso_addnorm = make_pso('k_add_norm')
    pso_qkprep = make_pso('k_qk_prep');    pso_attn1 = make_pso('k_attn1');      pso_qmm = make_pso('k_qmm'); pso_qmm2 = make_pso('k_qmm2'); pso_attnf = make_pso('k_attn_flash'); pso_qmm3 = make_pso('k_qmm3'); pso_attnn = make_pso('k_attn_nax')
    call need_threads(pso_qmm, 'k_qmm', 256); call need_threads(pso_qmm2, 'k_qmm2', 128); call need_threads(pso_attnf, 'k_attn_flash', 128); call need_threads(pso_qmm3, 'k_qmm3', 128); call need_threads(pso_attnn, 'k_attn_nax', 128)
    call need_threads(pso_attn1, 'k_attn1', 1024); call need_threads(pso_rmsnorm1, 'k_rmsnorm1', 1024)
    call need_threads(pso_addnorm, 'k_add_norm', 1024)
    pso_qmm3h = make_pso('k_qmm3h'); pso_attnnh = make_pso('k_attn_naxh'); pso_qk4 = make_pso('k_qk_prep4h'); pso_attnqh = make_pso('k_attn_naxqh'); call need_threads(pso_qk4, 'k_qk_prep4h', 128); call need_threads(pso_attnqh, 'k_attn_naxqh', 128); pso_argmax = make_pso('k_argmax'); call need_threads(pso_argmax, 'k_argmax', 1024); pso_rmsnorm1h = make_pso('k_rmsnorm1h')
    pso_qkpreph = make_pso('k_qk_preph'); pso_attn1h = make_pso('k_attn1h'); call need_threads(pso_attn1h, 'k_attn1h', 1024)
    pso_addnormh = make_pso('k_add_normh'); pso_siluh = make_pso('k_silu_mulh'); pso_glu = make_pso('k_qmm_gluh')
    call need_threads(pso_verify, 'k_verify', 512)
    call need_threads(pso_glu, 'k_qmm_gluh', 128)
    call need_threads(pso_qmm3h, 'k_qmm3h', 128); call need_threads(pso_attnnh, 'k_attn_naxh', 128)
    call need_threads(pso_rmsnorm1h, 'k_rmsnorm1h', 1024); call need_threads(pso_addnormh, 'k_add_normh', 128)
    sel_setpso = sel('setComputePipelineState:'); sel_setbuf = sel('setBuffer:offset:atIndex:')
    sel_setbytes = sel('setBytes:length:atIndex:'); sel_dispatch = sel('dispatchThreads:threadsPerThreadgroup:')
    sel_dispatch_tg = sel('dispatchThreadgroups:threadsPerThreadgroup:')
    call ieee_set_flag(ieee_overflow,overflow_at_entry)
  end subroutine

  ! ---- 排工作的小工具 ----
  subroutine use_pso(pso)
    type(c_ptr), intent(in) :: pso
    integer :: k
    call send_pp(g_enc, sel_setpso, pso, c_null_ptr)
    if (kprof_active) then
       kp_cur = 0
       do k = 1, kp_n
          if (c_associated(kp_pso(k), pso)) kp_cur = k
       end do
    end if
  end subroutine

  subroutine kprof_flush()                         ! 逐核心計時：把剛排的這一次派工單獨送出、等完成、記時間，再開新的
    real(8) :: dt
    if (.not. kprof_active) return
    call send(g_enc, sel('endEncoding')); call send(g_cmd, sel('commit')); call send(g_cmd, sel('waitUntilCompleted'))
    dt = msg_dbl(g_cmd, sel('GPUEndTime')) - msg_dbl(g_cmd, sel('GPUStartTime'))
    if (kp_cur > 0) then
       kp_time(kp_cur) = kp_time(kp_cur) + dt; kp_cnt(kp_cur) = kp_cnt(kp_cur) + 1
    end if
    g_cmd = msg(g_queue, sel('commandBuffer')); g_enc = msg(g_cmd, sel('computeCommandEncoder'))
  end subroutine

  subroutine kprof_report()                        ! 逐核心計時結果（依時間排序）
    integer :: k, j, ord(KP_MAX), t
    real(8) :: tot
    tot = sum(kp_time(1:kp_n))
    if (tot <= 0) return
    ord(1:kp_n) = [(k, k = 1, kp_n)]
    do k = 1, kp_n
       do j = k + 1, kp_n
          if (kp_time(ord(j)) > kp_time(ord(k))) then
             t = ord(k); ord(k) = ord(j); ord(j) = t
          end if
       end do
    end do
    write(0, '(A,F9.1,A)') '[逐核心計時：整批讀 prompt 的 GPU 時間合計 ', tot*1d3, ' ms]'
    do k = 1, kp_n
       if (kp_cnt(ord(k)) == 0) cycle
       write(0, '(A,A24,I7,A,F9.1,A,F6.1,A)') '[  ', kp_name(ord(k)), kp_cnt(ord(k)), ' 次', kp_time(ord(k))*1d3, ' ms', &
            100*kp_time(ord(k))/tot, '%]'
    end do
  end subroutine
  subroutine arg_buf(idx, buf)
    integer, intent(in) :: idx
    type(c_ptr), intent(in) :: buf
    call send_pll(g_enc, sel_setbuf, buf, 0_c_long, int(idx, c_long))
  end subroutine
  subroutine arg_int(idx, val)                   ! 小常數用 setBytes 直接帶過去（排工作當下就複製）
    integer, intent(in) :: idx, val
    integer(c_int), target :: tmpv
    tmpv = val
    call send_pll(g_enc, sel_setbytes, c_loc(tmpv), 4_c_long, int(idx, c_long))
  end subroutine
  subroutine arg_ints(idx, vals)
    integer, intent(in) :: idx
    integer(c_int), intent(in), target :: vals(:)
    call send_pll(g_enc, sel_setbytes, c_loc(vals), int(4*size(vals), c_long), int(idx, c_long))
  end subroutine
  subroutine arg_real(idx, val)
    integer, intent(in) :: idx
    real(c_float), intent(in) :: val
    real(c_float), target :: tmpv
    tmpv = val
    call send_pll(g_enc, sel_setbytes, c_loc(tmpv), 4_c_long, int(idx, c_long))
  end subroutine
  subroutine run_grid(nthreads)
    integer, intent(in) :: nthreads
    type(MTLSize), target :: grid, group
    grid = MTLSize(int(nthreads, c_long), 1_c_long, 1_c_long)
    group = MTLSize(int(min(nthreads, 64), c_long), 1_c_long, 1_c_long)
    call send_pp(g_enc, sel_dispatch, c_loc(grid), c_loc(group))
    call kprof_flush()
  end subroutine

  subroutine need_threads(pso, kname, nneed)      ! 這個核心一個群組最多能開幾條執行緒（暫存器用太多會變少）
    type(c_ptr), intent(in) :: pso
    character(*), intent(in) :: kname
    integer, intent(in) :: nneed
    integer(c_intptr_t) :: nmax
    nmax = transfer(msg(pso, sel('maxTotalThreadsPerThreadgroup')), nmax)
    if (nmax < nneed) then
       print '(A,A,I0,A,I0)', kname, ' 一個群組最多只能開 ', nmax, ' 條執行緒，需要 ', nneed
       stop 1
    end if
  end subroutine

  subroutine run_groups2(gx, gy, tsize)           ! 二維群組（x, y），每群組 tsize 條執行緒
    integer, intent(in) :: gx, gy, tsize
    type(MTLSize), target :: grid, group
    grid = MTLSize(int(gx, c_long), int(gy, c_long), 1_c_long)
    group = MTLSize(int(tsize, c_long), 1_c_long, 1_c_long)
    call send_pp(g_enc, sel_dispatch_tg, c_loc(grid), c_loc(group))
    call kprof_flush()
  end subroutine

  ! 暖機：載入後先跑一段 64 字的 prompt 和一個逐字步，讓每個核心、每個緩衝區都在 GPU 上跑過一次。
  ! 第一段 GPU 工作固定多 10–13 ms（推測是 GPU 喚醒／升頻或各管線第一次執行），MLX 的 speed_prefill 也先暖機。
  ! 暖機寫進 KV 快取第 0–63 列的值，結束後清回 0（和沒暖機時新配的緩衝區一樣）：整批注意力的最後一塊會讀到
  ! prompt 之後、被遮罩掉的列，權重是 0；若留下暖機值，萬一是 Inf 會變成 0·Inf = NaN。計時與量測累計都不算這段
  subroutine warmup()
    integer :: nw, tk(64), il
    logical :: p0, k0
    real(c_float), allocatable :: lg(:)
    integer(c_int8_t), pointer :: kvp(:)
    integer(8) :: nb
    if (max_tok < 1) return                       ! 沒有任何字要算（空 prompt 且不生成）：不暖機
    allocate(lg(n_vocab))
    p0 = prof_on; k0 = kprof_on; prof_on = .false.; kprof_on = .false.
    nw = min(64, max_tok); tk = 0
    if (.not. (nobatch .or. unfused)) call forward_batch(tk(1:nw), 0, .true., lg)
    amax_slot = 0                                 ! 順便讓 k_argmax 先跑一次（寫進的第 0 格之後會被覆蓋）
    call forward(0, 0, .true., lg)
    amax_slot = -1
    prof_on = p0; kprof_on = k0
    t_last = 0; n_enc = 0; gend_last = 0
    prof_gpu = 0; prof_wall = 0; prof_enc = 0; prof_batch = 0; prof_n = 0
    nb = merge(2_8, 4_8, xh)*nkvd*nw               ! 清掉暖機寫過的第 0..nw-1 列（逐字那一步只寫第 0 列）
    do il = 1, n_layer
       call c_f_pointer(msg(b_kc(il), sel('contents')), kvp, [nb]); kvp = 0
       call c_f_pointer(msg(b_vc(il), sel('contents')), kvp, [nb]); kvp = 0
    end do
  end subroutine

  subroutine bind_rope(ic, is)                    ! 綁 RoPE 角度表，從第 rope_pos 列（目前位置）開始
    integer, intent(in) :: ic, is
    integer(8) :: off
    off = 4_8*(head_dim/2)*rope_pos
    call arg_buf_off(ic, b_cos, off); call arg_buf_off(is, b_sin, off)
  end subroutine

  subroutine arg_buf_off(idx, buf, off_bytes)     ! 緩衝區從第 off_bytes 個位元組開始
    integer, intent(in) :: idx
    type(c_ptr), intent(in) :: buf
    integer(8), intent(in) :: off_bytes
    call send_pll(g_enc, sel_setbuf, buf, int(off_bytes, c_long), int(idx, c_long))
  end subroutine

  subroutine enc_qmm(gm, b_in, b_out, ntk)        ! 4-bit 矩陣乘矩陣：ntk 個字一起算
    type(gq4), intent(in) :: gm
    type(c_ptr), intent(in) :: b_in, b_out
    integer, intent(in) :: ntk
    if (mod(gm%n_out, 64) /= 0) error stop 'k_qmm 需要 n_out 是 64 的倍數'
    if (mod(gm%n_out, qmm_bn) /= 0) error stop 'k_qmm2 需要 n_out 是 qmm_bn 的倍數'
    if (mod(gm%n_out, qmm3_bn) /= 0) error stop 'k_qmm3 需要 n_out 是 qmm3_bn 的倍數'
    if (mod(d_model, 128) /= 0) error stop 'k_add_normh 需要 d_model 是 128 的倍數'
    if (mod(gm%n_in, 64) /= 0) error stop 'k_qmm3 需要 n_in 是 64 的倍數（每 64 個輸入一組係數；x 載入不檢查對齊）'
    if (skip_kind == 'qmm') return
    if (qmm1) then
       call use_pso(pso_qmm)
    else if (qmm2only) then
       call use_pso(pso_qmm2)
    else if (xh) then
       call use_pso(pso_qmm3h)                      ! 輸入 b_in 是 half
    else
       call use_pso(pso_qmm3)
    end if
    call arg_buf(0, gm%bpk); call arg_buf(1, gm%bsc); call arg_buf(2, gm%bbi)
    call arg_buf(3, b_in); call arg_buf(4, b_out)
    call arg_ints(5, [integer(c_int) :: gm%n_in, gm%n_out, ntk])
    if (qmm1) then
       call run_groups2(gm%n_out/64, (ntk + 63)/64, 256)
    else if (qmm2only) then
       call run_groups2(gm%n_out/qmm_bn, (ntk + qmm_bm - 1)/qmm_bm, 128)
    else
       call run_groups2(gm%n_out/qmm3_bn, (ntk + qmm3_bm - 1)/qmm3_bm, 128)
    end if
  end subroutine

  subroutine run_groups(ngroups, tsize)         ! 指定群組數與每群組執行緒數（一維）
    integer, intent(in) :: ngroups, tsize
    type(MTLSize), target :: grid, group
    grid = MTLSize(int(ngroups, c_long), 1_c_long, 1_c_long)
    group = MTLSize(int(tsize, c_long), 1_c_long, 1_c_long)
    call send_pp(g_enc, sel_dispatch_tg, c_loc(grid), c_loc(group))
    call kprof_flush()
  end subroutine

  subroutine enc_matvec(gm, b_in, b_out)          ! 4-bit 矩陣乘向量（MLX 式，一次派工）
    type(gq4), intent(in) :: gm
    type(c_ptr), intent(in) :: b_in, b_out
    if (skip_kind == 'matvec') return
    if (lanes>=3 .and. lanes<=5) then
       call use_pso(shared(lanes))
    else if (lanes > 1) then
       call use_pso(pso_verify)
    else
       call use_pso(pso_qmv)
    end if
    call arg_buf(0, gm%bpk); call arg_buf(1, gm%bsc); call arg_buf(2, gm%bbi)
    call arg_buf(3, b_in); call arg_buf(4, b_out)
    call arg_ints(5, [integer(c_int) :: gm%n_in, gm%n_out])
    if (lanes>=3 .and. lanes<=5) then
       call run_groups(gm%n_out/8,128)
    else
       call run_groups(gm%n_out/8,64*lanes)
    end if
  end subroutine

  subroutine enc_addnorm(b_w, nrow, tohalf)       ! 每一列：b_x += b_tmp；b_xn = RMSNorm(b_x)·b_w（tohalf：改寫 half 的 b_xnh）
    type(c_ptr), intent(in) :: b_w
    integer, intent(in), optional :: nrow
    logical, intent(in), optional :: tohalf
    integer :: nr
    logical :: th
    nr = 1
    if (present(nrow)) nr = nrow
    th = .false.
    if (present(tohalf)) th = tohalf
    if (th) then
       call use_pso(pso_addnormh)                   ! 一個 SIMD 群組一列、一個群組 4 列
       call arg_buf(0, b_x); call arg_buf(1, b_tmp); call arg_buf(2, b_w); call arg_buf(3, b_xnh)
       call arg_ints(4, [integer(c_int) :: d_model, nr]); call arg_real(5, rms_eps)
       call run_groups((nr + 3)/4, 128)
       return
    else
       call use_pso(pso_addnorm)
       call arg_buf(0, b_x); call arg_buf(1, b_tmp); call arg_buf(2, b_w); call arg_buf(3, b_xn)
    end if
    call arg_ints(4, [integer(c_int) :: d_model]); call arg_real(5, rms_eps)
    call run_groups(nr, 1024)
  end subroutine

  ! 整批讀 prompt：toks 這幾個字（位置從 pos0 起）一起算；want_logits 時算最後一個字的 logits
  subroutine forward_batch(toks, pos0, want_logits, logits)
    integer, intent(in) :: toks(:), pos0
    logical, intent(in) :: want_logits
    real(c_float), intent(out) :: logits(:)
    integer :: ntk, il
    logical :: kv_only, qhalf
    type(c_ptr) :: pool, cerr, bxin, bain, bgin   ! 矩陣乘的輸入（xh 時是 half 版）
    ntk = size(toks)
    if (ntk > chunk) error stop 'forward_batch：一次最多 chunk 個字'
    pool = objc_autoreleasePoolPush()
    rope_pos = pos0                               ! RoPE 表載入時已算好，這段從第 pos0 列開始用
    g_cmd = msg(g_queue, sel('commandBuffer'))
    g_enc = msg(g_cmd, sel('computeCommandEncoder'))
    kprof_active = kprof_on
    qhalf = xh .and. .not. oldqk .and. .not. attn1 .and. .not. attnflash .and. skip_kind /= 'attn'

    call use_pso(pso_embed)
    call arg_buf(0, g_embed%bpk); call arg_buf(1, g_embed%bsc); call arg_buf(2, g_embed%bbi)
    call arg_buf(3, b_x); call arg_ints(4, int(toks, c_int)); call arg_ints(5, [integer(c_int) :: d_model, n_vocab])
    call run_grid(ntk*d_model)
    if (xh) then
       bxin = b_xnh; bain = b_atth; bgin = b_gateh
       call use_pso(pso_rmsnorm1h)
    else
       bxin = b_xn; bain = b_att; bgin = b_gate
       call use_pso(pso_rmsnorm1)
    end if
    call arg_buf(0, b_x); call arg_buf(1, b_lnin(1)); call arg_buf(2, bxin)
    call arg_ints(3, [integer(c_int) :: d_model]); call arg_real(4, rms_eps)
    call run_groups(ntk, 1024)
    do il = 1, n_layer
       ! 不是最後一段（不要 logits）時，最後一層的輸出沒人用，只需要把 K/V 寫進快取：
       ! 不算 q 的矩陣乘，qk_prep 之後整層跳過（MLX 的 lazy 計算也會剪掉這些）。QG_NOPRUNE 可關掉
       kv_only = il == n_layer .and. .not. want_logits .and. .not. noprune
       if (.not. kv_only) call enc_qmm(g_wq(il), bxin, b_q, ntk)
       call enc_qmm(g_wk(il), bxin, b_k, ntk)
       call enc_qmm(g_wv(il), bxin, b_v, ntk)
       ! QK 前處理：預設 k_qk_prep4h（一個 SIMD 群組管一頭）；接預設注意力時 q 直接寫成 half 的 b_qh
       if (xh .and. .not. oldqk) then
          call use_pso(pso_qk4)
       else if (xh) then
          call use_pso(pso_qkpreph)
       else
          call use_pso(pso_qkprep)
       end if
       call arg_buf(0, b_q); call arg_buf(1, b_k); call arg_buf(2, b_v)
       call arg_buf(3, b_qnorm(il)); call arg_buf(4, b_knorm(il)); call bind_rope(5, 6)
       call arg_buf(7, b_kc(il)); call arg_buf(8, b_vc(il))
       call arg_ints(9, [integer(c_int) :: head_dim, n_head, n_kv, pos0, merge(1, 0, qhalf)]); call arg_real(10, rms_eps)
       if (xh .and. .not. oldqk) then
          call arg_buf(11, b_qh)
          call run_groups2((n_head + n_kv + 3)/4, ntk, 128)
       else
          call run_groups2(n_head + n_kv, ntk, head_dim)    ! kv_only 時 q 的那幾組讀到的是舊的 b_q，寫回的 b_q 也沒人用
       end if
       if (kv_only) exit
       if (skip_kind /= 'attn' .and. attn1) then
          call use_pso(pso_attn1)
          call arg_buf(0, b_q); call arg_buf(1, b_kc(il)); call arg_buf(2, b_vc(il)); call arg_buf(3, b_att)
          call arg_ints(4, [integer(c_int) :: head_dim, n_head, n_kv, pos0 + 1])
          call run_groups2(n_head, ntk, 1024)
       else if (skip_kind /= 'attn' .and. attnflash) then
          call use_pso(pso_attnf)
          call arg_buf(0, b_q); call arg_buf(1, b_kc(il)); call arg_buf(2, b_vc(il)); call arg_buf(3, b_att)
          call arg_ints(4, [integer(c_int) :: head_dim, n_head, n_kv, pos0, ntk])
          call run_groups2(n_head, (ntk + 31)/32, 128)
       else if (skip_kind /= 'attn') then
          if (qhalf) then
             call use_pso(pso_attnqh)
             call arg_buf(0, b_qh)
          else if (xh) then
             call use_pso(pso_attnnh)
             call arg_buf(0, b_q)
          else
             call use_pso(pso_attnn)
             call arg_buf(0, b_q)
          end if
          call arg_buf(1, b_kc(il)); call arg_buf(2, b_vc(il)); call arg_buf(3, bain)
          call arg_ints(4, [integer(c_int) :: head_dim, n_head, n_kv, pos0, ntk])
          call run_groups2(n_head, (ntk + 63)/64, 128)
       end if
       call enc_qmm(g_wo(il), bain, b_tmp, ntk)
       call enc_addnorm(b_lnpost(il), ntk, xh)
       if (external_ffn .and. il==1 .and. xh .and. ntk<=64) then
          block
            integer(8) :: begin_t,end_t,freq
            integer :: rc
            call send(g_enc,sel('endEncoding')); call send(g_cmd,sel('commit'))
            call send(g_cmd,sel('waitUntilCompleted'))
            if (c_associated(msg(g_cmd,sel('error')))) error stop 'Metal before Core ML failed'
            call system_clock(begin_t,freq)
            rc=fg_predict(msg(bxin,sel('contents')),msg(b_tmp,sel('contents')),ntk)
            if (rc/=0) error stop 'Core ML FFN failed'
            call system_clock(end_t)
            write(0,*) 'draft FFN Core ML positions, ms',ntk,1000d0*(end_t-begin_t)/freq
            g_cmd=msg(g_queue,sel('commandBuffer'))
            g_enc=msg(g_cmd,sel('computeCommandEncoder'))
          end block
          go to 100
       end if
       if (xh .and. .not. noglu .and. skip_kind /= 'qmm') then   ! gate、up、SiLU 一次做完，直接寫 half 的 b_gateh
          if (mod(d_ff, 64) /= 0 .or. mod(d_model, 128) /= 0) error stop 'k_qmm_gluh 需要 d_ff 是 64、d_model 是 128 的倍數（係數兩兩打包，取高／低半只看第幾組的奇偶）'
          call use_pso(pso_glu)
          call arg_buf(0, g_wgate(il)%bpk); call arg_buf(1, g_wgate(il)%bsc); call arg_buf(2, g_wgate(il)%bbi)
          call arg_buf(3, g_wup(il)%bpk); call arg_buf(4, g_wup(il)%bsc); call arg_buf(5, g_wup(il)%bbi)
          call arg_buf(6, bxin); call arg_buf(7, b_gateh)
          call arg_ints(8, [integer(c_int) :: d_model, d_ff, ntk])
          call run_groups2(d_ff/glu_bn, (ntk + glu_bm - 1)/glu_bm, 128)   ! k_qmm_gluh：群組 glu_bm 字 × glu_bn 輸出
          call enc_qmm(g_wdown(il), bgin, b_tmp, ntk)
          go to 100
       end if
       call enc_qmm(g_wgate(il), bxin, b_gate, ntk)
       call enc_qmm(g_wup(il), bxin, b_up, ntk)
       if (xh) then
          call use_pso(pso_siluh); call arg_buf(0, b_gate); call arg_buf(1, b_up); call arg_buf(2, b_gateh)
       else
          call use_pso(pso_silu); call arg_buf(0, b_gate); call arg_buf(1, b_up)
       end if
       call run_grid(ntk*d_ff)
       call enc_qmm(g_wdown(il), bgin, b_tmp, ntk)
100    continue
       if (il < n_layer) then
          call enc_addnorm(b_lnin(il + 1), ntk, xh)
       else if (want_logits) then
          call enc_addnorm(b_lnf, ntk)
       end if
    end do
    if (want_logits) then                         ! 只要最後一個字的 logits：一般的矩陣乘向量，輸入從最後一列開始
       call use_pso(pso_qmv)
       if (tied_head) then
          call arg_buf(0, g_embed%bpk); call arg_buf(1, g_embed%bsc); call arg_buf(2, g_embed%bbi)
       else
          call arg_buf(0, g_lmhead%bpk); call arg_buf(1, g_lmhead%bsc); call arg_buf(2, g_lmhead%bbi)
       end if
       call arg_buf_off(3, b_xn, 4_8*d_model*(ntk - 1)); call arg_buf(4, b_logits)
       call arg_ints(5, [integer(c_int) :: d_model, n_vocab])
       call run_groups(n_vocab/8, 64)
    end if
    kprof_active = .false.
    call send(g_enc, sel('endEncoding'))
    call send(g_cmd, sel('commit'))
    call send(g_cmd, sel('waitUntilCompleted'))
    if (prof_on) prof_batch = prof_batch + (msg_dbl(g_cmd, sel('GPUEndTime')) - msg_dbl(g_cmd, sel('GPUStartTime')))
    cerr = msg(g_cmd, sel('error'))
    if (c_associated(cerr)) then
       print '(2A)', 'GPU 執行失敗：', cstring(msg(cerr, sel('localizedDescription'))); stop 1
    end if
    if (want_logits) logits = p_logits
    call objc_autoreleasePoolPop(pool)
  end subroutine

  subroutine enc_rmsnorm(b_in, b_w, b_out, nrow, dim)
    type(c_ptr), intent(in) :: b_in, b_w, b_out
    integer, intent(in) :: nrow, dim
    if (skip_kind == 'other') return
    call use_pso(pso_sqsum); call arg_buf(0, b_in); call arg_buf(1, b_part); call run_grid(nrow*dim/64)
    call use_pso(pso_rmsapply)
    call arg_buf(0, b_in); call arg_buf(1, b_w); call arg_buf(2, b_part); call arg_buf(3, b_out)
    call arg_int(4, dim); call arg_real(5, rms_eps)
    call run_grid(nrow*dim)
  end subroutine

  subroutine enc_rope(b_vec, nhead_here)
    type(c_ptr), intent(in) :: b_vec
    integer, intent(in) :: nhead_here
    call use_pso(pso_rope)
    call arg_buf(0, b_vec); call bind_rope(1, 2); call arg_int(3, head_dim)
    call run_grid(nhead_here * (head_dim/2))
  end subroutine

  subroutine enc_add(b_io, b_in, nval)
    type(c_ptr), intent(in) :: b_io, b_in
    integer, intent(in) :: nval
    call use_pso(pso_add); call arg_buf(0, b_io); call arg_buf(1, b_in); call run_grid(nval)
  end subroutine

  subroutine load_model(dir, ntok_max)
    character(*), intent(in) :: dir
    integer, intent(in) :: ntok_max
    character(:), allocatable :: cfg
    character(40) :: prefix
    integer :: cfg_unit, cfg_size, il
    integer(8) :: kvb
    open(newunit=cfg_unit, file=dir // '/config.json', access='stream', form='unformatted', status='old')
    inquire(unit=cfg_unit, size=cfg_size); allocate(character(cfg_size) :: cfg); read(cfg_unit) cfg; close(cfg_unit)
    d_model = cfg_int(cfg, 'hidden_size');          n_layer = cfg_int(cfg, 'num_hidden_layers')
    n_head = cfg_int(cfg, 'num_attention_heads');   n_kv = cfg_int(cfg, 'num_key_value_heads')
    head_dim = cfg_int(cfg, 'head_dim');            d_ff = cfg_int(cfg, 'intermediate_size')
    n_vocab = cfg_int(cfg, 'vocab_size');           rope_theta = cfg_real(cfg, 'rope_theta')
    rms_eps = real(cfg_real(cfg, 'rms_norm_eps'), c_float)
    if (cfg_int(cfg, 'group_size') /= 64 .or. cfg_int(cfg, 'bits') /= 4) error stop '只支援 4-bit、group 64'
    if (cfg_int(cfg, 'head_dim') /= 128) error stop '融合注意力核心只支援 head_dim = 128'
    max_tok = ntok_max; nq = n_head*head_dim; nkvd = n_kv*head_dim
    kvb = merge(2_8, 4_8, xh)

    call st_open(dir // '/model.safetensors')
    call load_gq4('model.embed_tokens', d_model, n_vocab, g_embed)
    tied_head = .not. st_has('lm_head.weight')
    if (.not. tied_head) call load_gq4('lm_head', d_model, n_vocab, g_lmhead)
    allocate(g_wq(n_layer), g_wk(n_layer), g_wv(n_layer), g_wo(n_layer), g_wgate(n_layer), g_wup(n_layer), g_wdown(n_layer))
    allocate(b_lnin(n_layer), b_lnpost(n_layer), b_qnorm(n_layer), b_knorm(n_layer), b_kc(n_layer), b_vc(n_layer))
    do il = 1, n_layer
       write(prefix, '(A,I0,A)') 'model.layers.', il - 1, '.'
       call load_gq4(trim(prefix) // 'self_attn.q_proj', d_model, nq, g_wq(il))
       call load_gq4(trim(prefix) // 'self_attn.k_proj', d_model, nkvd, g_wk(il))
       call load_gq4(trim(prefix) // 'self_attn.v_proj', d_model, nkvd, g_wv(il))
       call load_gq4(trim(prefix) // 'self_attn.o_proj', nq, d_model, g_wo(il))
       call load_gq4(trim(prefix) // 'mlp.gate_proj', d_model, d_ff, g_wgate(il))
       call load_gq4(trim(prefix) // 'mlp.up_proj', d_model, d_ff, g_wup(il))
       call load_gq4(trim(prefix) // 'mlp.down_proj', d_ff, d_model, g_wdown(il))
       b_lnin(il) = load_bf16(trim(prefix) // 'input_layernorm.weight', d_model)
       b_lnpost(il) = load_bf16(trim(prefix) // 'post_attention_layernorm.weight', d_model)
       b_qnorm(il) = load_bf16(trim(prefix) // 'self_attn.q_norm.weight', head_dim)
       b_knorm(il) = load_bf16(trim(prefix) // 'self_attn.k_norm.weight', head_dim)
       b_kc(il) = new_buf(kvb*nkvd*(max_tok + 32))   ! 多 32 列：整批注意力最後一塊會讀過頭；kvb = 每個值幾 byte（half 2、float 4）
       b_vc(il) = new_buf(kvb*nkvd*(max_tok + 32))
    end do
    b_lnf = load_bf16('model.norm.weight', d_model)

    ! 活化值緩衝區：每個字一列，最多 chunk 個字（一次一個字時只用第 0 列）
    b_x = new_buf(4_8*d_model*chunk); b_xn = new_buf(4_8*d_model*chunk); b_tmp = new_buf(4_8*d_model*chunk)
    b_q = new_buf(4_8*nq*chunk); b_qh = new_buf(2_8*nq*chunk); b_k = new_buf(4_8*nkvd*chunk); b_v = new_buf(4_8*nkvd*chunk); b_att = new_buf(4_8*nq*chunk)
    b_gate = new_buf(4_8*d_ff*chunk); b_up = new_buf(4_8*d_ff*chunk)
    b_xnh = new_buf(2_8*d_model*chunk); b_atth = new_buf(2_8*nq*chunk); b_gateh = new_buf(2_8*d_ff*chunk)
    b_part = new_buf(4_8*max(d_model, nq)/64)
    allocate(verify_scratch(n_vocab))
    b_logits = new_buf(4_8*n_vocab*8); b_scratch = new_buf(4_8*n_head*max_tok)
    b_toks = new_buf(4_8*(max_tok + 2))           ! 第 s 格＝生成的第 s+1 個字（管線化時由 GPU 寫）
    call c_f_pointer(msg(b_toks, sel('contents')), p_toks, [max_tok + 2]); p_toks = 0
    b_cos = new_buf(4_8*(head_dim/2)*(max_tok + chunk)); b_sin = new_buf(4_8*(head_dim/2)*(max_tok + chunk))   ! 每個位置一列，載入時一次算好
    call c_f_pointer(msg(b_logits, sel('contents')), p_logits, [n_vocab])
    call c_f_pointer(msg(b_cos, sel('contents')), p_cos, [(head_dim/2)*(max_tok + chunk)])
    call c_f_pointer(msg(b_sin, sel('contents')), p_sin, [(head_dim/2)*(max_tok + chunk)])
    block                                         ! RoPE 角度表：第 tt 列 = 位置 tt；和原本每段現算的公式完全相同（結果逐位元相同）
      integer :: tt, ii, hh
      real(8) :: ang
      hh = head_dim/2
      do tt = 0, max_tok + chunk - 1
         do ii = 1, hh
            ang = tt * rope_theta**(-2d0*(ii-1)/head_dim)
            p_cos(tt*hh + ii) = real(cos(ang), c_float); p_sin(tt*hh + ii) = real(sin(ang), c_float)
         end do
      end do
    end block
  end subroutine

  ! 吃進一個 token（位置 pos，從 0 起）；want_logits 時算出下一個字的 logits
  subroutine forward(tok_id, pos, want_logits, logits)
    integer, intent(in) :: tok_id, pos
    logical, intent(in) :: want_logits
    real(c_float), intent(out) :: logits(:)
    integer :: il, row
    integer(c_int) :: adims(5)
    type(c_ptr) :: pool, cerr

    integer(8) :: tc0, tc1, tc2, trate
    call system_clock(tc0, trate)
    pool = objc_autoreleasePoolPush()
    rope_pos = pos                                ! RoPE 表載入時已算好，用第 pos 列

    g_cmd = msg(g_queue, sel('commandBuffer'))
    g_enc = msg(g_cmd, sel('computeCommandEncoder'))

    call use_pso(pso_embed)
    call arg_buf(0, g_embed%bpk); call arg_buf(1, g_embed%bsc); call arg_buf(2, g_embed%bbi)
    call arg_buf(3, b_x)
    if (tok_slot >= 0) then
       call arg_buf_off(4, b_toks, 4_8*tok_slot)    ! 這個字由上一步的 k_argmax 寫在 GPU 上
    else
       call arg_int(4, tok_id)
    end if
    call arg_ints(5, [integer(c_int) :: d_model, n_vocab])
    call run_grid(lanes*d_model)

    if (unfused) then
    do il = 1, n_layer
       ! ---- 注意力 ----
       call enc_rmsnorm(b_x, b_lnin(il), b_xn, 1, d_model)
       call enc_matvec(g_wq(il), b_xn, b_q)
       call enc_matvec(g_wk(il), b_xn, b_k)
       call enc_matvec(g_wv(il), b_xn, b_v)
       call enc_rmsnorm(b_q, b_qnorm(il), b_q, n_head, head_dim)
       call enc_rmsnorm(b_k, b_knorm(il), b_k, n_kv, head_dim)
       call enc_rope(b_q, n_head)
       call enc_rope(b_k, n_kv)
       call use_pso(pso_kvstore)
       call arg_buf(0, b_k); call arg_buf(1, b_v); call arg_buf(2, b_kc(il)); call arg_buf(3, b_vc(il))
       call arg_int(4, pos); call arg_int(5, nkvd)
       call run_grid(nkvd)
       if (skip_kind /= 'other' .and. skip_kind /= 'attn') then
          adims = [integer(c_int) :: head_dim, n_head, n_kv, pos + 1, max_tok]
          call use_pso(pso_scores)
          call arg_buf(0, b_q); call arg_buf(1, b_kc(il)); call arg_buf(2, b_scratch); call arg_ints(3, adims)
          call run_grid(n_head*(pos + 1))
          call use_pso(pso_softmax); call arg_buf(0, b_scratch); call arg_ints(1, adims); call run_grid(n_head)
          call use_pso(pso_attnout)
          call arg_buf(0, b_vc(il)); call arg_buf(1, b_scratch); call arg_buf(2, b_att); call arg_ints(3, adims)
          call run_grid(nq)
       end if
       call enc_matvec(g_wo(il), b_att, b_tmp)
       call enc_add(b_x, b_tmp, d_model)
       ! ---- SwiGLU 前饋層 ----
       call enc_rmsnorm(b_x, b_lnpost(il), b_xn, 1, d_model)
       call enc_matvec(g_wgate(il), b_xn, b_gate)
       call enc_matvec(g_wup(il), b_xn, b_up)
       call use_pso(pso_silu); call arg_buf(0, b_gate); call arg_buf(1, b_up); call run_grid(lanes*d_ff)
       call enc_matvec(g_wdown(il), b_gate, b_tmp)
       call enc_add(b_x, b_tmp, d_model)
    end do
    if (want_logits) then
       call enc_rmsnorm(b_x, b_lnf, b_xn, 1, d_model)
       if (tied_head) then
          call enc_matvec(g_embed, b_xn, b_logits)
       else
          call enc_matvec(g_lmhead, b_xn, b_logits)
       end if
    end if

    else
       call use_pso(pso_rmsnorm1)
       call arg_buf(0, b_x); call arg_buf(1, b_lnin(1)); call arg_buf(2, b_xn)
       call arg_ints(3, [integer(c_int) :: d_model]); call arg_real(4, rms_eps)
       call run_groups(lanes, 1024)
       do il = 1, n_layer
          ! ---- 注意力 ----
          call enc_matvec(g_wq(il), b_xn, b_q)
          call enc_matvec(g_wk(il), b_xn, b_k)
          call enc_matvec(g_wv(il), b_xn, b_v)
          if (xh .and. .not. oldqk) then
             call use_pso(pso_qk4)
          else if (xh) then
             call use_pso(pso_qkpreph)
          else
             call use_pso(pso_qkprep)
          end if
          call arg_buf(0, b_q); call arg_buf(1, b_k); call arg_buf(2, b_v)
          call arg_buf(3, b_qnorm(il)); call arg_buf(4, b_knorm(il)); call bind_rope(5, 6)
          call arg_buf(7, b_kc(il)); call arg_buf(8, b_vc(il))
          call arg_ints(9, [integer(c_int) :: head_dim, n_head, n_kv, pos, 0]); call arg_real(10, rms_eps)
          if (xh .and. .not. oldqk) then
             call arg_buf(11, b_qh)                         ! 逐字注意力讀 float 的 b_q（qhalf=0），qh 不會被寫
             call run_groups2((n_head + n_kv + 3)/4, lanes, 128)
          else
             call run_groups2(n_head + n_kv, lanes, head_dim)
          end if
          if (xh) then
             call use_pso(pso_attn1h)
          else
             call use_pso(pso_attn1)
          end if
          call arg_buf(0, b_q); call arg_buf(1, b_kc(il)); call arg_buf(2, b_vc(il)); call arg_buf(3, b_att)
          call arg_ints(4, [integer(c_int) :: head_dim, n_head, n_kv, pos + 1])
          call run_groups2(n_head, lanes, 1024)
          call enc_matvec(g_wo(il), b_att, b_tmp)
          call enc_addnorm(b_lnpost(il), lanes)
          ! ---- SwiGLU 前饋層 ----
          call enc_matvec(g_wgate(il), b_xn, b_gate)
          call enc_matvec(g_wup(il), b_xn, b_up)
          call use_pso(pso_silu); call arg_buf(0, b_gate); call arg_buf(1, b_up); call run_grid(lanes*d_ff)
          call enc_matvec(g_wdown(il), b_gate, b_tmp)
          if (il < n_layer) then
             call enc_addnorm(b_lnin(il + 1), lanes)           ! 殘差相加，順便做下一層的輸入正規化
          else if (want_logits) then
             call enc_addnorm(b_lnf, lanes)                    ! 最後一層：順便做最終正規化
          end if
       end do
       if (want_logits) then
          if (tied_head) then
             call enc_matvec(g_embed, b_xn, b_logits)
          else
             call enc_matvec(g_lmhead, b_xn, b_logits)
          end if
       end if
    end if

    if (amax_slot >= 0) then
       if (.not. want_logits) error stop 'forward：要 argmax 就要算 logits'
       do row = 0, lanes - 1
          call use_pso(pso_argmax)
          call arg_buf_off(0, b_logits, 4_8*n_vocab*row)
          call arg_buf(1, b_toks)
          call arg_ints(2, [integer(c_int) :: n_vocab, amax_slot+row])
          call run_groups(1, 1024)
       end do
    end if
    call send(g_enc, sel('endEncoding'))
    call system_clock(tc1)
    call send(g_cmd, sel('commit'))
    if (async_step) then                          ! 管線化：不等；留住工作單（離開自動釋放池後仍有效），finish_step 再等
       call send(g_cmd, sel('retain')); g_last = g_cmd
       if (prof_on) then
          prof_enc = prof_enc + real(tc1 - tc0, 8)/trate; n_enc = n_enc + 1
       end if
       call objc_autoreleasePoolPop(pool)
       return
    end if
    call send(g_cmd, sel('waitUntilCompleted'))
    call system_clock(tc2)
    if (prof_on .and. want_logits) then
       prof_n = prof_n + 1; n_enc = n_enc + 1
       prof_enc = prof_enc + real(tc1 - tc0, 8)/trate
       prof_wall = prof_wall + real(tc2 - tc0, 8)/trate
       prof_gpu = prof_gpu + (msg_dbl(g_cmd, sel('GPUEndTime')) - msg_dbl(g_cmd, sel('GPUStartTime')))
    end if
    cerr = msg(g_cmd, sel('error'))
    if (c_associated(cerr)) then
       print '(2A)', 'GPU 執行失敗：', cstring(msg(cerr, sel('localizedDescription'))); stop 1
    end if
    if (want_logits .and. amax_slot<0) logits = p_logits
    call objc_autoreleasePoolPop(pool)
  end subroutine

  subroutine finish_step(cmd)                     ! 等一張管線化送出的工作單做完、檢查錯誤、記量測、放掉
    type(c_ptr), intent(in) :: cmd
    type(c_ptr) :: cerr
    integer(8) :: tc, trate
    real(8) :: gs, ge
    call send(cmd, sel('waitUntilCompleted'))
    call system_clock(tc, trate)
    if (prof_on) then
       if (t_last > 0) then
          prof_n = prof_n + 1                         ! 管線化時「每個字總共」＝前後兩步完成的間隔
          prof_wall = prof_wall + real(tc - t_last, 8)/trate
          gs = msg_dbl(cmd, sel('GPUStartTime')); ge = msg_dbl(cmd, sel('GPUEndTime'))
          prof_gpu = prof_gpu + (ge - max(gs, gend_last))   ! 若 GPU 先記了起點再等上一張，不把等待算成工作
       end if
       gend_last = msg_dbl(cmd, sel('GPUEndTime'))
       t_last = tc
    end if
    cerr = msg(cmd, sel('error'))
    if (c_associated(cerr)) then
       print '(2A)', 'GPU 執行失敗：', cstring(msg(cerr, sel('localizedDescription'))); stop 1
    end if
    call send(cmd, sel('release'))
  end subroutine
  ! Position is the number of committed KV rows. Rejected suffixes are
  ! overwritten on the next call and never visible to causal attention.
  subroutine prefill(ids, first, tok)
    integer, intent(in) :: ids(:), first
    integer, intent(out) :: tok
    integer :: i, last
    if (any(ids<0) .or. any(ids>=n_vocab)) error stop 'token out of range'
    do i=1,size(ids),chunk
       last=min(size(ids),i+chunk-1)
       call forward_batch(ids(i:last),first+i-1,last==size(ids),verify_scratch)
    end do
    tok=maxloc(verify_scratch,1)-1
  end subroutine

  subroutine verify(ids, first, preds)
    integer, intent(in) :: ids(:), first
    integer, intent(out) :: preds(:)
    lanes=size(ids)
    if (lanes<1 .or. lanes>8 .or. first+lanes>max_tok) error stop 'invalid width'
    if (any(ids<0) .or. any(ids>=n_vocab)) error stop 'bad candidate'
    p_toks(1:lanes)=ids
    tok_slot=0; amax_slot=0
    call forward(0,first,.true.,verify_scratch)
    preds(1:lanes)=p_toks(1:lanes)
    tok_slot=-1; amax_slot=-1; lanes=1
  end subroutine

end module

program qwen3gpu
  use tokenizer
  use qwen_gpu
  implicit none
  character(512) :: model_dir, arg, logit_file, exe_path
  integer :: max_new, n_prompt, igen, n_gen, next_tok, pos, lu, slash, islot
  type(c_ptr) :: cur, nxt
  character(:),allocatable :: text_prompt
  logical :: done
  integer, allocatable :: prompt(:)
  real(c_float), allocatable :: logits(:)
  integer(8) :: clk0, clk1, clk2, clk_rate

  call get_command_argument(0, exe_path)
  slash = index(exe_path, '/', back=.true.)
  call get_command_argument(1, model_dir)
  call get_command_argument(2, arg); read(arg, *) max_new
  logit_file = ''
  if (command_argument_count() >= 3) call get_command_argument(3, logit_file)
  if (logit_file == '--worker' .or. logit_file == '--lookup') then
     call gpu_init(exe_path(1:slash) // 'qwen_kernels.metallib')
     if (unfused .or. len_trim(skip_kind)>0) error stop 'unsupported diagnostic mode'
     if (logit_file == '--worker') then
        call load_model(trim(model_dir), max_new)
        allocate(logits(n_vocab))
        call warmup()
        call worker()
     else
        if (command_argument_count()==4) then
           call get_command_argument(4,length=n_prompt)
           allocate(character(n_prompt)::text_prompt)
           call get_command_argument(4,text_prompt)
           call load_bpe(trim(model_dir))
           call encode_chat(text_prompt,prompt)
           n_prompt=size(prompt)
        else
           read(*,*) n_prompt
           allocate(prompt(n_prompt)); read(*,*) prompt
        end if
        call load_model(trim(model_dir), n_prompt+max_new)
        allocate(logits(n_vocab))
        call warmup()
        call lookup()
     end if
     stop
  end if
  read(*, *) n_prompt
  allocate(prompt(n_prompt)); read(*, *) prompt

  call system_clock(clk0, clk_rate)
  if (slash > 0) then
     call gpu_init(exe_path(1:slash) // 'qwen_kernels.metallib')
  else
     call gpu_init('qwen_kernels.metallib')
  end if
  call load_model(trim(model_dir), n_prompt + max_new)
  allocate(logits(n_vocab))
  if (.not. nowarm) call warmup()
  call system_clock(clk1)
  write(0, '(A,F6.2,A,I0,A,I0,A,I0,3A)') '[載入 ', real(clk1-clk0)/clk_rate, ' 秒] d=', d_model, ' 層=', n_layer, &
       ' 詞彙=', n_vocab, '（4-bit，GPU：', cstring(msg(g_dev, sel('name'))), '）'

  if (nobatch .or. unfused) then
     do pos = 0, n_prompt - 1
        call forward(prompt(pos + 1), pos, pos == n_prompt - 1, logits)
     end do
  else
     do pos = 0, n_prompt - 1, chunk                ! 每 chunk 個字一段，整批算
        call forward_batch(prompt(pos + 1 : min(pos + chunk, n_prompt)), pos, pos + chunk >= n_prompt, logits)
     end do
  end if
  call system_clock(clk2)
  if (prof_on .and. prof_batch > 0) write(0, '(A,F8.1,A)') '[量測：整批讀 prompt 的 GPU 工作 ', prof_batch*1d3, ' ms]'
  if (kprof_on) call kprof_report()
  write(0, '(A,I0,A,F7.1,A)') '[讀 prompt ', n_prompt, ' 個 token：', real(n_prompt)/(real(clk2-clk1)/clk_rate), ' token/秒]'
  clk0=clk1
  if (len_trim(logit_file) > 0) then
     open(newunit=lu, file=trim(logit_file), access='stream', form='unformatted', status='replace')
     write(lu) logits; close(lu)
  end if

  pos = n_prompt; n_gen = 0
  if (nopipe .or. unfused) then
     do igen = 1, max_new
        next_tok = maxloc(logits, 1) - 1
        print '(I0)', next_tok
        flush(6)
        n_gen = n_gen + 1
        if (next_tok == 151645 .or. next_tok == 151643) exit
        if (pos >= max_tok) exit
        call forward(next_tok, pos, .true., logits)
        pos = pos + 1
     end do
  else
     ! 管線化：第 s 步（讀第 s 格的字、算位置 pos、argmax 寫第 s+1 格）先送出，再等上一步、印出第 s 格的字。
     ! 印出的字和上面逐步版完全一樣；遇到結束字時，已經送出的那一步是多算的，等它做完再離開
     p_toks(1) = maxloc(logits, 1) - 1             ! 第 0 格：讀完 prompt 的 logits 由 CPU 挑
     cur = c_null_ptr; islot = 0
     tok_slot = -1; amax_slot = -1
     do igen = 1, max_new
        nxt = c_null_ptr
        if (pos < max_tok .and. igen < max_new) then   ! 最後一個字不必再算下一步
           tok_slot = islot; amax_slot = islot + 1; async_step = .true.
           call forward(0, pos, .true., logits)
           async_step = .false.; tok_slot = -1; amax_slot = -1
           nxt = g_last
        end if
        if (c_associated(cur)) call finish_step(cur)
        next_tok = p_toks(islot + 1)
        print '(I0)', next_tok
        flush(6)
        n_gen = n_gen + 1
        done = next_tok == 151645 .or. next_tok == 151643 .or. .not. c_associated(nxt)
        cur = nxt; islot = islot + 1; pos = pos + 1
        if (done) exit
     end do
     call system_clock(clk1)                       ! 計時到最後一個字印出為止（遇到結束字時多送的那一步不算，MLX 也這樣算）
     if (c_associated(cur)) call finish_step(cur)
  end if
  if (nopipe .or. unfused) call system_clock(clk1)
  write(0,*) 'elapsed',real(clk1-clk0,8)/clk_rate,'decode',real(clk1-clk2,8)/clk_rate
  if (prof_on .and. prof_n > 0) write(0, '(A,F7.2,A,F7.2,A,F7.2,A)') '[量測：每個字 總共 ', prof_wall/prof_n*1d3, &
       ' ms，其中 CPU 排工作 ', prof_enc/max(n_enc, 1)*1d3, ' ms，GPU 實際工作 ', prof_gpu/prof_n*1d3, ' ms]'
  write(0, '(A,I0,A,F7.1,A)') '[生成 ', n_gen, ' 個 token：', real(n_gen)/(real(clk1-clk2)/clk_rate), ' token/秒]'
contains
  include "hybrid.inc"
end program
