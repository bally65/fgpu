! Standalone greedy speculative decoder. stdin: count, then token ids.
! Both models have separate queues, scratch buffers and KV caches.
program dual
  use tokenizer
  use qwen_gpu
  use draft_gpu, only: offload=>external_ffn,dim_d=>d_model,init_d=>gpu_init,load_d=>load_model,warm_d=>warmup, &
       prefill_d=>prefill,step_d=>forward,tokens_d=>p_toks,in_d=>tok_slot,out_d=>amax_slot, &
       async_d=>async_step,last_d=>g_last,finish_d=>finish_step,vocab_d=>n_vocab
  implicit none
  character(1024) :: exe,main_path,draft_path,buf
  integer :: n,limit,k,width,i,used,dc,pos0,steps,hits,seed,proposed
  integer :: candidates(8),pred(8)
  integer,allocatable :: ids(:),encoded(:)
  character(:),allocatable :: text
  logical :: chat
  integer(8) :: start,ready,finish,rate
  type(c_ptr) :: pending(8)
  chat=command_argument_count()==5
  if (.not.chat.and.command_argument_count()/=4) error stop 'dual TARGET DRAFT LIMIT K [PROMPT]'
  call get_command_argument(0,exe)
  exe=exe(:index(exe,'/',back=.true.))//'qwen_kernels.metallib'
  call get_command_argument(1,main_path)
  call get_command_argument(2,draft_path)
  call get_command_argument(3,buf); read(buf,*) limit
  call get_command_argument(4,buf); read(buf,*) k
  if (chat) then
     call get_command_argument(5,length=n)
     allocate(character(n)::text)
     call get_command_argument(5,text)
     call load_bpe(trim(main_path))
     call encode_chat(text,encoded)
     if (limit==0) then
        write(*,'(I0)') encoded
        stop
     end if
     n=size(encoded)
  else
     read(*,*) n
  end if
  if (n<1 .or. limit<1 .or. k<1 .or. k>7) error stop 'invalid request'
  allocate(ids(n+limit))
  if (chat) then
     ids(:n)=encoded
  else
     read(*,*) ids(:n)
  end if
  call gpu_init(trim(exe))
  if (unfused .or. len_trim(skip_kind)>0) error stop 'unsupported diagnostic mode'
  call load_model(trim(main_path),n+limit+8)
  call warmup()
  call init_d(trim(exe))
  call load_d(trim(draft_path),n+limit+8)
  if (vocab_d/=n_vocab) error stop 'vocabulary size mismatch'
  call warm_d()
  call get_environment_variable('FG_COREML',buf)
  if (len_trim(buf)>0) then
     if (dim_d/=1024.or.n>64) error stop 'Core ML requires 0.6B and at most 64 prompt tokens'
     block
       character(8) :: mode
       call get_environment_variable('FG_CPU_ONLY',mode)
       if (fg_load(trim(buf)//c_null_char,merge(1,0,mode=='1'))/=0) error stop 'cannot load Core ML'
     end block
     offload=.true.
  end if
  call system_clock(start,rate)
  call prefill(ids(:n),0,seed)
  used=n+1; ids(used)=seed; dc=n
  if (limit>1 .and. .not. eos(seed)) call prefill_d(ids(:n),0,seed)
  call system_clock(ready)
  steps=0; hits=0; proposed=0
  do while (used<n+limit .and. .not. eos(ids(used)))
     width=min(k,n+limit-used-1)
     candidates(1)=ids(used)
     if (width>0) then
        ! Cache ends just before the current token, or one earlier on a full hit.
        pos0=used-dc
        if (pos0<1 .or. pos0>2) error stop 'bad draft cursor'
        tokens_d(1:pos0)=ids(dc+1:used)
        async_d=.true.
        do i=1,width+pos0-1
           in_d=i-1; out_d=i
           if (i<pos0) out_d=-1
           call step_d(0,dc+i-1,i>=pos0,verify_scratch)
           pending(i)=last_d
        end do
        do i=1,width+pos0-1
           call finish_d(pending(i))
        end do
        async_d=.false.; in_d=-1; out_d=-1
        candidates(2:width+1)=tokens_d(pos0+1:pos0+width)
        dc=used+width-1
     end if
     call verify(candidates(:width+1),used-1,pred)
     steps=steps+1; proposed=proposed+width
     do i=1,width+1
        used=used+1; ids(used)=pred(i)
        if (eos(pred(i)) .or. i>width) exit
        if (pred(i)/=candidates(i+1)) exit
        hits=hits+1
     end do
     dc=min(dc,used-1)
  end do
  call system_clock(finish)
  if (chat) then
     call print_text(ids(n+1:used))
     write(0,*) 'tokens/s incl prompt',real(used-n,8)*rate/(finish-start)
  else
     write(*,'(I0)') ids(n+1:used)
  end if
  write(0,*) 'dual steps hits proposed',steps,hits,proposed
  write(0,*) 'elapsed',real(finish-start,8)/rate,'decode',real(finish-ready,8)/rate
contains
  logical function eos(t)
    integer,intent(in)::t
    eos=t==151645 .or. t==151643
  end function
end program
