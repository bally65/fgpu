  ! The two Metal bands are packed contiguously into b_logits. Core ML
  ! computes IDs 0..8191 and 99000..107191 on the same normalized vector.
  subroutine band(first,n,dest,row)
    integer,intent(in)::first,n,dest,row
    call use_pso(pso_qmv)
    call arg_buf_off(0,g_embed%bpk,first*512_8)
    call arg_buf_off(1,g_embed%bsc,first*32_8)
    call arg_buf_off(2,g_embed%bbi,first*32_8)
    call arg_buf_off(3,b_xn,row*4096_8)
    call arg_buf_off(4,b_logits,(dest+merge(row,0,siblings)*(n_vocab-16384))*4_8)
    call arg_ints(5,[d_model,n]); call run_groups(n/8,64)
  end subroutine

  subroutine branch_scores()
    use ieee_arithmetic, only: ieee_is_finite
    interface
       integer(c_int) function branches_scores(src,scores,rows) bind(c)
         import
         type(c_ptr),value :: src
         real(c_float) :: scores(*)
         integer(c_int),value :: rows
       end function
    end interface
    integer :: i,j,k,other,row,rows,offset
    real(c_float),pointer :: logit(:)
    integer,parameter :: mid=99000-8192
    real(c_float),pointer :: vec(:)
    real(c_float),save :: scores(16384,2)
    real(c_float) :: v
    call send(g_enc,sel('endEncoding')); call send(g_cmd,sel('commit'))
    call send(g_cmd,sel('waitUntilCompleted'))
    if (c_associated(msg(g_cmd,sel('error')))) error stop 'draft trunk failed'
    g_cmd=msg(g_queue,sel('commandBuffer')); g_enc=msg(g_cmd,sel('computeCommandEncoder'))
    rows=merge(2,1,siblings)
    do row=0,rows-1
       offset=lanes-rows+row
       call band(8192,mid,0,offset)
       call band(107192,n_vocab-107192,mid,offset)
       call use_pso(pso_argmax)
       call arg_buf_off(0,b_logits,4_8*row*(n_vocab-16384)); call arg_buf(1,b_toks)
       call arg_ints(2,[n_vocab-16384,row]); call run_groups(1,1024)
    end do
    call send(g_enc,sel('endEncoding')); call send(g_cmd,sel('commit'))
    call c_f_pointer(msg(b_xn,sel('contents')),vec,[1024*lanes])
    if (branches_scores(c_loc(vec(1+1024*(lanes-rows))),scores,rows)/=0) error stop 'ANE projection failed'
    call send(g_cmd,sel('waitUntilCompleted'))
    if (c_associated(msg(g_cmd,sel('error')))) error stop 'draft suffix failed'
    call c_f_pointer(msg(b_logits,sel('contents')),logit,[rows*(n_vocab-16384)])
    do row=rows,1,-1
       i=maxloc(scores(:,row),1); v=scores(i,row); scores(i,row)=-huge(v); j=maxloc(scores(:,row),1)
       top=[i-1,j-1]
       where(top>=8192) top=top+mid
       k=p_toks(row)
       if (k<0.or.k>=n_vocab-16384) error stop 'bad index'
       other=k+merge(8192,16384,k<mid)
       k=k+(row-1)*(n_vocab-16384)
       if (.not.ieee_is_finite(logit(k+1))) error stop 'nonfinite score'
       ane_mask=3
       if (logit(k+1)>v) then
          top=[other,top(1)]; margin=logit(k+1)-v; ane_mask=2
       else if (logit(k+1)>scores(j,row)) then
          top(2)=other; margin=v-logit(k+1); ane_mask=1
       else
          margin=v-scores(j,row)
       end if
       if(row==2) second_child=top(1)
    end do
  end subroutine

  subroutine grow()
    interface
      integer(c_int) function branches_open(path) bind(c)
        import
        character(c_char) :: path(*)
      end function
    end interface
    character(2048)::path
    integer :: pos,n,kind,rc,valid,rootpos,a,b,aa,bb,mask,mode
    integer :: ids(8),unused(8)
    real :: gap
    if(.not.tied_head.or.d_model/=1024.or.n_vocab/=151936.or.unfused) error stop 'expected Qwen3 0.6B'
    call get_environment_variable('BRANCHES',path)
    if(branches_open(trim(path)//c_null_char)/=0) error stop 'cannot initialize branch head'
    branching=.true.; valid=0
    write(*,'(A)') 'READY'; flush(6)
    do
       read(*,*,iostat=rc) pos,n,kind
       if(rc/=0) exit
       if(pos<0.or.pos>valid.or.n<1.or.n>max_tok-pos.or.kind<0.or.kind>8) error stop 'bad request'
       if(kind==0) then
          block
            integer,allocatable :: prompt(:)
            allocate(prompt(n)); read(*,*) prompt
            call prefill(prompt,pos,a)
          end block
          valid=pos+n
          write(*,*) a; flush(6); cycle
       end if
       if(n>8.or.pos+n+2>max_tok) error stop 'draft capacity'
       read(*,*) ids(:n)
       rootpos=pos+n-1
       call verify(ids(:n),pos,unused)
       a=top(1); b=top(2); gap=margin; mask=ane_mask; aa=-1; bb=-1
       mode=kind
       if(kind==4) mode=merge(1,0,gap<1.0)
       if(kind==5) mode=merge(2,0,gap<1.0)
       if(kind>=7) then
          ! Shape 4 is R-A-AA-AAA. Shape 5 is R-A with two children AA, AB.
          ! Keep both ANE origin bits for the second decision in bits 2..3.
          if(kind==8.and.gap<0.8) then
             mode=1
          else
             call verify([a],rootpos+1,unused)
             aa=top(1); mask=mask+4*ane_mask
             valid=rootpos+2
             if(gap<1.35.and.gap<=margin) then
                mode=2
             else if(margin<1.35) then
                mode=5; bb=top(2)
             else if(kind==8.and.margin<2.35) then
                mode=0
             else
                mode=4
                call verify([aa],rootpos+2,unused)
                bb=top(1); valid=rootpos+3
             end if
             write(*,*) mode,a,b,aa,bb,mask,nint(1000*gap)
             flush(6); cycle
          end if
       end if
       ! Both children start at the same KV offset. Visit B first, then
       ! overwrite that slot with A. The draft retains only the A prefix.
       if(mode==6) then
          siblings=.true.
          call verify([a,b],rootpos+1,unused)
          siblings=.false.
          aa=top(1); bb=second_child
          valid=rootpos+2
          write(*,*) 3,a,b,aa,bb,mask,nint(1000*gap)
          flush(6); cycle
       end if
       if(mode==3) then
          call verify([b],rootpos+1,unused); bb=top(1)
       end if
       valid=rootpos+1
       if(mode/=1) then
          call verify([a],rootpos+1,unused); aa=top(1)
          valid=valid+1
       end if
       write(*,*) mode,a,b,aa,bb,mask,nint(1000*gap)
       flush(6)
    end do
  end subroutine
