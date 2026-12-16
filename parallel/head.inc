  ! One active draft token. The 4096-row ANE prefix and the Metal suffix
  ! share a read-only vector. No CPU/GPU writes to the same buffer.
  subroutine split_head()
    interface
       integer(c_int) function head_predict(src,score) bind(c)
         import
         type(c_ptr),value :: src
         real(c_float) :: score
       end function
    end interface
    integer,parameter :: cut=4096
    integer :: winner,other
    real(c_float) :: score
    if (.not.tied_head.or.d_model/=1024.or.n_vocab/=151936.or.async_step) error stop 'expected 0.6B worker'
    call send(g_enc,sel('endEncoding')); call send(g_cmd,sel('commit'))
    call send(g_cmd,sel('waitUntilCompleted'))
    if (c_associated(msg(g_cmd,sel('error')))) error stop 'draft trunk failed'
    g_cmd=msg(g_queue,sel('commandBuffer')); g_enc=msg(g_cmd,sel('computeCommandEncoder'))
    call use_pso(pso_qmv)
    call arg_buf_off(0,g_embed%bpk,cut*512_8)
    call arg_buf_off(1,g_embed%bsc,cut*32_8)
    call arg_buf_off(2,g_embed%bbi,cut*32_8)
    call arg_buf(3,b_xn); call arg_buf(4,b_logits)
    call arg_ints(5,[d_model,n_vocab-cut]); call run_groups((n_vocab-cut)/8,64)
    call use_pso(pso_argmax)
    call arg_buf(0,b_logits); call arg_buf(1,b_toks)
    call arg_ints(2,[n_vocab-cut,0]); call run_groups(1,1024)
    call send(g_enc,sel('endEncoding')); call send(g_cmd,sel('commit'))
    if (serialize_head) call send(g_cmd,sel('waitUntilCompleted'))
    winner=head_predict(msg(b_xn,sel('contents')),score)
    call send(g_cmd,sel('waitUntilCompleted'))
    if (c_associated(msg(g_cmd,sel('error'))).or.winner<0) error stop 'split head failed'
    other=p_toks(1)
    if (other<0.or.other>=n_vocab-cut) error stop 'bad suffix index'
    if (p_logits(other+1)>score) winner=other+cut
    p_toks(1)=winner
  end subroutine
