  subroutine worker()
    integer :: first,n,k,i,stat,valid,ans(8)
    integer, allocatable :: ids(:)
    valid=0
    write(*,'(A)') 'READY'; flush(6)
    do
       read(*,*,iostat=stat) first,n,k
       if (stat/=0) exit
       if (first<0 .or. first>valid .or. n<1 .or. n>max_tok-first .or. k< -1 .or. k>8) error stop 'bad request'
       allocate(ids(n)); read(*,*) ids
       valid=first+n
       if (k==-1) then
          call verify(ids,first,ans)
          write(*,*) ans(:n)
       else if (k==0) then
          call prefill(ids,first,ans(1))
          write(*,*) ans(1)
       else
          if (valid+k-1>max_tok .or. n>8) error stop 'draft overflow'
          call verify(ids,first,ans)
          ans(1)=ans(n)
          do i=2,k
             call verify(ans(i-1:i-1),valid,ans(i:i))
             valid=valid+1
          end do
          write(*,*) ans(:k)
       end if
       flush(6)
       deallocate(ids)
    end do
  end subroutine

  ! Token-only prompt lookup. Longest matching suffix, latest tie.
  subroutine lookup()
    integer :: hist(max_tok), guesses(8), pred(8), m,j,r,width,count,steps,total,seed
    if (max_new<1 .or. n_prompt<1) error stop 'empty request'
    hist(:n_prompt)=prompt
    call system_clock(clk0,clk_rate)
    call prefill(prompt,0,seed)
    call system_clock(clk1)
    count=n_prompt+1; hist(count)=seed
    steps=0; total=0
    do while(count<max_tok .and. hist(count)/=151645 .and. hist(count)/=151643)
       width=1; guesses(1)=hist(count)
       search: do m=min(16,count-1),2,-1
          do j=count-1,max(m,count-4096),-1
             if (all(hist(j-m+1:j)==hist(count-m+1:count))) then
                width=min(5,count-j+1,max_tok-count)
                guesses(2:width)=hist(j+1:j+width-1)
                exit search
             end if
          end do
       end do search
       call verify(guesses(:width),count-1,pred)
       steps=steps+1; total=total+width
       do r=1,width
          count=count+1; hist(count)=pred(r)
          if (pred(r)==151645 .or. pred(r)==151643 .or. r==width) exit
          if (pred(r)/=guesses(r+1)) exit
       end do
    end do
    call system_clock(clk2)
    if (allocated(text_prompt)) then
       call print_text(hist(n_prompt+1:count))
       write(0,*) 'tokens/s incl prompt',real(count-n_prompt,8)*clk_rate/(clk2-clk0)
    else
       write(*,'(I0)') hist(n_prompt+1:count)
    end if
    write(0,*) 'steps, rows, tokens, seconds incl prompt, decode seconds', steps,total,count-n_prompt, &
      real(clk2-clk0,8)/clk_rate,real(clk2-clk1,8)/clk_rate
  end subroutine
