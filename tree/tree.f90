! Nodes are zero-based. Each mask row exposes exactly its ancestor chain.
module tree_ops
  use iso_c_binding
  implicit none
contains
  integer(c_int) function layout(mode,seed,picks,tokens,parent,depth,mask) bind(c)
    integer(c_int),value::mode,seed
    integer(c_int),intent(in)::picks(4)
    integer(c_int),intent(out)::tokens(0:4),parent(0:4),depth(0:4)
    integer(c_int8_t),intent(out)::mask(0:4,0:4)
    integer :: n,i,j
    tokens=-1; parent=-1; depth=0; mask=0
    tokens(0)=seed; tokens(1)=picks(1); parent(1)=0
    n=2
    if(mode/=1) then
       tokens(n)=picks(3); parent(n)=1; n=n+1
    end if
    if(mode==4.or.mode==5) then
       tokens(n)=picks(4); parent(n)=merge(2,1,mode==4); n=n+1
    else if(mode>0) then
       tokens(n)=picks(2); parent(n)=0; n=n+1
    end if
    if(mode==3) then
       tokens(n)=picks(4); parent(n)=n-1; n=n+1
    end if
    layout=-1
    if(mode<0.or.mode>5.or.any(tokens(:n-1)<0).or.any(tokens(:n-1)>=151936)) return
    if(mode>0.and.mode<4.and.picks(1)==picks(2)) return
    if(mode==5.and.picks(3)==picks(4)) return
    do i=0,n-1
       j=i
       do while (j>=0)
          mask(j,i)=1
          j=parent(j)
          if(j>=0) depth(i)=depth(i)+1
       end do
    end do
    layout=n
  end function

  ! Each consumed node supplies exactly one authoritative next token, even
  ! when neither proposal matches. Never emit an unverified draft token.
  integer(c_int) function follow(n,limit,eos,tokens,parent,actual,path,answer) bind(c)
    integer(c_int),value :: n,limit,eos
    integer(c_int),intent(in)::tokens(0:*),parent(0:*),actual(0:*)
    integer(c_int),intent(out)::path(0:*),answer(0:*)
    integer::node,k,j,next
    follow=-1
    if(n<1.or.n>5.or.limit<1) return
    node=0
    do k=0,min(n,limit)-1
       path(k)=node; answer(k)=actual(node)
       follow=k+1
       if(actual(node)==eos) exit
       next=-1
       do j=node+1,n-1
          if(parent(j)==node.and.tokens(j)==actual(node)) then
             next=j; exit
          end if
       end do
       if(next<0) exit
       node=next
    end do
  end function
end module
