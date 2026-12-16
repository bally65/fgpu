"""Specialize qmv for short blocks. Preserve the original accumulation order."""
import re
from pathlib import Path
p=Path(__file__).with_name("qwen_kernels.f90")
src=p.read_text().split('! BEGIN SHARED VERIFY')[0].rstrip()
base=src[src.index('subroutine k_qmv'):src.index('end subroutine')]
head=base[:base.index('  real(c_float) :: x00')]
x=base[base.index('     x00 ='):base.index('     ig =')]
dot=base[base.index('     dot ='):base.index('     sw =')]
sc=base[base.index('     sw ='):base.index('     acc0 = acc0')]
acc=base[base.index('     acc0 = acc0'):base.index('     dot =',base.index('     acc0 = acc0'))]
def row(t,s):
    return re.sub(r'\b(x\d+|xsum|acc\d+)\b',lambda m:m[0]+'t'+str(t),s).replace('xin(xb',f'xin({t}*n_in + xb')
def render(n,r):
    out=[head.replace('k_qmv',f'k_shared{n}'),'  real(c_float) :: dot\n']
    dec=base[base.index('  real(c_float) :: x00'):base.index('  n_in =')].replace(', dot','')
    for t in range(n):
        out.append(row(t,dec))
    out.append(base[base.index('  n_in ='):base.index('  acc0 = 0')].replace('fg_sgid()*4',f'fg_sgid()*{r}'))
    for t in range(n):
        out.append(row(t, '  acc0 = 0; acc1 = 0; acc2 = 0; acc3 = 0\n'))
    out.append('  do kb = 0, n_in - 1, 512\n     xb = kb + lane*16\n     ig = xb / 64\n     wi = xb / 8\n')
    for t in range(n):
        out.append(row(t,x))
    for j in range(r):
        w=next(l for l in base.splitlines() if f'w{j}a = packed' in l)
        out.append(w+'\n'+sc.replace('row0 + 0',f'row0 + {j}'))
        for t in range(n):
            out.append(row(t,dot.replace('w0',f'w{j}')+acc.replace('acc0',f'acc{j}')))
    out.append('  end do\n')
    for t in range(n):
        for j in range(r):
            out.append(row(t,f'  acc{j} = fg_simd_sum(acc{j})\n'))
    out.append('  if (lane == 0) then\n')
    for t in range(n):
        for j in range(r):
            out.append(row(t,f'    yout({t}*dims(1)+row0+{j}) = acc{j}\n'))
    out.append('  end if\n')
    return ''.join(out)+'end subroutine\n'
p.write_text(src+'\n\n! BEGIN SHARED VERIFY\n'+''.join(render(n,2) for n in (3,4,5)))
