"""Greedy matches, first rejection, end-of-sequence in the middle, and bonus."""
import ctypes as ct
from pathlib import Path
import itertools
f=ct.CDLL(str(Path(__file__).resolve().parent/'pipeline.dylib')).commit_count
f.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]
trials=0
for n in range(6):
    for draft in itertools.product(range(3),repeat=n):
        for actual in itertools.product(range(3),repeat=n+1):
            a=(ct.c_int*n)(*draft)
            b=(ct.c_int*(n+1))(*actual)
            expected=next((i+1 for i,(x,y) in enumerate(zip(draft,actual)) if x!=y or y==2),n+1)
            if f(n,a,b,2)!=expected: raise RuntimeError((draft,actual))
            trials+=1
print(trials,'passed')
