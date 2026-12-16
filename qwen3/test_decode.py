"""CPU control-flow tests. No model weights required."""
import unittest
from hybrid import decode


class Mock:
    eos={999}

    def __init__(self,mode,stop=1000):
        self.mode=mode
        self.stop=stop

    def start(self,ids):
        self.cache=ids[:]
        return self.next()

    def next(self):
        return 999 if len(self.cache)>=self.stop else len(self.cache)

    def ingest(self,pos,ids):
        assert pos<=len(self.cache)
        self.cache=self.cache[:pos]
        for token in ids:
            assert token==self.next()
            self.cache.append(token)

    def draft(self,pos,ids,k):
        self.ingest(pos,ids)
        out=[]
        for i in range(k):
            if i:
                self.cache.append(out[-1])
            out.append(-1 if self.mode==i else self.next())
        return out

    def verify(self,pos,ids):
        assert pos<=len(self.cache)
        self.cache=self.cache[:pos]
        ans=[]
        for token in ids:
            self.cache.append(token)
            ans.append(self.next())
        return ans


class Test(unittest.TestCase):
    def test_rollback(self):
        for width in range(1,8):
            for miss in range(-1,width):
                for n in [1,2,3,9,20,64]:
                    for stop in [3,4,8,30,100]:
                        with self.subTest(width=width,miss=miss,n=n,stop=stop):
                            got,_=decode(Mock(-1,stop),Mock(miss,stop),[0,1,2],n,width)
                            self.assertEqual(got,(list(range(3,stop))+[999])[:n])


if __name__=='__main__':
    unittest.main()
