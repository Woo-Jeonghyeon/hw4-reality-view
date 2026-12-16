from gpu import *
from functools import lru_cache
import time
@lru_cache(maxsize=1)
def sorter():return Module((here/'radix.cu').read_text(encoding='utf-8-sig'))
class Radix:
    def __init__(self,cap):
        self.capacity=cap
        self.tmp=Buf(cap,'u8')
        self.hist=Buf(((cap+511)//512,256),'i4')
        self.base=Buf(256,'i4')
        self.m=sorter()
    def sort(self,keys,n,offset):
        assert n<=self.capacity
        if not n:offset.zero();return keys
        a,b=keys,self.tmp
        blocks=(n+511)//512
        m=self.m
        for shift in (24,32,40,48,56):
            m.histogram(n,a,n,shift,self.hist,threads=512)
            m.scan_hist(65536,self.hist,blocks,self.base,threads=256)
            m.scan_base(256,self.base,threads=256)
            m.scatter(n,a,b,n,shift,self.hist,self.base,threads=512)
            b,a=a,b
        m.offsets(4161,a,n,offset)
        return a
if __name__=='__main__':
    rng=np.random.default_rng(14)
    s=Radix(2200000)
    for n in (1,511,512,513,12345,1025003,2164883):
        raw=(rng.integers(0,4160,n,dtype='u8')<<51)|(rng.integers(0,1231234,n,dtype='u8')<<24)|np.arange(n,dtype='u8')
        p=Buf(raw);q=Buf(4161,'i4')
        t=time.perf_counter()
        g=s.sort(p,n,q);sync();dt=1000*(time.perf_counter()-t)
        t=time.perf_counter()
        expected=np.sort(raw)
        dt2=1000*(time.perf_counter()-t)
        np.testing.assert_array_equal(g.get(n),expected)
        np.testing.assert_array_equal(q.get(),np.searchsorted(expected,np.arange(4161,dtype='u8')<<51))
        print(n,'GPU %.2f CPU %.2f (ms)'%(dt,dt2))
