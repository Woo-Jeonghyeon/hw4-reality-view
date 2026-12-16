"""Tiny local driver for NVRTC kernels. One CUDA primary device, no global install."""
import ctypes as C, os, numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
binpath=here/'runtime/nvidia/cuda_nvrtc/bin'
dllpath=os.add_dll_directory(str(binpath))
os.environ['PATH']=str(binpath)+os.pathsep+os.environ['PATH']
builtins=C.WinDLL(str(binpath/'nvrtc-builtins64_126.dll'))
drv=C.WinDLL('nvcuda')
rtc=C.WinDLL(str(binpath/'nvrtc64_120_0.dll'))
P=C.c_void_p
sz=C.c_size_t
ref=C.byref
def ok(n):
    if n:
        name=C.c_char_p()
        drv.cuGetErrorName(n,ref(name))
        raise RuntimeError(n,name.value)
context=P()
ok(drv.cuInit(0))
ok(drv.cuCtxCreate_v2(ref(context),0,0))
def sync():ok(drv.cuCtxSynchronize())
def free():
    a,b=sz(),sz()
    ok(drv.cuMemGetInfo_v2(ref(a),ref(b)))
    return tuple(int(v.value/2**20) for v in (a,b))
class Buf:
    def __init__(self,src,dtype='f'):
        self.ptr=P()
        if isinstance(src,np.ndarray):
            self.shape=src.shape;self.dtype=src.dtype
        else:
            self.shape=(int(src),) if np.isscalar(src) else tuple(src)
            self.dtype=np.dtype(dtype)
        self.size=int(np.prod(self.shape))*self.dtype.itemsize
        ok(drv.cuMemAlloc_v2(ref(self.ptr),sz(max(1,self.size))))
        if isinstance(src,np.ndarray):self.put(src)
    def put(self,a,offset=0):
        a=np.ascontiguousarray(a,dtype=self.dtype)
        assert offset+a.nbytes<=self.size
        ok(drv.cuMemcpyHtoD_v2(P(self.ptr.value+offset),P(a.ctypes.data),sz(a.nbytes)))
        return self
    def get(self,n=None,offset=0):
        a=np.empty(self.shape if n is None else n,self.dtype)
        assert offset+a.nbytes<=self.size
        ok(drv.cuMemcpyDtoH_v2(P(a.ctypes.data),P(self.ptr.value+offset),sz(a.nbytes)))
        return a
    def zero(self):
        ok(drv.cuMemsetD8_v2(self.ptr,0,sz(self.size)))
        return self
    def close(self):
        if self.ptr.value:
            ok(drv.cuMemFree_v2(self.ptr))
            self.ptr=P()
    def __del__(self):
        if self.ptr.value:drv.cuMemFree_v2(self.ptr)
class Kernel:
    def __init__(self,mod,name):
        self.mod=mod
        self.f=P();ok(drv.cuModuleGetFunction(ref(self.f),mod.ptr,name.encode()))
    def __call__(self,n,*args,threads=128,blocks=None):
        if not n:return
        params=[v.ptr if isinstance(v,Buf) else C.c_float(float(v)) if isinstance(v,(float,np.floating)) else C.c_int(int(v)) for v in args]
        p=(P*len(params))(*[C.addressof(a) for a in params])
        count=int((n+threads-1)//threads if blocks is None else blocks)
        ok(drv.cuLaunchKernel(self.f,count,1,1,threads,1,1,0,None,p,None))
class Module:
    def __init__(self,code):
        prog=P()
        assert not rtc.nvrtcCreateProgram(ref(prog),code.encode(),b'rigfit.cu',0,None,None)
        flags=[b'--gpu-architecture=sm_86',b'--use_fast_math',b'--std=c++17']
        res=rtc.nvrtcCompileProgram(prog,len(flags),(C.c_char_p*len(flags))(*flags))
        size=sz()
        if res:
            rtc.nvrtcGetProgramLogSize(prog,ref(size))
            msg=C.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(prog,msg)
            raise RuntimeError(msg.value.decode(errors='replace'))
        assert not rtc.nvrtcGetCUBINSize(prog,ref(size))
        cubin=C.create_string_buffer(size.value)
        assert not rtc.nvrtcGetCUBIN(prog,cubin)
        rtc.nvrtcDestroyProgram(ref(prog))
        self.ptr=P()
        ok(drv.cuModuleLoadData(ref(self.ptr),cubin))
    def __getattr__(self,name):
        kernel=Kernel(self,name);setattr(self,name,kernel)
        return kernel
if __name__=='__main__':
    op=Module('extern "C" __global__ void test(float *a,int n,float val){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)a[i]=a[i]*val+i;}')
    x=np.arange(1033,dtype='f')
    b=Buf(x)
    op.test(len(x),b,len(x),3.)
    np.testing.assert_array_equal(b.get(),x*4)
    print('RTX driver and compiled kernel OK',free())
