// Stable 40-bit radix sort of depth + tile on GPU; the low 24-bit splat ID travels as payload.
typedef unsigned long long K64;
extern "C" __global__ void histogram(const K64 *keys,int count,int shift,int *hist){
    __shared__ unsigned int bins[256];
    int t=threadIdx.x;
    if(t<256)bins[t]=0;
    int i=blockIdx.x*512+t;
    __syncthreads();
    if(i<count)atomicAdd(bins+int((keys[i]>>shift)&255ull),1u);
    __syncthreads();
    if(t<256)hist[blockIdx.x*256+t]=bins[t];
}
__device__ inline int scan_warp(int v){
    unsigned int lane=threadIdx.x&31;
    #pragma unroll
    for(int s=1;s<32;s*=2){
        int tmp=__shfl_up_sync(0xffffffff,v,s);if(lane>=s)v+=tmp;
    }
    return v;
}
__device__ inline int scan256(int v,int *buf){
    int t=threadIdx.x;
    int w=t/32;
    int u=scan_warp(v);
    if((t&31)==31)buf[w]=u;
    __syncthreads();
    if(w==0){
        int a=t<8?buf[t]:0;
        int z=scan_warp(a);
        if(t<8)buf[t]=z;
    }
    __syncthreads();
    return u+(w?buf[w-1]:0);
}
extern "C" __global__ void scan_hist(int *hist,int nblocks,int *base){
    __shared__ int sums[8];
    int b=blockIdx.x,t=threadIdx.x;
    int carry=0;
    for(int j=0;j<nblocks;j+=256){
        int loc=(j+t)*256+b;
        int v=(j+t<nblocks)?hist[loc]:0;
        int u=scan256(v,sums);
        if(j+t<nblocks)hist[loc]=carry+u-v;
        carry+=sums[7];__syncthreads();
    }
    if(t==0)base[b]=carry;
}
extern "C" __global__ void scan_base(int *base){
    __shared__ int sums[8];
    int t=threadIdx.x,v=base[t];base[t]=scan256(v,sums)-v;
}
extern "C" __global__ void scatter(const K64 *src,K64 *dst,int count,int shift,const int *hist,const int *base){
    __shared__ int counts[16*256];
    int t=threadIdx.x;
    #pragma unroll
    for(int j=0;j<8;j++)counts[j*512+t]=0;
    int i=blockIdx.x*512+t;
    K64 key=i<count?src[i]:~K64(0);
    int bin=int((key>>shift)&255ull);
    unsigned int peers=__match_any_sync(0xffffffff,bin);
    int rank=__popc(peers&((1u<<(t&31))-1));
    int w=t/32;
    __syncthreads();
    if(!rank)counts[w*256+bin]=__popc(peers);
    __syncthreads();
    if(i>=count)return;
    int out=hist[blockIdx.x*256+bin]+base[bin]+rank;
    for(int j=0;j<w;j++)out+=counts[j*256+bin];
    dst[out]=key;
}
extern "C" __global__ void offsets(const K64 *keys,int n,int *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>4160)return;
    int l=0,r=n;
    while(l<r){
        int m=(l+r)/2;if(int(keys[m]>>51)<i)l=m+1;else r=m;
    }
    out[i]=l;
}
