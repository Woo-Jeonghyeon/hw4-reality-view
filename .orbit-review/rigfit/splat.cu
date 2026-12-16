// Calibrated front-to-back alpha compositing of anisotropic static Gaussians.
// The derivative of the thin normal thickness and d(Jacobian)/d(center) are
// stopped. Screen means, projected covariance, RGB and opacity are differentiated.
typedef unsigned long long Key;
#define NTH (blockIdx.x*blockDim.x+threadIdx.x)
#define W 640
#define H 416
#define TILE 8
#define TW 80
#define TH 52
#define SH 51
#define G 13
struct V { float x,y,z; };
__device__ inline V rd(const float *x){return {x[0],x[1],x[2]};}
__device__ inline V mul(V a,float s){return {a.x*s,a.y*s,a.z*s};}
__device__ inline V add(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ inline V sub(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline float norm(V a){return sqrtf(dot(a,a)+1.e-15f);}
__device__ inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
__device__ inline float clamp(float x,float a,float b){return fminf(b,fmaxf(a,x));}
__device__ inline V bound(V v,float limit){return mul(v,fminf(1.f,limit/norm(v)));}
__device__ inline void wr(float *p,V a){p[0]=a.x;p[1]=a.y;p[2]=a.z;}
struct Camera {V o,r,d,w;float f,b;};
struct Spot {float x,y,xx,xy,yy,opacity;};
struct Grad {float x,y,xx,xy,yy,r,g,b,a,vis,err;};
__device__ inline V cam(V pos,Camera c){
    V v=sub(pos,c.o);return {dot(v,c.r),dot(v,c.d),dot(v,c.w)};
}
__device__ inline float derivative(Camera c,V p,V &jx,V &jy){
    float h=sqrtf(p.z*p.z+4.f*c.b*(p.x*p.x+p.y*p.y));
    float s=2.f*c.f/(p.z+h);
    V tmp=add(mul(c.w,1.f/h),mul(add(mul(c.r,p.x),mul(c.d,p.y)),4.f*c.b/(h*(p.z+h))));
    jx=mul(sub(c.r,mul(tmp,p.x)),s);jy=mul(sub(c.d,mul(tmp,p.y)),s);
    return s;
}
extern "C" __global__ void project(int n,const float* __restrict__ data,const Camera *cam0,Spot *spots,int *counters,int *active,Key *keys,int cap){
    int i=NTH;if(i>=n)return;
    const float* p=data+i*G;
    Camera c=*cam0;
    V q=cam(rd(p),c);
    if(q.z<.4f || fabsf(q.x)>1.45f*q.z || fabsf(q.y)>1.55f*q.z || p[12]<.0001f)return;
    V jx,jy;float s=derivative(c,q,jx,jy);
    float x=319.5f+s*q.x,y=207.5f+s*q.y;
    if(x<0.f || x>=W || y<0.f || y>=H)return;
    V a=rd(p+3),b=rd(p+6),d=cross(a,b);
    d=mul(d,.16f*fminf(norm(a),norm(b))/norm(d));
    V u={dot(a,jx),dot(b,jx),dot(d,jx)},v={dot(a,jy),dot(b,jy),dot(d,jy)};
    float xx=dot(u,u)+.36f,yy=dot(v,v)+.36f,xy=dot(u,v);
    float inv=1.f/fmaxf(.01f,xx*yy-xy*xy);
    int l=max(0,int((x-fminf(55.f,sqrtf(8.f*xx)))/TILE));
    int r=min(TW-1,int((x+fminf(55.f,sqrtf(8.f*xx)))/TILE));
    int t=max(0,int((y-fminf(55.f,sqrtf(8.f*yy)))/TILE));
    int btm=min(TH-1,int((y+fminf(55.f,sqrtf(8.f*yy)))/TILE));
    int total=(r-l+1)*(btm-t+1);
    int start=atomicAdd(counters,total);
    if(start+total>cap)return;
    int k=atomicAdd(counters+1,1);
    active[k]=i;
    spots[i]={x,y,yy*inv,-xy*inv,xx*inv,p[12]};
    Key base=(Key(min(67108863u,(unsigned)(q.z*32000.f)))<<24)|i;
    for(int v=t;v<=btm;v++)for(int u=l;u<=r;u++){
        keys[start++]=(Key(v*TW+u)<<SH)|base;
    }
}
__device__ inline float huber(float x){return x*rsqrtf(x*x+.0016f);}
extern "C" __global__ void composite(const float *data,const Spot *spots,const Key *keys,const int *offset,
                                    const uchar4 *target,float4 *out,Grad *grad,int backward,float sky,float road){
    int pixel=NTH;if(pixel>=W*H)return;
    int tile=blockIdx.x,u=tile%TW*TILE+threadIdx.x%TILE,v=tile/TW*TILE+threadIdx.x/TILE;
    pixel=v*W+u;
    uchar4 y=target[pixel];
    int lo=offset[tile],hi=offset[tile+1];
    V color={0,0,0};float trans=1.f;
    int end=lo;
    for(int j=lo;j<hi && trans>.003f;j++){
        int i=keys[j]&0xffffff;
        Spot g=spots[i];
        float x=u-g.x,d=v-g.y;
        float m=g.xx*x*x+2.f*g.xy*x*d+g.yy*d*d;
        if(m>8.f || fabsf(x)>55 || fabsf(d)>55)continue;
        float alpha=g.opacity*__expf(-.5f*m);
        float w=alpha*trans;
        color=add(color,mul(rd(data+G*i+9),w));trans*=1.f-alpha;
        end=j+1;
    }
    out[pixel]=make_float4(color.x,color.y,color.z,1.f-trans);
    if(!backward || y.w==0 || end==lo)return;
    bool valid=y.w==1;
    V gt={y.x/255.f,y.y/255.f,y.z/255.f};
#ifdef STRAIGHT
    V diff=sub(color,mul(gt,1.f-trans));
#else
    V diff=sub(color,gt);
#endif
    V dc=valid?V{huber(diff.x)/3.f,huber(diff.y)/3.f,huber(diff.z)/3.f}:V{0,0,0};
    float da=valid?-.24f*huber(trans):(y.w==2?sky:road)*huber(1.f-trans);
#ifdef STRAIGHT
    if(valid)da=-.37f*huber(trans)-dot(dc,gt);
#endif
    float err=valid?(fabsf(diff.x)+fabsf(diff.y)+fabsf(diff.z))/3.f:0.f;
    float T=1.f;
    V tail=color;
    for(int j=lo;j<end;j++){
        int i=keys[j]&0xffffff;
        Spot g=spots[i];float x=u-g.x,d=v-g.y;
        float gx=g.xx*x+g.xy*d, gy=g.xy*x+g.yy*d;
        float m=x*gx+d*gy;
        if(m>8.f || fabsf(x)>55 || fabsf(d)>55)continue;
        float rho=__expf(-.5f*m),alpha=g.opacity*rho,w=T*alpha;
        V c=rd(data+G*i+9);
        tail=sub(tail,mul(c,w));
        float d_alpha=dot(dc,mul(c,T))+(da*trans-dot(dc,tail))/(1.f-alpha);
        float g0=d_alpha*alpha;
        Grad *h=grad+i;
        atomicAdd(&h->x,g0*gx);atomicAdd(&h->y,g0*gy);
        atomicAdd(&h->xx,.5f*g0*gx*gx);atomicAdd(&h->xy,g0*gx*gy);atomicAdd(&h->yy,.5f*g0*gy*gy);
        atomicAdd(&h->r,dc.x*w);atomicAdd(&h->g,dc.y*w);atomicAdd(&h->b,dc.z*w);
        atomicAdd(&h->a,d_alpha*rho);
        atomicAdd(&h->vis,w);atomicAdd(&h->err,w*err);
        T*=1.f-alpha;
    }
}
extern "C" __global__ void update(int n,const int *active,float *data,const float *initial,const Camera *cam0,
                                Grad *grad,float *m1,float *m2,float *stats,float lr,float move,float shape,float prune){
    int idx=NTH;if(idx>=n)return;
    int i=active[idx];
    Grad h=grad[i];grad[i]={};
    if(h.vis<.0005f)return;
    float *p=data+i*G;const float *base=initial+i*G;
    float *stat=stats+i*4;
    stat[0]+=1.f;stat[1]+=h.vis;stat[2]+=h.err;stat[3]+=sqrtf(h.x*h.x+h.y*h.y);
    Camera c=*cam0;V jx,jy;
    derivative(c,cam(rd(p),c),jx,jy);
    V mean=add(mul(jx,h.x),mul(jy,h.y));
    float g[G];wr(g,mean);
    #pragma unroll
    for(int a=3;a<9;a+=3){
        float u=dot(rd(p+a),jx),v=dot(rd(p+a),jy);
        wr(g+a,add(mul(jx,2.f*h.xx*u+h.xy*v),mul(jy,h.xy*u+2.f*h.yy*v)));
    }
    g[9]=h.r;g[10]=h.g;g[11]=h.b;g[12]=h.a+prune*fminf(1.f,h.vis);
    float sc=.5f*(norm(rd(base+3))+norm(rd(base+6)));
    float denom=1.f/(.20f+h.vis);
    // Visibility-local Adam. A bounded physical trust region limits drift on sparse views.
    #pragma unroll
    for(int j=0;j<G;j++){
        int id=i*G+j;
        float v=g[j]*denom;
        float a=m1[id]=.82f*m1[id]+.18f*v;
        float b=m2[id]=.965f*m2[id]+.035f*v*v;
        float rate=j<3?sc*move:j<9?sc*shape:j<12?.009f:.016f;
        p[j]-=lr*rate*a*rsqrtf(b+1.e-10f);
    }
    wr(p,add(rd(base),bound(sub(rd(p),rd(base)),sc*1.9f)));
    p[2]=fmaxf(.181f,p[2]);
    for(int j=3;j<9;j+=3){
        V a=rd(base+j);wr(p+j,add(a,bound(sub(rd(p+j),a),.83f*norm(a))));
    }
    for(int j=9;j<12;j++)p[j]=clamp(p[j],.012f,.98f);
#ifdef LIMITED
    for(int j=9;j<12;j++)p[j]=clamp(p[j],base[j]-.095f,base[j]+.095f);
#endif
    p[12]=clamp(p[12],.001f,.975f);
}
