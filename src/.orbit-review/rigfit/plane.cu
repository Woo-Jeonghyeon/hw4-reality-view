// Multi-baseline plane sweep for detailed static surfaces. Depth variable is axial in reference camera.
struct Pixel {float x,y,rx,ry,rz,depth,conf;};
struct Frame {float ax,ay,az,bx,by,bz,cx,cy,cz,tx,ty,tz,f,k;};
struct Cost {float depth, score, spread, agreement;};
__device__ float get(const unsigned char *im,int x,int y){
    return (float)im[y*640+x];
}
__device__ inline float robust(float a){return fminf(32.f,fabsf(a));}
extern "C" __global__ void sweep(int n,const Pixel *rays,const unsigned char *images,const unsigned char *labels,
                              const Frame *cams,int nv,Cost *out){
    int index=blockIdx.x;int slot=threadIdx.x;
    Pixel p=rays[index];
    float factor=__expf((slot-64)*.013f);
    float z=p.depth*factor;
    int x=int(p.x),y=int(p.y);
    float gray0=get(images,x,y);
    float loss=0.f, count=0,base=0.f, agree=0;
    for(int k=0;k<nv;k++){
        Frame m=cams[k];
        float X=(m.ax*p.rx+m.ay*p.ry+m.az*p.rz)*z+m.tx;
        float Y=(m.bx*p.rx+m.by*p.ry+m.bz*p.rz)*z+m.ty;
        float Z=(m.cx*p.rx+m.cy*p.ry+m.cz*p.rz)*z+m.tz;
        if(Z<2.f || Z>220.f)continue;
        float s=2.f*m.f/(Z+sqrtf(Z*Z+4.f*m.k*(X*X+Y*Y)));
        float a=319.5f+s*X,b=207.5f+s*Y;
        if(a<4||a>635||b<4||b>411)continue;
        int u=int(a+.5f),v=int(b+.5f);
        const unsigned char *pic=images+(k+1)*640*416;
        int label=labels[k*640*416+v*640+u];
        if(label==0)continue;
        // Exclude near-pure rotation, which barely constrains the depth.
        float parallax=hypotf(m.tx-X*m.tz/Z,m.ty-Y*m.tz/Z)*s;
        float w=fminf(1.f,parallax/6.f);
        float c=0.f;
        if(label==1){
            float gray1=get(pic,u,v),d=gray1-gray0;
            float scale=fminf(1.38f,fmaxf(.72f,z/Z));
            int radius=scale>1.25f?3:(scale<.75f?1:2);
            #pragma unroll
            for(int j=-1;j<=1;j++){
                #pragma unroll
                for(int i=-1;i<=1;i++){
                    float delta=get(pic,u+i*radius,v+j*radius)-get(images,x+2*i,y+2*j);
                    c+=.075f*robust(delta)+.036f*robust(delta-d);
                }
            }
            c+=.18f*robust(d);
            if(c<11.f)agree+=w;
        }else c=23.f;
        loss+=w*fminf(c,23.f);
        count+=w;
        base+=w*fminf(parallax,65.f);
    }
    float score=(loss+8.f)/(count+.5f)+(.7f+1.9f*p.conf)*fabsf((slot-64)*.013f)+4.f/(1+count);
    if(count<1.5f || z<2.5f || z>180.f)score=90.f;
    __shared__ float values[128];values[slot]=score;__syncthreads();
    __shared__ int best;
    if(slot==0){
        int i=0;
        for(int j=1;j<128;j++)if(values[j]<values[i])i=j;
        best=i;
    }
    __syncthreads();
    if(slot==best){
        float other=90.f;
        for(int j=0;j<128;j++)if(abs(j-slot)>10)other=fminf(other,values[j]);
        out[index]={z,score,other-score,agree};
    }
}
