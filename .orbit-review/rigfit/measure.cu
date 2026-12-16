// Splat visibility statistics in the fitting images, with contribution weighting for occlusion.
extern "C" __global__ void evidence(const float *data,const Spot *spots,const Key *keys,const int *offset,
                                   const uchar4 *target,float *moments){
    int tile=blockIdx.x,u=tile%TW*TILE+threadIdx.x%TILE,v=tile/TW*TILE+threadIdx.x/TILE;
    int pixel=v*W+u;
    uchar4 y=target[pixel];if(y.w==0)return;
    int lo=offset[tile],hi=offset[tile+1];
    float trans=1.f;
    for(int j=lo;j<hi && trans>.003f;j++){
        int i=keys[j]&0xffffff;
        Spot g=spots[i];
        float x=u-g.x,d=v-g.y;
        float m=g.xx*x*x+2.f*g.xy*x*d+g.yy*d*d;
        if(m>8.f || fabsf(x)>55 || fabsf(d)>55)continue;
        float alpha=g.opacity*__expf(-.5f*m),w=alpha*trans;
        trans*=1.f-alpha;
        if(w<.001f)continue;
        float* out=moments+7*i;
        if(y.w==1){
            atomicAdd(out,w);
            atomicAdd(out+1,y.x*w/255.f);atomicAdd(out+2,y.y*w/255.f);atomicAdd(out+3,y.z*w/255.f);
            atomicAdd(out+4,(y.x*y.x+y.y*y.y+y.z*y.z)*(w/(3.f*255.f*255.f)));
        }else if(y.w==2)atomicAdd(out+5,w);
        else atomicAdd(out+6,w);
    }
}
