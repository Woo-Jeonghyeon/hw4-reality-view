// One thread per hypothesized surface point. Ignore cars, incompatible labels and grazing rays.
// Pixel evidence can be drawn from multiple frames on any of the six calibrated cameras.
extern "C" __global__ void sweep(int n, int nx, float x0, float y0, float ds,
        const float *heights, int nz, const Camera *rig, const uchar4 *images, int views,
        float *out) {
    int i=NTH;if(i>=n)return;
    int k=i/nz,j=i-k*nz;
    V world={x0+ds*(k%nx),y0+ds*(k/nx),heights[j]};
    float lawn=0.f,road=0.f,wall=0.f,wt=0.f,best=0.f;
    V mean={0,0,0},m2={0,0,0};int count=0;
    for(int h=0;h<views;h++){
        Camera c=rig[h];V q=cam(world,c);
        if(q.z<1.4f||q.z>28.f||fabsf(q.x)>1.25f*q.z||fabsf(q.y)>1.2f*q.z)continue;
        float dist2=dot(q,q);
        if(dist2>28.f*28.f)continue;
        float den=q.z+sqrtf(q.z*q.z+4.f*c.b*(q.x*q.x+q.y*q.y));
        float scale=2.f*c.f/den;
        float u=319.5f+scale*q.x,v=207.5f+scale*q.y;
        if(u<4.f||v<8.f||u>635.f||v>367.f)continue;
        int x=__float2int_rn(u),y=__float2int_rn(v);
        const uchar4 *img=images+W*(y+h*H)+x;uchar4 mid=img[0];
        if(!mid.w||mid.w==2)continue;
        float w=100.f/(36.f+dist2);
        if(c.o.z<1.f)w*=.3f;
        if(mid.w==1){wall+=w;continue;}
        if(mid.w==3){road+=w;continue;}
        lawn+=w;count++;
        int stride=dist2<100.f?2:1;
        V color={float(mid.x)*2.f,float(mid.y)*2.f,float(mid.z)*2.f};float t=2.f;
        int nbrs[4]={-stride,stride,-W*stride,W*stride};
        for(int z=0;z<4;z++){
            auto a=img[nbrs[z]];
            if(a.w==mid.w){color=add(color,V{float(a.x),float(a.y),float(a.z)});t+=1.f;}
        }
        color=mul(color,1.f/t);
        w*=t/6.f;
        V diff=sub(color,mean);
        wt+=w;mean=add(mean,mul(diff,w/wt));
        V d=sub(color,mean);
        m2=add(m2,mul(V{diff.x*d.x,diff.y*d.y,diff.z*d.z},w));
        best=fmaxf(best,w);
    }
    float *r=out+i*9;
    wr(r,mean);r[3]=sqrtf(fmaxf(0.f,(m2.x+m2.y+m2.z)/(3.f*wt+.00001f)));
    r[4]=lawn;r[5]=road;r[6]=wall;r[7]=count;r[8]=wt-best;
}
