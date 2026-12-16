"""Conservative cross-camera contradiction from confirmed free space before a visible ground point."""
from inspect_scene import *
def mod():
    return Module((R/'splat.cu').read_text(encoding='utf-8-sig')+r"""
extern "C" __global__ void check(const float *data,const Spot *spots,const Key *keys,const int *offset,
           const uchar4 *target,float *records,int split,int c){
    int tile=blockIdx.x,u=tile%TW*TILE+threadIdx.x%TILE,v=tile/TW*TILE+threadIdx.x/TILE;
    if(u<3||u>=W-3||v<3||v>=H-3)return;
    int px=v*W+u;uchar4 lab=target[px];if(!lab.w||lab.w==2)return;
    int lo=offset[tile],hi=offset[tile+1];V rgb={0.f,0.f,0.f},bare=rgb;
    V expected={float(lab.x),float(lab.y),float(lab.z)},bg={14.f,16.f,19.f};
    bool ground=lab.w>=3;
    bool clear=ground&&target[px-2].w>=3&&target[px+2].w>=3&&target[px-2*W].w>=3&&target[px+2*W].w>=3;
    float t=1.f,tb=1.f,zground=0.f;int last=lo;
    for(int j=lo;j<hi&&tb>.003f;j++){
        int i=keys[j]&0xffffff;Spot g=spots[i];float x=u-g.x,y=v-g.y;
        float m=g.xx*x*x+2.f*g.xy*x*y+g.yy*y*y;
        if(m>8.f||fabsf(x)>55||fabsf(y)>55)continue;
        float a=__expf(-.5f*m)*g.opacity;
        const float *p=data+i*G;V q=mul(rd(p+9),255.f);
        if(i>=split){
            zground+=tb*a*float((keys[j]>>24)&0x3ffffff)/32000.f;
            bare=add(bare,mul(q,tb*a));tb*=1.f-a;
        }
        if(t>.003f){rgb=add(rgb,mul(q,t*a));t*=1.f-a;last=j+1;}
    }
    if(last==lo)return;
    rgb=add(rgb,mul(bg,t));bare=add(bare,mul(bg,tb));zground/=1.0001f-tb;
    V da=sub(rgb,expected),db=sub(bare,expected);
    float mae=(fabsf(da.x)+fabsf(da.y)+fabsf(da.z))/3.f;
    float improvement=(fabsf(db.x)+fabsf(db.y)+fabsf(db.z))/3.f-mae;
    float T=1.f;
    for(int j=lo;j<last&&T>.003f;j++){
        int i=keys[j]&0xffffff;Spot g=spots[i];float x=u-g.x,y=v-g.y;
        float m=g.xx*x*x+2.f*g.xy*x*y+g.yy*y*y;
        if(m>8.f||fabsf(x)>55||fabsf(y)>55)continue;
        float a=__expf(-.5f*m)*g.opacity,w=T*a;T*=1.f-a;
        if(i>=split||data[i*G+2]>4.3f||w<.001f)continue;
        float depth=float((keys[j]>>24)&0x3ffffff)/32000.f;
        bool conflict=clear&&tb<.20f&&zground-depth>fmaxf(.65f,depth*.12f);
        float *s=records+24*i+4*c;
        atomicAdd(s,w);
        if(conflict)atomicAdd(s+1,w*clamp((-improvement-4.f)/20.f,0.f,1.f));
        if(!ground)atomicAdd(s+2,w*clamp((improvement-3.f)/26.f,0.f,1.f));
        if(conflict)atomicAdd(s+3,w);
    }
}
""")
def gather(tag):
    m=model(tag);sc=Mixed(m)
    cam=mod()
    v=Buf((BUDGET,6,4)).zero()
    obs=data();t=time.monotonic()
    for i,(k,c) in enumerate(ds.ids()):
        sc.prepare(k,c)
        sc.target.put(obs[i])
        cam.check(640*416,sc.data,sc.spots,sc.draw_keys,sc.offset,sc.target,v,BUDGET,ds.cams.index(c),threads=64)
        if i%240==0:print(i,round(time.monotonic()-t,1),flush=True)
    result=v.get();sc.close()
    np.save(D/(tag+'_conflict.npy'),result)
    summed=result.sum(1)
    print('tested',int((summed[:,0]>1).sum()),'interference',[(float(b),int((summed[:,1]>b).sum())) for b in [.1,1.,10.]])
def confidence(tag):
    h=np.load(D/(tag+'_conflict.npy'))
    s=h.sum(1)
    bad=(h[:,:,1]/(h[:,:,0]+.95)).max(1)
    clear=(h[:,:,3]/(h[:,:,0]+.95)).max(1)
    good=s[:,2]/(s[:,0]+.01)
    weight=np.clip((bad-.028)/.22,0,1)*np.clip((clear-.14)/.5,0,1)*np.clip(s[:,1]/1.55,0,1)
    # Discount disagreement near genuinely useful silhouettes.
    factor=np.clip((.86-good)/.36,.25,1)
    return weight*factor
def run(tag,dst):
    if not (D/(tag+'_conflict.npy')).exists():gather(tag)
    weight=confidence(tag)
    print('down',int((weight>.01).sum()),'strong',int((weight>.75).sum()))
    m=model(tag);m[:BUDGET,12]*=1.-.98*weight
    np.save(D/(dst+'.npy'),m)
    scene=Mixed(m);evaluate(scene,dst);scene.close()
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
