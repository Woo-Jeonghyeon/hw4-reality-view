"""Measure the composite of registered ground and learned upper range. Native camera space."""
from samples import *
from functools import lru_cache
ROUTE=np.load(D/'route.npy')
def active(k):
    return int(ROUTE[(k*3)//5,3])
@lru_cache(1)
def helper():
    return Module((R/'splat.cu').read_text(encoding='utf-8-sig')+r"""
extern "C" __global__ void examine(const float *data,const Spot *spots,const Key *keys,const int *offset,
           const uchar4 *target,float4 *out,float4 *facts,float *votes,int split,int survey){
    int tile=blockIdx.x,u=tile%TW*TILE+threadIdx.x%TILE,v=tile/TW*TILE+threadIdx.x/TILE;
    int px=v*W+u;uchar4 lab=target[px];V rgb={0.f,0.f,0.f};
    float t=1.f,ground=0.f,high=0.f,mz=0.f,z2=0.f;
    for(int j=offset[tile];j<offset[tile+1]&&t>.003f;j++){
        int i=keys[j]&0xffffff;Spot g=spots[i];
        float x=u-g.x,y=v-g.y,m=g.xx*x*x+2.f*g.xy*x*y+g.yy*y*y;
        if(m>8.f||fabsf(x)>55||fabsf(y)>55)continue;
        float a=__expf(-.5f*m)*g.opacity,w=t*a;
        const float *p=data+i*G;V q=rd(p+9);
        rgb=add(rgb,mul(q,w)); t*=1.f-a;
        if(i<split) high+=w;else ground+=w;
        float z=float((keys[j]>>24)&0x3ffffff)/32000.f;
        mz+=w*z;z2+=w*z*z;
        if(survey&&lab.w!=0&&w>.001f){
            float *stats=votes+i*10;
            atomicAdd(stats+lab.w-1,w);
            float err=fabsf(q.x*255.f-lab.x)+fabsf(q.y*255.f-lab.y)+fabsf(q.z*255.f-lab.z);
            atomicAdd(stats+4,w*err/3.f);
            if(lab.w!=2){
                atomicAdd(stats+5,w*lab.x);atomicAdd(stats+6,w*lab.y);atomicAdd(stats+7,w*lab.z);
                atomicAdd(stats+8,w*(x*x+y*y));atomicAdd(stats+9,w*w);
            }
        }
    }
    out[px]=make_float4(rgb.x,rgb.y,rgb.z,1.f-t);
    facts[px]=make_float4(ground,high,mz,z2);
}
""")
class Mixed(renderer.Scene):
    def __init__(self,m,train=False,vote=False):
        super().__init__(m,training=train);self.model_n=len(m)
        self.split=BUDGET;self.vote=vote
        self.facts=Buf((416,640,4))
        self.votes=Buf((len(m) if vote else 1,10)).zero()
    def prepare(self,k,c,custom=None):
        self.n=min(active(k),self.model_n)
        super().prepare(k,c,custom)
    def examine(self,k,c,gt=None):
        self.prepare(k,c)
        if self.vote: self.target.put(gt)
        helper().examine(640*416,self.data,self.spots,self.draw_keys,self.offset,self.target,self.out,self.facts,self.votes,self.split,int(self.vote),threads=64)
def audit(tag='base'):
    sc=Mixed(model(tag),vote=True)
    frames=data()
    start=time.monotonic()
    for i,(k,c) in enumerate(ds.ids()):
        sc.examine(k,c,frames[i])
        if i%100==0:print(i,'seconds',round(time.monotonic()-start,1),'free',free()[0],flush=True)
    stats=sc.votes.get();sc.close()
    np.save(D/(tag+'_votes.npy'),stats)
    g=np.load(D/'groups.npy');mass=stats[:,:4].sum(1)
    for flag in (0,1,2):
        mask=g==flag
        tot=stats[mask,:4].sum(0,dtype='d')
        print('group',flag,'total',np.round(tot).astype(int).tolist(),'weighted',np.round(tot/tot.sum(),4).tolist(),'support>1',int((mask&(mass>1)).sum()),'weak',int((mask&(mass<.05)).sum()))
def metric(pix,expected,info,lab):
    # Uncovered pixels get the viewer clear color, not artificial black.
    out=pix[:,:,:3]*255+(1-pix[:,:,3:])*np.array([14,16,19],'f')
    diff=np.abs(out-expected).mean(2)
    g,h=info[:,:,0],info[:,:,1]
    near,wall=masks(lab)
    sel={'floor_edge':near,'upper_edge':wall,'asphalt':lab==3,'verge':lab==4,'upper':lab==1,'static':(lab>0)&(lab!=2)}
    stats={}
    for nm,a in sel.items():
        other=h if nm in ('asphalt','verge','floor_edge') else g
        stats[nm]=[int(a.sum()),float(diff[a].sum()),int((a&(pix[:,:,3]<.5)).sum()),int((a&(other>.5)).sum()),int((a&(diff>36)).sum())]
    return stats,out.clip(0,255).astype('u1')
def summarize_metric(rows):
    agg={}
    for c in [*ORDER,'all']:
        subset=[r for r in rows if c=='all' or r['camera']==c]
        if not subset:continue
        agg[c]={}
        for key in subset[0]['stats']:
            n,loss,empty,mis,bad=np.array([r['stats'][key] for r in subset]).sum(0)
            agg[c][key]={'pixels':int(n),'mae':round(loss/max(1,n),4),'hole_pct':round(100*empty/max(1,n),4),'opposite_pct':round(100*mis/max(1,n),4) if key!='static' else None,'high_error_pct':round(100*bad/max(1,n),4)}
    return agg
def evaluate(sc,tag,split='val',images=True):
    t=time.monotonic();rows=[]
    for k,c,rgb,sem in raw_views(split):
        sc.examine(k,c)
        p=sc.out.get();facts=sc.facts.get()
        labs=kinds(c,rgb,sem)
        stats,out=metric(p,rgb,facts,labs)
        rows.append(dict(k=k,camera=c,stats=stats))
        if images and k in (25,85,130,205,250,265,280,295,310,325,340,355,415,445,535,580,595):
            dst=D/'figs'/tag
            dst.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(dst/f'{k}_{c}.png'),np.vstack((rgb,out))[:,:,::-1])
    agg=summarize_metric(rows);save_json(D/f'{tag}_{split}.json',dict(rows=rows,summary=agg))
    print(tag,split,len(rows),'seconds',round(time.monotonic()-t,1),{k:(v['mae'],v['hole_pct']) for k,v in agg['all'].items()},flush=True)
    return agg
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='audit':audit()
        else:
            sc=Mixed(model(tag));evaluate(sc,tag);sc.close()
