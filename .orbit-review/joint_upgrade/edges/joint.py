"""Joint floor and low static splats, with frozen calibration, camera times and route.
Opaque moving objects do not contribute. Do not assign low static splats to asphalt.
The renderer uses an analytic derivative of image position, covariance, RGB & alpha.
"""
from inspect_scene import *
def substitute(src,before,after):
    assert src.count(before)==1,before
    return src.replace(before,after)
@lru_cache(1)
def kernel():
    # Optional constrained update relative to the original camera-supported footprint.
    src=(R/'splat.cu').read_text(encoding='utf-8-sig')
    src=substitute(src,'bool valid=y.w==1;', 'bool valid=y.w==1 || y.w==3 || y.w==4;')
    src=substitute(src,'    float T=1.f;',"""
    // Emphasize the two sides of the semantic contour, without a target color for the sky.
    float gain=(y.w==4?1.1f:(y.w==3?.57f:.78f));
    int nn[4]={-6,6,-6*W,6*W};
    if(valid&&u>=6&&u<W-6&&v>=6&&v<H-6){
        for(int d=0;d<4;d++){
            auto q=target[pixel+nn[d]];
            if(q.w!=0 && q.w!=2 && (q.w>=3)!=(y.w>=3))gain=fmaxf(gain,1.7f);
        }
    }
    dc=mul(dc,gain); da*=gain;
    float T=1.f;""")
    src=substitute(src,'float lr,float move,float shape,float prune){','float lr,float move,float shape,float prune, const float4 *conf,int split){')
    src=substitute(src,'if(h.vis<.0005f)return;',"""
    float4 policy=conf[i]; bool upper=i<split;
    if(h.vis<.0005f || policy.x<=.00001f)return;
    """)
    src=substitute(src,'p[j]-=lr*rate*a*rsqrtf(b+1.e-10f);',"""
        float weight=j<9?policy.y:(j<12?policy.x:policy.z);
        p[j]-=lr*weight*rate*a*rsqrtf(b+1.e-10f);
    """)
    src=substitute(src,'p[2]=fmaxf(.181f,p[2]);',"""
        if(upper){
            // Prevent crossing the viewer's ground/elevated interface.
            wr(p,add(rd(base),bound(sub(rd(p),rd(base)),fminf(.09f,.95f*sc))));
            p[2]=fmaxf(.181f,p[2]);
        }else{
            wr(p,add(rd(base),bound(sub(rd(p),rd(base)),fminf(.105f,.75f*sc))));
            p[2]=base[2]+clamp(p[2]-base[2],-.023f,.023f);
            if(fabsf(base[2])<=.159f)p[2]=clamp(p[2],-.159f,.159f);
        }
    """)
    src=substitute(src,'    for(int j=9;j<12;j++)p[j]=clamp(p[j],.012f,.98f);',"""
    if(!upper){
        // Anchor the fitted axes to the tangent plane. No free rotation into the sky.
        for(int j=3;j<9;j+=3){
            V a=rd(base+j);wr(p+j,add(a,bound(sub(rd(p+j),a),.45f*norm(a))));
            p[j+2]=base[j+2]+clamp(p[j+2]-base[j+2],-.007f,.007f);
        }
    }
    for(int j=9;j<12;j++)p[j]=clamp(p[j],.012f,.98f);
    """)
    src=substitute(src,'base[j]-.095f,base[j]+.095f','base[j]-policy.w,base[j]+policy.w')
    src=substitute(src,'p[12]=clamp(p[12],.001f,.975f);','p[12]=clamp(p[12],upper?.001f:.035f,.975f);')
    if kernel.separation:
        # Differentiate the transmittance of the WRONG layer. Treat its membership
        # as a second emitted quantity, with the same alpha weights as radiance.
        src=substitute(src,'    int end=lo;',"""
        float wrong=0.f; int end=lo;
        bool pavement=y.w>=3;
        """)
        src=substitute(src,'        float w=alpha*trans;','        float w=alpha*trans; wrong+=w*float((i<SPLIT)==pavement);')
        src=substitute(src,'    float T=1.f;',"""
        float reliable=1.f;
        if(u<3||v<3||u>=W-3||v>=H-3)reliable=0.f;
        else{
            int nb[4]={-3,3,-3*W,3*W};
            for(int j=0;j<4;j++){
                int cat=target[pixel+nb[j]].w;
                if(!cat||cat==2||((cat>=3)!=pavement))reliable=.12f;
            }
        }
        // Asymmetric cost. Strongly protect unambiguous road and verge pixels.
        float dwrong=valid?SEP*gain*reliable*(pavement?1.f:.26f)*huber(wrong):0.f;
        float T=1.f;
        """)
        src=substitute(src,'        float g0=d_alpha*alpha;',"""
        float occupied=float((i<SPLIT)==pavement);
        wrong-=w*occupied;
        d_alpha+=dwrong*(T*occupied-wrong/(1.f-alpha));
        float g0=d_alpha*alpha;
        """)
        src=f'#define SEP {kernel.separation:.7f}f\n#define SPLIT {BUDGET}\n'+src
    if getattr(kernel,'bounded',False):
        src=substitute(src,'    for(int j=9;j<12;j++)p[j]=clamp(p[j],.012f,.98f);',"""
        for(int j=3;j<9;j+=3){
            V a=rd(base+j);
            float limit=upper?fminf(.125f,norm(a)*.56f):fminf(.18f,norm(a)*.56f);
            wr(p+j,add(a,bound(sub(rd(p+j),a),limit)));
        }
        for(int j=9;j<12;j++)p[j]=clamp(p[j],.012f,.98f);
        """)
    return Module('#define LIMITED 1\n#define STRAIGHT 1\n'+src)
def weights(m,seed=None,geometry=True):
    votes=np.load(D/'base_votes.npy')
    g=np.load(D/'groups.npy');p=np.load(D/'planes.npy')
    mass=votes[:,:4].sum(1)
    stat=votes[:,:4]/np.maximum(mass[:,None],.001)
    ground=(g!=0)
    above=(g==0)&((stat[:,2:].sum(1)>.002)|(m[:,2]<1.4))
    contact=ground&((stat[:,3]>.045)|(stat[:,0]>.02)|(np.abs(m[:,2])>.02))
    # No influence on well-supported lane markings and road interiors.
    q=np.zeros((len(m),4),'f')
    q[above]=[.36,.32,.62,.060]
    q[contact]=[.87,.38,.9,.154]
    lateral=contact&(p[:,8]>.5)&(stat[:,2:].sum(1)>.64)&(mass>1.)
    tilt=lateral&(p[:,9]>.5)
    q[lateral,1]=.72
    if geometry:
        # A cautious prior: blend only a fraction of the verified height.
        select=lateral&(np.abs(m[:,2])<.129)
        dz=p[:,2]-m[:,2]
        m[select,2]+=np.clip(dz[select]*.21,-.032,.032)
        for axis in [3,6]:
            pred=(m[:,axis:axis+2]*p[:,:2]).sum(1)
            m[tilt,axis+2]+=np.clip(.42*(pred[tilt]-m[tilt,axis+2]),-.012,.012)
    if seed is not None:q[seed]=[1.,.92,1.,.12]
    print('trainable (upper, floor, geometry, orientation)',int(above.sum()),int(contact.sum()),int(lateral.sum()),int(tilt.sum()),flush=True)
    return q
def train(args):
    t=time.monotonic();renderer.kernel=kernel
    kernel.bounded=args.bounded
    kernel.separation=args.separation
    m=model(args.source)
    ids=np.load(D/(args.seeds+'.npy')) if args.seeds else None
    policy=weights(m,ids,not args.no_geometry)
    if args.policy:
        policy=np.load(D/(args.policy+'.npy'))
    if args.focus:
        q=np.zeros_like(policy)
        q[ids]=policy[ids]
        q[:BUDGET]=policy[:BUDGET]*np.array([.6,.5,.7,1])
        policy=q
    if args.separation:
        vis=np.load(D/'limited_05_conflict.npy').sum(1)
        q=vis[:,3]>.06
        policy[np.where(q)[0]]=[.29,.27,.9,.064]
    if args.ground_only:policy[:BUDGET]=0
    scene=Mixed(m,train=True);scales=Buf(policy)
    if args.bounded:
        reference=model('base')
        if args.origin:reference=model(args.origin)
        elif ids is not None:reference[ids]=model('patch')[ids]
        scene.base.put(reference)
    frames=data()
    keys=ds.ids()
    order=np.arange(len(keys))
    rng=np.random.default_rng(123)
    save_json(D/(args.tag+'_run.json'),vars(args))
    if args.initial:evaluate(scene,args.tag+'_00')
    for e in range(1,args.epochs+1):
        rng.shuffle(order)
        lr=args.lr*(.28+.72*(.5+.5*np.cos((e-1)*np.pi/args.epochs)))
        t0=time.monotonic()
        for counter,i in enumerate(order,1):
            k,c=keys[i]
            if args.thin>1 and k//3%args.thin!=(e-1)%args.thin:continue
            if args.main and c not in ORDER:continue
            scene.run(k,c,frames[i],True,sky=.27,road=0.)
            n=scene.n_active
            scene.kernel.update(n,n,scene.active,scene.data,scene.base,scene.camera,scene.g,scene.first,scene.second,scene.stats,float(lr if c in ORDER else lr*.40),float(args.move),float(args.shape),.00025,scales,BUDGET)
            if counter%240==0:print(e,counter,'seconds',round(time.monotonic()-t0,1),'free',free()[0],flush=True)
        print(e,'time',round(time.monotonic()-t0,1),flush=True)
        if e in args.save or e==args.epochs:
            a=scene.data.get()
            assert a.shape==m.shape and np.isfinite(a).all()
            assert np.array_equal(m[policy[:,0]==0],a[policy[:,0]==0])
            print('max diff',np.round(np.abs(a-m).max(0),4).tolist(),flush=True)
            label=f'{args.tag}_{e:02}'
            np.save(D/(label+'.npy'),a)
            evaluate(scene,label)
    scene.close()
    print('elapsed',round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('--source',default='base')
    parser.add_argument('--policy')
    parser.add_argument('--epochs',type=int,default=4)
    parser.add_argument('--thin',type=int,default=1)
    parser.add_argument('--save',type=int,nargs='+',default=[1,2,4])
    parser.add_argument('--lr',type=float,default=.95)
    parser.add_argument('--move',type=float,default=.021)
    parser.add_argument('--shape',type=float,default=.017)
    parser.add_argument('--no-geometry',action='store_true')
    parser.add_argument('--ground-only',action='store_true')
    parser.add_argument('--focus',action='store_true')
    parser.add_argument('--main',action='store_true')
    parser.add_argument('--separation',type=float,default=0.)
    parser.add_argument('--bounded',action='store_true')
    parser.add_argument('--initial',action='store_true')
    parser.add_argument('--seeds')
    parser.add_argument('--origin')
    train(parser.parse_args())
