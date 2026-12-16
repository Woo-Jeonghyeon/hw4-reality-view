"""Evaluate fixed models on independent slender-structure masks, never used for training.

Run from project root with python -B .orbit-review/joint_upgrade/geometry/vertical_eval.py
native CANDIDATE [CANDIDATE2] --split val. Use --split test only on locked candidates.
The CPU --check-source mode validates scoring against the 120 original validation
photos without loading any CUDA context. GPU mode uses the project rasterizer.
"""
import argparse
import hashlib
from collections import defaultdict
from vertical_source import *

def measure(rgb,sem,out,ref):
    """Foreground recovery. Dark holes fail alpha even when their RGB error is small."""
    y=ref['core']
    raw=rgb.reshape(-1,3)
    render=out.reshape(-1,4)
    delta=np.abs(render[y,:3].astype('f')-raw[y]).mean(1)
    alpha=render[:,3]>127
    covered=alpha[y]
    supported=covered&(delta<=24)
    support=np.zeros(len(raw),bool)
    support[y]=supported
    rows=[v for v in ref['rows'] if len(v)]
    rows_ok=sum(2*int(support[v].sum())>=len(v) for v in rows)
    # Candidate spread into source sky/road/floor/grass is reported separately.
    flank=ref['flank']
    # Confirm contrast at both apparent edges using the signed source gradient.
    # If the source neighbor is itself not a target (e.g. sky), transparency
    # is the correct rasterizer result, not a dark background pixel.
    tri=ref['centers']
    ref_lum=raw[tri].astype('f').mean(2)
    out_lum=render[tri,:3].astype('f').mean(2)
    raw_match=(ref['sign']*(ref_lum[:,[0,2]]-ref_lum[:,1:2])).min(1)>12
    raw_match&=SIGN[sem.ravel()[tri[:,1]]]
    target=SIGN[sem.ravel()[tri[:,[0,2]]]]
    active=alpha[tri[:,[0,2]]]
    edge_match=ref['sign']*(out_lum[:,[0,2]]-out_lum[:,1:2])>=6
    both=np.where(target,active&edge_match,~active).all(1)
    both&=support[tri[:,1]]&raw_match
    return dict(pixels=len(y),covered=int(covered.sum()),rgb_l1_sum=float(delta.sum()),
                supported=int(supported.sum()),source_rows=len(rows),supported_rows=int(rows_ok),
                clear_flank=len(flank),active_flank=int(alpha[flank].sum()),
                pairs=int(raw_match.sum()),paired_support=int(both.sum()))

def aggregate(records):
    result={}
    for group in ('trunk','bright'):
        for camera in ('all','front','left_pillar','right_pillar'):
            subset=[r for r in records if r['group']==group and (camera=='all' or r['camera']==camera)]
            if not subset:continue
            def frac(a,b,scale=100):
                den=sum(r[b] for r in subset)
                return round(scale*sum(r[a] for r in subset)/den,4) if den else None
            result[group+'_'+camera]=dict(regions=len(subset),
                views=len({(r['k'],r['camera']) for r in subset}),pixels=sum(r['pixels'] for r in subset),
                coverage_pct=frac('covered','pixels'),rgb_mae=frac('rgb_l1_sum','pixels',1),
                supported_pct=frac('supported','pixels'),row_support_pct=frac('supported_rows','source_rows'),
                paired_edge_pct=frac('paired_support','pairs'),flank_on_pct=frac('active_flank','clear_flank'))
    return result

def sources(frames):
    selected={}
    digest=hashlib.sha256()
    n=0
    for k,c,rgb,sem in frames:
        n+=1
        masks=source_rows(c,rgb,sem)
        if masks:
            assert (k,c) not in selected
            selected[(k,c)]=(rgb,sem,masks)
            for ref in masks:
                digest.update(f"{k}_{c}_{ref['group']}".encode())
                digest.update(ref['core'].astype('<i4').tobytes())
    return n,selected,digest.hexdigest()

def score(selected,render,tag,crops):
    records=[]
    for (k,c),(rgb,sem,masks) in selected.items():
        out=render(k,c,rgb,sem)
        assert out.shape==(416,640,4) and out.dtype==np.uint8
        for i,ref in enumerate(masks):
            obs=measure(rgb,sem,out,ref)
            line=dict(k=k,camera=c,region=i,group=ref['group'],**obs)
            records.append(line)
            ident=(k,c,i)
            if not crops[ident]:
                crops[ident]=[('raw',patch(rgb,ref,False)),('reference',patch(rgb,ref))]
            crops[ident].append((tag,patch(out[:,:,:3],ref,False)))
    return records

def montage(crops,path):
    if not crops:return
    rows=[]
    # Order only by camera, exposure and region index. No selection by outcome.
    for key in sorted(crops,key=lambda a:(a[1],a[0],a[2])):
        k,c,i=key
        row=[]
        for lbl,img in crops[key]:
            header=np.full((25,img.shape[1],3),20,'u1')
            text=lbl if lbl!='raw' else f'{c} {k}'
            cv2.putText(header,text,(4,17),0,min(.46,7/max(len(text),1)),(235,232,219),1,cv2.LINE_AA)
            row.append(np.vstack((header,img)))
        rows.append(np.hstack(row))
    if len(rows)%2:rows.append(np.zeros_like(rows[0]))
    contact=np.vstack([np.hstack(rows[j:j+2]) for j in range(0,len(rows),2)])
    cv2.imwrite(str(path),contact[:,:,::-1])

def source_test():
    n,sel,checksum=sources(validation_frames())
    assert n==120 and sel
    controls={'perfect':lambda rgb,s:np.dstack((rgb,255*SIGN[s].astype('u1'))),
              'transparent':lambda rgb,s:np.dstack((rgb,np.zeros_like(s)))}
    for tag,render in controls.items():
        result=score(sel,lambda k,c,rgb,s:render(rgb,s),tag,defaultdict(list))
        summary=aggregate(result)
        for group,metrics in summary.items():
            for key in ('coverage_pct','supported_pct','row_support_pct','paired_edge_pct'):
                expected=100 if tag=='perfect' else 0
                assert metrics[key] is None or metrics[key]==expected,(group,key,metrics[key])
    print('source controls pass',n,'views',len(sel),'with regions',len(result),'regions',checksum)

def evaluate(models,split):
    if not models or len(models)>3 or len(set(models))!=len(models):
        raise ValueError('Use one model, or native plus up to two unique candidates.')
    if any(not m.replace('_','').replace('-','').isalnum() for m in models):
        raise ValueError('Pass simple model names without .npy')
    sys.path.insert(0,str(HERE.parent))
    import common as joint
    joint.set_pose(True)
    assert np.allclose(joint.ds.T,joint.EXPOSURES)
    n,selected,checksum=sources(joint.raw_views(split))
    assert n==dict(val=120,test=240)[split]
    out=dict(split=split,views=n,views_with_regions=len(selected),core_sha256=checksum,
             source_code_sha256=hashlib.sha256((HERE/'vertical_source.py').read_bytes()).hexdigest(),
             measures_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),models={})
    crops=defaultdict(list)
    print('evaluating',n,'source views',len(selected),'with regions',flush=True)
    for name in models:
        src=joint.BASE if name=='native' else joint.HOME/(name+'.npy')
        model=joint.checked_model(src)
        digest=hashlib.sha256(model.data).hexdigest()
        scene=joint.renderer.Scene(model,training=False)
        try:
            rows=score(selected,lambda k,c,r,s:joint.render8(scene,k,c),name,crops)
        finally:
            scene.close()
            del scene,model
        summary=aggregate(rows)
        print(name,{k:v for k,v in summary.items() if k.endswith('_all')},flush=True)
        out['models'][name]=dict(model_data_sha256=digest,summary=summary,records=rows)
    prefix=HERE/('vertical_'+split+'_'+'_'.join(models))
    joint.save_json(prefix.with_suffix('.json'),out)
    montage(crops,prefix.with_suffix('.jpg'))
    print(prefix,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('models',nargs='*')
    parser.add_argument('--split',choices=['val','test'],default='val')
    parser.add_argument('--check-source',action='store_true')
    args=parser.parse_args()
    if args.check_source:
        assert args.split=='val' and not args.models
        source_test()
    else:evaluate(args.models,args.split)
