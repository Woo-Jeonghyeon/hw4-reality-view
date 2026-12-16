"""Fixed-sample, class-agnostic vehicle box recall. Unmatched proposals require manual review."""
from hw4_detection_audit import D,CAMS,detections,image_cache,timeline,cv2,np,json,ROOT
import csv
from scipy.optimize import linear_sum_assignment

def size(b,w=32,h=16):
    return b[2]-b[0]>=w and b[3]-b[1]>=h

def iou(boxes,proposals):
    a=np.array(boxes,float).reshape(-1,1,4)
    b=np.array(proposals,float).reshape(1,-1,4)
    d=np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2])
    common=np.prod(np.maximum(d,0),axis=2)
    return common/(np.prod(a[:,:,2:]-a[:,:,:2],2)+np.prod(b[:,:,2:]-b[:,:,:2],2)-common)

def match(boxes,proposals,gate=.5):
    v=iou(boxes,proposals)
    ii,jj=linear_sum_assignment(-np.where(v>=gate,v+1+min(v.shape),0))
    hits={int(i):int(j) for i,j in zip(ii,jj) if v[i,j]>=gate}
    return v,hits

def csv_out(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def sheet(candidates,name):
    raw=image_cache()
    for start in range(0,len(candidates),48):
        sub=candidates[start:start+48]
        img=np.zeros((128*((len(sub)+5)//6),6*200,3),np.uint8)
        for j,row in enumerate(sub):
            k,cam=int(row['frame']),row['camera']
            x,y=j%6*200,j//6*128
            frame=raw[k,CAMS.index(cam)].copy()
            l,t,r,b=row['box']
            pad=3
            cv2.rectangle(frame,(max(0,l-pad),max(0,t-pad)),(min(639,r+pad),min(415,b+pad)),(0,181,255),1)
            ratio=max(116/200,1.7*(r-l)/200,1.7*(b-t)/100)
            ww=min(640,round(200*ratio)); hh=min(416,round(100*ratio))
            l0=max(0,min(640-ww,(l+r-ww)//2));t0=max(0,min(416-hh,(t+b-hh)//2))
            img[y+24:y+124,x:x+200]=cv2.resize(frame[t0:t0+hh,l0:l0+ww],(200,100))
            cv2.putText(img,f"{start+j} {k} {CAMS.index(cam)} {row.get('key','')}",(x+3,y+16),0,.43,(245,245,245),1,cv2.LINE_AA)
        cv2.imwrite(str(D/f'{name}_{start}.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,94])

def main():
    label_path=D/'sample_boxes.json'
    if not label_path.exists():label_path=ROOT/'tests/fixtures/hw4_detection_boxes.json'
    refs=json.loads(label_path.read_text(encoding='utf8'))
    seq=timeline()
    models={tag:detections(tag) for tag in 'nsm'}
    missing=[]
    unmatched=[]
    all_rows=[]
    thresholds={tag:{str(x):0 for x in [.24,.35,.5]} for tag in models}
    for key,labels in refs.items():
        k=int(key)
        assert len(labels)==len(CAMS)
        for cam,labels_cam in zip(CAMS,labels):
            targets=[b for b in labels_cam if size(b)]
            rows=[dict(frame=k,seq=seq[k],camera=cam,box=b,large=int(size(b,48,24))) for b in targets]
            for tag,model in models.items():
                preds=model[k][cam]
                coords=[v['box'] for v in preds]
                for t in thresholds[tag]:
                    thresholds[tag][t]+=len(match(targets,[a['box'] for a in preds if a['score']>=float(t)])[1])
                overlap,hits=match(targets,coords)
                for i,row in enumerate(rows):
                    idx=hits.get(i)
                    row[tag]=int(idx is not None)
                    row[tag+'_iou']=round(float(overlap[i,idx]) if idx is not None else float(overlap[i].max(initial=0.)),3)
                    row[tag+'_conf']=round(preds[idx]['score'],3) if idx is not None else ''
                for i,item in enumerate(preds):
                    if i in hits.values() or not size(item['box']):continue
                    best=iou([item['box']],labels_cam).max(initial=0.)
                    unmatched.append(dict(frame=k,seq=seq[k],camera=cam,box=item['box'],score=item['score'],cls=item['cls'],tag=tag,
                                          iou=round(float(best),3),key=tag+' %.2f %.2f'%(item['score'],best)))
            all_rows+=rows
            for row in rows:
                row['key']=''.join(t if row[t] else '-' for t in 'nsm')
                if row['key']!='nsm':missing.append(row)
    summary={}
    for tag,model in models.items():
        timing=json.loads((D/(tag+'_timing.json')).read_text())
        vals={f:round(timing[f],3) for f in ['total','mean','median','p95']}
        vals['thresholds']=thresholds[tag]
        for label,group in [('all',all_rows),('large',[r for r in all_rows if r['large']]),('small',[r for r in all_rows if not r['large']])]+[(c,[r for r in all_rows if r['camera']==c]) for c in CAMS]:
            vals[label]=[sum(r[tag] for r in group),len(group)]
        vals['iou_hit']=round(float(np.median([r[tag+'_iou'] for r in all_rows if r[tag]])),3)
        vals['predictions_by_size']=[sum(size(p['box'],w,h) for a in model for c in CAMS for p in a[c]) for w,h in [(32,16),(48,24)]]
        vals['unmatched_proposals']=sum(r['tag']==tag for r in unmatched)
        print(tag,vals)
        summary[tag]=vals
    frame_rows=[dict(frame=k,seconds=round(k/30,4),seq=s,camera=c,**{t:len(v[k][c]) for t,v in models.items()}) for k,s in enumerate(seq) for c in CAMS]
    csv_out(D/'sample_checks.csv',all_rows)
    csv_out(D/'frame_counts.csv',frame_rows)
    (D/'summary.json').write_text(json.dumps(summary,indent=2))
    for name,records in [('missing',missing),('unmatched',unmatched)]:
        print(name,len(records))
        (D/(name+'.json')).write_text(json.dumps(records,indent=1))
        sheet(records,name)

def blind_sample():
    """Use fixed random samples from the full replay. Hide model and score during visual review."""
    from random import Random
    rng=Random(20261214)
    pool=[]
    for tag in ('n','s','m','n_10'):
        model=detections(tag)
        rows=[dict(frame=k,camera=cam,box=p['box'],tag=tag,score=p['score'],cls=p['cls']) for k,r in enumerate(model) for cam in CAMS for p in r[cam] if tag!='n_10' or p['score']<.24]
        pool+=rng.sample(rows,48)
    rng.shuffle(pool)
    (D/'blind_boxes.json').write_text(json.dumps(pool))
    raw=image_cache()
    for index in range(4):
        im=np.zeros((8*138,6*206,3),np.uint8)
        for j,r in enumerate(pool[index*48:(index+1)*48]):
            x,y=(j%6)*206,(j//6)*138
            src=raw[r['frame'],CAMS.index(r['camera'])]
            l,t,right,b=r['box']
            scale=min(4.,158./(right-l),94./(b-t))
            cx=(l+right)*.5;cy=(b+t)*.5
            mat=np.float32([[scale,0,102-cx*scale],[0,scale,57-cy*scale]])
            patch=cv2.warpAffine(src,mat,(204,116),flags=cv2.INTER_LINEAR,borderValue=(32,32,32))
            ww=int(0.5*scale*(right-l)+3);hh=int(.5*scale*(b-t)+3)
            for i in (-1,1):
                for v in (-1,1):
                    u=102+ww*i;q=57+hh*v
                    cv2.line(patch,(u,q),(u-7*i,q),(20,212,252),1)
                    cv2.line(patch,(u,q),(u,q-7*v),(20,212,252),1)
            im[y+20:y+136,x:x+204]=patch
            cv2.putText(im,str(j+index*48),(x+3,y+15),0,.52,(255,255,255),1,cv2.LINE_AA)
        cv2.imwrite(str(D/f'blind{index}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,94])

if __name__=='__main__':
    import sys
    if '--blind' in sys.argv:blind_sample()
    else:main()
