from near_repeater import *
from compare_projection_cuts import bounds,axes
from types import SimpleNamespace
def movies():
    obj=json.loads(report.read_text(encoding='utf8'))
    assert obj['inputs']==source_ids()
    df=(ASSETS/'projection.js').read_text('ascii')
    data=json.loads(df.split('=',1)[1].strip().rstrip(';'))
    assert data['inputs']==obj['inputs'] and [f['seq'] for f in data['frame']]==list(SEQ)
    m=ManualCuts(None,[cfg])
    draws=[]
    def add(c,i,idx,uv,q,mask):
        u,v=uv.T
        s=(v>145)&(v<415)&(u>1)&(u<638)&mask&(idx>=640*108)
        loc=uv[s].astype('f')+np.float32([(i%3)*640,(i//3)*272-144])
        draws.append((i,c,idx[s]-640*108,loc,q[s]))
    for i,c in enumerate(ORDER):
        idx,uv,q,mask,_=m.maps[1,c]
        add(c,i,idx,uv,q,mask)
        if c==RR:
            uv,z,_=grid(points[:,:2],True)
            ok=inview&bounds(c,uv,z,np.linalg.norm(points[:,:2],axis=1))
            add(c,i,np.arange(len(uv)),uv,points[:,:2],ok)
    def render(atlas,f):
        out=np.full((2,252*640,3),BG,dtype=np.uint8)
        used=np.zeros((2,252*640),bool)
        for it,(i,c,idx,uv,q) in enumerate(draws):
            good=np.ones(len(idx),bool)
            if i in (0,1,2):
                lat=f['lateral']
                dx=q[:,0]*lat[0]+q[:,1]*lat[1]+lat[2]
                good&=(dx>(-13 if i==2 else -3))&(dx<15.4)
            if c in (LR,LP):
                l,t,ri,bo=f[c];u=uv[:,0]-(i%3)*640;v=uv[:,1]-(i//3)*272+144
                good&=~((u>=l)&(u<=ri)&(v>=t)&(v<=bo))
            if i in (0,1):
                ij=np.rint(uv).astype('i')
                good&=atlas[ij[:,1],ij[:,0],3]>190
            rgb=remap(atlas,uv)[:,:3]
            for side in ([it-4] if c==RR else (0,1)):
                sel=good&~used[side,idx]
                used[side,idx[sel]]=True
                out[side,idx[sel]]=rgb[sel]
        return out.reshape(2,252,640,3)
    paper=Image.new('RGB',(1280,678),(15,22,25))
    d=ImageDraw.Draw(paper)
    for x,title,col in [(0,'직전 통합 보정','#ffdb98'),(640,'전방 기준으로 오른쪽 리피터 보정','#8feedd')]:
        d.text((x+14,23),title,font=font(20,True),fill=col,anchor='lm')
        d.text((x+14,321),'자차 오른쪽 점선   /   같은 위치 2배 확대',font=font(16,False),fill=col,anchor='lm')
    d.text((14,657),'원본 6개  ·  필러와 전방 고정  ·  640×360',font=font(16,False),fill='#bbc8d0',anchor='lm')
    paper=np.asarray(paper)[:,:,::-1].copy()
    tmp=CHECK/'near.part.mp4'
    enc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y',
       '-f','rawvideo','-pix_fmt','bgr24','-s','1280x678','-r','30','-i','pipe:0','-an','-c:v','libx264',
       '-threads','3','-preset','veryfast','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
    refs=[]
    try:
        with (ASSETS/'camera_crops.js').open('r',encoding='ascii') as src:
            header=next(src)
            assert all(h in header for h in obj['inputs'].values())
            for k in range(600):
                tex=base64.b64decode(next(src).strip().strip(',').strip('"'))
                atlas=cv2.imdecode(np.frombuffer(tex,'u1'),cv2.IMREAD_UNCHANGED)
                assert atlas.shape==(544,1920,4)
                a=render(atlas,data['frame'][k])
                refs.append(a[:,5::10,5::10])
                img=paper.copy()
                img[46:298]=np.hstack(a)
                for j,x in enumerate([0,640]):
                    img[340:636,x:x+640]=cv2.resize(a[j,98:246,266:586],(640,296))
                img[:640,639:641]=[52,47,40]
                cv2.putText(img,f'{k/30:05.2f} s   /   HW4 #{SEQ[k]}',(1000,663),0,.63,(232,236,221),1,cv2.LINE_AA)
                if k in (37,183,413,522,599):cv2.imwrite(str(CHECK/f'near{k}.png'),img)
                enc.stdin.write(memoryview(img))
                if k%150==0:print(k,flush=True)
    finally:
        enc.stdin.close()
        if enc.wait():raise RuntimeError('encoder')
    cap=cv2.VideoCapture(str(tmp))
    assert cap.get(5)==30 and cap.get(7)==600
    for k in range(600):
        ok,im=cap.read()
        assert ok and im.shape==(678,1280,3)
        if k in (37,183,413,522,599):assert cv2.absdiff(im,cv2.imread(str(CHECK/f'near{k}.png'))).mean()<4
    cap.release()
    np.stack(refs).tofile(CHECK/'near_native.bgr')
    tmp.replace(file)
    print('checked 600',file)
if __name__=='__main__':movies()
