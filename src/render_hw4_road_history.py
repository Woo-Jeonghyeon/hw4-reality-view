"""Fill uncovered ground with earlier front-camera road samples in world coordinates."""
import cv2
import numpy as np

import check_hw4_road_pixels as road
from fit_hw4_gaussians import ROOT, SEQS, box
from render_hw4_full_overlap import live_frames, screen_surface
from render_hw4_road_pass import AX, FRONT, YL
from render_hw4_sides import writer

CELL=.035
MAX_AGE=90  # source counter runs at 36 Hz


class RoadHistory:
    def __init__(self):
        centers=np.stack([road.POSES[s][0] for s in SEQS])
        self.origin=centers.min(axis=0)-25
        w,h=np.ceil((centers.max(axis=0)+25-self.origin)/CELL).astype(int)+1
        self.last=np.full((h,w),-1000,np.int16)
        self.confirmed=self.last.copy()
        self.candidate=np.zeros((h,w,3),np.uint8)
        self.color=self.candidate.copy()
        self.last_xy=None

    def observe(self,seq):
        pos,rot=road.POSES[seq]
        # Wait for a different viewpoint before accepting a second observation.
        if self.last_xy is not None and np.linalg.norm(pos-self.last_xy)<.35:
            return
        self.last_xy=pos
        corners=np.array([[-10,2],[10,2],[-10,20],[10,20]])@rot.T+pos
        lo=np.floor((corners.min(axis=0)-self.origin)/CELL).astype(int)
        hi=np.ceil((corners.max(axis=0)-self.origin)/CELL).astype(int)+1
        x,y=np.meshgrid(np.arange(lo[0],hi[0]),np.arange(lo[1],hi[1]))
        world=np.stack((x,y),axis=-1)*CELL+self.origin
        xy=(world-pos)@rot
        uv,z=road.project(FRONT,np.dstack((xy,np.zeros_like(x))))
        u,v=uv.transpose(2,0,1)
        keep=(z>1)&(u>16)&(u<623)&(v>270)&(v<399)&(xy[:,:,1]<19)&(np.abs(xy[:,:,0])<8)
        station,lateral=(world@AX.T).transpose(2,0,1)
        # After the junction, reject the raised median and the opposing lanes.
        keep&=(station<16.65)|(lateral>YL-.12)
        l,t,r,b=box(seq)
        keep&=~((u>l-12)&(u<r+12)&(v>t-8)&(v<b+15))
        frame=road.photo("front",seq)
        rgb=cv2.remap(frame,((u+.5)*frame.shape[1]/640-.5).astype("f"),
                      ((v+.5)*frame.shape[0]/416-.5).astype("f"),cv2.INTER_LINEAR)
        xx,yy=x[keep],y[keep]
        color=rgb[keep]
        age=seq-self.last[yy,xx]
        diff=np.max(np.abs(color.astype(np.int16)-self.candidate[yy,xx]),axis=1)
        stable=(age>=6)&(age<=24)&(diff<=24)
        self.color[yy[stable],xx[stable]]=color[stable]
        self.confirmed[yy[stable],xx[stable]]=seq
        self.candidate[yy,xx]=color
        self.last[yy,xx]=seq

    def fill(self,frame,world,eligible,seq):
        y,x=np.nonzero(eligible)
        ix,iy=np.rint((world[y,x]-self.origin)/CELL).astype(int).T
        h,w=self.last.shape
        inside=(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
        y,x,ix,iy=[a[inside] for a in (y,x,ix,iy)]
        age=seq-self.confirmed[iy,ix]
        ok=(age>0)&(age<=MAX_AGE)
        mask=np.zeros(eligible.shape,bool)
        mask[y[ok],x[ok]]=True
        frame[y[ok],x[ok]]=self.color[iy[ok],ix[ok]]
        return mask


def main():
    cv2.setNumThreads(2)
    points,ground=screen_surface()
    xy=points[:,:,:2]
    # Same approximate 1.92 x 4.70 m body used by the original chase prototype.
    body=ground&(np.abs(xy[:,:,0])<=.96)&(np.abs(xy[:,:,1])<=2.35)
    contours=cv2.findContours(body.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    roi=ground&(xy[:,:,1]>=4)&(xy[:,:,1]<=18)&(np.abs(xy[:,:,0])<=10)
    history=RoadHistory()
    header=road.label_canvas(1280,40,[(12,5,"현재 6대 + 이전에 관측한 노면",20,(239,242,242)),
                                      (652,5,"청록 · 과거 영상으로 채운 곳",20,(239,242,242))])
    footer=road.label_canvas(1280,40,[(12,7,"흰 윤곽 · 자차 추정 범위",16,(227,234,235)),
                                      (652,7,"회색 · 현재 영상     검정 · 관측 없음",16,(227,234,235))])
    proc=writer(ROOT/"hw4_causal_road_history_5s.mp4","1280x440")
    totals=np.zeros(2,int)
    try:
        for i,(seq,live,count,_) in enumerate(live_frames(points)):
            pos,rot=road.POSES[seq]
            world=xy@rot.T+pos
            output=live.copy()
            missing=ground&(count==0)&~body
            fill=history.fill(output,world,missing,seq)
            assert np.array_equal(output[~fill],live[~fill]) and not (fill&~missing).any()
            if i==0:assert not fill.any()
            totals+=[(missing&roi).sum(),(fill&roi).sum()]
            gray=cv2.cvtColor(live,cv2.COLOR_BGR2GRAY)
            status=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
            status[fill]=(166,215,55)
            for panel in (output,status):
                cv2.drawContours(panel,contours,-1,(224,229,229),1,cv2.LINE_AA)
            display=np.vstack((header,np.hstack((output,status)),footer))
            proc.stdin.write(display.tobytes())
            if i==45:
                assert cv2.imwrite(str(road.DST/"causal_road_history_mid.jpg"),display)
                print("midpoint ROI missing / filled",int((missing&roi).sum()),int((fill&roi).sum()))
            if i%3==0:history.observe(seq)
    finally:
        proc.stdin.close()
        if proc.wait():raise RuntimeError("encoding failed")
    print("all frames ROI missing / filled",totals.tolist())


if __name__=="__main__":
    main()
