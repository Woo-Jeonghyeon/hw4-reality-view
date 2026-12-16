"""Combine two observed road footprints using their accumulated opacities."""
import argparse
import json

from hw4_marking_preservation import OUTPUT as NARROW, PREVIOUS, SOURCE, TimeChecks, scaled
from hw4_final_calibration_gs import FinalDrive, render
from gaussian_view import Renderer, HEIGHT, WIDTH
import cv2
import moderngl
import numpy as np

OUTPUT=SOURCE.with_name(SOURCE.name+"_lane_fragments")
BACKGROUND=np.array([14,16,19],dtype=np.float32)


def correct(narrow,a,wide,b):
    # Restore colour weight lost to the clear colour. The broader, observed
    # footprint bounds the correction. A weak narrow sample borrows the
    # broad footprint's measured colour rather than amplifying quantization.
    aa=a.astype("f")/255
    bb=b.astype("f")/255
    missing=np.maximum(bb-aa,0)
    trust=np.clip((aa-.03)/.25,0,1)
    own=(narrow.astype("f")-BACKGROUND)/np.maximum(aa,.04)[:,:,None]
    other=(wide.astype("f")-BACKGROUND)/np.maximum(bb,.04)[:,:,None]
    add=other+(own-other)*trust[:,:,None]
    corrected=np.clip(narrow+missing[:,:,None]*add,0,255).astype("float32")
    # Positive local contrast only on reconstructed road near the coverage
    # change; dark residuals would sharpen the same troughs we just removed.
    light=cv2.cvtColor(corrected,cv2.COLOR_RGB2GRAY)
    peak=np.maximum(light-cv2.GaussianBlur(light,(0,0),6),0)
    area=cv2.dilate((missing>.025).astype("f"),np.ones((29,29),np.uint8))
    area=cv2.GaussianBlur(area,(0,0),3)*bb
    boost=area*np.minimum(22,.9*peak)*np.clip((light-60)/40,0,1)
    return np.clip(corrected+boost[:,:,None],0,255).round().astype("uint8")


def dark_dips(bgr):
    light=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    closed=cv2.morphologyEx(light,cv2.MORPH_CLOSE,np.ones((7,1),np.uint8))
    return cv2.subtract(closed,light)


class FragmentChecks:
    def __init__(self):
        self.rows=[]

    def combine(self,i,narrow,a,wide,b):
        out=correct(narrow,a,wide,b)
        roi=np.s_[166:227,340:394]
        def reduce(im):
            return cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA)
        before=dark_dips(reduce(narrow[:,:,::-1]))[roi]>12
        after=dark_dips(reduce(out[:,:,::-1]))[roi]>12
        self.rows.append([i,int(before.sum()),int(after.sum()),
                          int((before & (reduce(a)[roi]<224)).sum())])
        return out


def main(preview):
    OUTPUT.mkdir(exist_ok=True)
    drive=FinalDrive(2)
    try:
        with np.load(SOURCE/"model.npz") as saved:
            orig,keys,counts=(saved[k] for k in ("gaussians","frames","prefix_sizes"))
        layers=[]
        for path in (NARROW,PREVIOUS):
            with np.load(path/"longitudinal_scales.npz") as saved:
                layers.append(scaled(orig,saved["indices"],saved["gain"],keys,counts,drive))
        del orig
        fragments=FragmentChecks()
        if preview:
            r=Renderer()
            r.fb.release()
            r.fb=r.ctx.simple_framebuffer((WIDTH,HEIGHT),components=4)
            r.ctx.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA,
                              moderngl.ONE,moderngl.ONE_MINUS_SRC_ALPHA)
            for second in (7,17):
                i=second*18
                s=drive.ids[::2][i]
                eye,aim,_,_=drive.chase(s)
                n=counts[np.searchsorted(keys,s,side="right")-1]
                images=[]
                for g in layers:
                    rgb=r.draw(g[:n],eye,aim,737,background=(.055,.063,.075))
                    alpha=np.frombuffer(r.fb.read(components=4,alignment=1),np.uint8).reshape(HEIGHT,WIDTH,4)[::-1,:,3]
                    images.extend([rgb,alpha])
                fragments.combine(i,*images)
            print(fragments.rows)
            return
        checks=TimeChecks()
        render(drive,4,road_model=(*layers,keys,counts),dest=OUTPUT,measure=checks.frame,
               comparison="coverage",combine=fragments.combine)
        checks.save(OUTPUT)
        (OUTPUT/"dark_fragments.json").write_text(json.dumps(dict(roi=[340,166,394,227],
              fields=["frame","dark_before","dark_after","dark_before_alpha_lt_224"],rows=fragments.rows)))
    finally:
        drive.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preview",action="store_true")
    main(parser.parse_args().preview)
