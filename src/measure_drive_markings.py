"""Measure support and image agreement on interleaved, unseen front frames."""
import json
import cv2
import numpy as np
from gs_drive_inputs import Drive, H, W, UV
import moderngl
from compare_drive_gaussians import OUT, session, observed, show, Renderer, WIDTH, HEIGHT, write_csv


def paint(im):
    light=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype("f")
    local=cv2.GaussianBlur(light,(0,0),4)
    b,g,r=im.astype("f").transpose(2,0,1)
    yellow=((r+g)*.5-b>18)&(r>b+9)&(light-local>4)
    white=(light>80)&(light-local>10)&((np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b]))<35)
    return (yellow,white)


def score_scene(name,model):
    drive=Drive(name)
    dest=OUT/name
    saved=np.load(dest/"gaussians.npz")
    full=saved["gaussians"]
    keyframes=saved["frames"]
    size=dict(zip(keyframes,saved["prefix_sizes"]))
    renderer=Renderer()
    renderer.fb.release()
    renderer.fb=renderer.ctx.simple_framebuffer((WIDTH,HEIGHT),components=4)
    renderer.ctx.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA,moderngl.ONE,moderngl.ONE_MINUS_SRC_ALPHA)
    rows=[]
    try:
        for key in keyframes:
            s=int(key)+drive.step//2
            if s>drive.ids[-1]:
                continue
            im=drive.frame(drive.front,s)
            if im is None:
                continue
            view=drive.view(drive.front,s)
            valid,_=observed(model,im)
            roi=valid&(UV[:,:,1]>H*.53)&(UV[:,:,1]<H*.86)&(abs(UV[:,:,0]-W/2)<W*.38)
            paints=paint(im)
            pair=[]
            for points in [full[:size[key]],full]:
                pred=show(renderer,points,view)
                rgba=np.frombuffer(renderer.fb.read(components=4,alignment=1),np.uint8).reshape(HEIGHT,WIDTH,4)[::-1]
                alpha=cv2.resize(rgba[:,:,3],(W,H),interpolation=cv2.INTER_AREA)
                pair.append((pred,alpha>127))
            common=roi&pair[0][1]&pair[1][1]
            row=dict(frame=s,latest_key=int(key),roi_pixels=int(roi.sum()),shared_pixels=int(common.sum()))
            for mode,(pred,support) in zip(("past","full"),pair):
                row[mode+"_supported_pixels"]=int((roi&support).sum())
                row[mode+"_abs_rgb_sum"]=int(np.abs(pred.astype(int)-im)[common].sum())
                for color,ref,guess in zip(("yellow","white"),paints,paint(pred)):
                    # Nearby candidate paint of the same colour, including a
                    # penalty for source marks with no supported reconstruction.
                    ref=ref&roi
                    guess=guess&support&roi
                    dist=cv2.distanceTransform((~guess).astype("uint8"),cv2.DIST_L2,5)
                    row[color+"_candidates"]=int(ref.sum())
                    row[mode+"_"+color+"_within_2px"]=int((ref&(dist<=2)&support).sum())
            rows.append(row)
    finally:
        drive.close()
    write_csv(dest/"marking_checks.csv",rows)
    total={k:sum(r[k] for r in rows) for k in rows[0] if k not in {"frame","latest_key"}}
    score=dict(frames=len(rows),shared_pixels=total["shared_pixels"])
    for mode in ["past","full"]:
        score[mode+"_coverage"]=total[mode+"_supported_pixels"]/max(total["roi_pixels"],1)
        score[mode+"_mae"]=total[mode+"_abs_rgb_sum"]/max(3*total["shared_pixels"],1)
        for c in ["yellow","white"]:
            score[c+"_candidate_pixels"]=total[c+"_candidates"]
            score[mode+"_"+c+"_within_2px"]=total[mode+"_"+c+"_within_2px"]/max(total[c+"_candidates"],1)
    (dest/"marking_scores.json").write_text(json.dumps(score,indent=2))
    print(name,score,flush=True)


if __name__=="__main__":
    import sys
    model=session("yolov8n-seg.onnx")
    for name in sys.argv[1:] or ["hw4_reference","hw4_unseen_segment","pandaset_001"]:
        score_scene(name,model)
