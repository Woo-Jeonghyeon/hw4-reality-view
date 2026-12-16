"""A local road-texture registration measured from past front and current pillar paint."""
from collections import deque
import numpy as np
from gs_drive_inputs import cv2
from validate_hw4_next20_markings import yellow_comparison
from validate_hw4_next20_yellow import Reader, detect, history_curves
from render_hw4_surface_locked import screen
from hw4_photo_road import FinalDrive


def displacement(source_xy, fit):
    # First two coefficients give the lateral displacement vs forward station;
    # the support follows the observed stripe and tapers away from its neighbourhood.
    slope, intercept, line_slope, line_x, start, end = fit
    x, y = source_xy.T
    across = np.abs(x - (line_slope*y + line_x))
    weight = np.clip((3-across)/1.8, 0, 1)*np.clip((y-start+3)/3, 0, 1)*np.clip((end+3-y)/3, 0, 1)
    return np.clip(slope*np.clip(y,start,end)+intercept, -1.35, 1.35)*weight


def screen_gap(front, pillar):
    proj = [screen(np.c_[p, np.zeros(len(p))]) for p in (front,pillar)]
    ok = np.logical_and.reduce([((p >= [1,1]) & (p <= [638,358])).all(axis=1) for p in proj])
    if ok.sum()<3:
        return None
    return float(np.median(np.linalg.norm(proj[0][ok]-proj[1][ok],axis=1)))


def measure(d):
    cams = {c:Reader(c,d.index[c]) for c in ('front','left_pillar')}
    poses = {s:(d.pos[s-d.first],d.world_axes(s)[:2,:2]) for s in d.ids}
    history, recent = deque(), deque()
    fits, tests, diagnostic = {}, [], {}
    try:
        for s in d.ids[::2]:
            while history and s-history[0][0]>100:
                history.popleft()
            while recent and s-recent[0][0]>18:
                recent.popleft()
            origin,rot=poses[s]
            key = (s-d.ids[0])%d.step==0
            side = cams['left_pillar'].read(s)
            if history:
                hist,age=history_curves(history,s,poses)
                match, identity=yellow_comparison(detect(side,'left_pillar'),hist,age)
                if match:
                    _,_,fp,sp=match
                    slope,intercept=np.polyfit(sp[:,1],fp[:,0]-sp[:,0],1)
                    line=np.polyfit(sp[:,1],sp[:,0],1)
                    candidate=np.array([slope,intercept,*line, sp[0,1],sp[-1,1]])
                    if abs(slope)<.22 and abs(intercept)<1.35:
                        if key:
                            # Estimate from past neighbouring frames of the same stripe only.
                            prior=[c for t,name,c in recent if name==identity and abs(c[3]-candidate[3])<.65]
                            if prior:
                                fit=np.median(prior,axis=0)
                                fits[s]=fit
                                fixed=sp.copy()
                                fixed[:,0]+=displacement(sp,fit)
                                gaps=[screen_gap(fp,p) for p in (sp,fixed)]
                                if None not in gaps:
                                    tests.append([s,*gaps])
                                if s==624:
                                    diagnostic.update(front=fp,pillar=sp,aligned=fixed)
                        else:
                            recent.append((s,identity,candidate))
            paths=detect(cams['front'].read(s),'front')
            if paths:
                history.append((s,[p@rot.T+origin for p in paths]))
    finally:
        for reader in cams.values():
            reader.cap.release()
    return fits, tests, diagnostic


if __name__ == '__main__':
    import json
    from hw4_photo_road import OUTPUT
    out=OUTPUT.with_name(OUTPUT.name+'_aligned')
    out.mkdir(exist_ok=True)
    d=FinalDrive(2)
    try:
        fits, tests, diag=measure(d)
        (out/'lane_registration.json').write_text(json.dumps(dict(fits={s:v.tolist() for s,v in fits.items()},tests=tests,diagnostic={k:v.tolist() for k,v in diag.items()})))
        print('tested', tests, flush=True)
    finally:
        d.close()
