"""Ground contacts marked on synchronized 640 x 416 pickup views, clip_00."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from pickup_track import pose, project
from refit_hw4_public import ground


# Near-side front and rear tire contact patches. Omit clipped or ambiguous wheels.
FRAMES = tuple(range(404,428,2))
HELD_OUT = (406,414,422)
CONTACTS = {
    'left_pillar': dict(zip(FRAMES, [
        [(277,378),(529,287)],[(216,383),(504,294)],[(151,388),(482,302)],
        [(93,387),(457,307)],[(26,387),(425,314)],[None,(386,322)],
        [None,(347,329)],[None,(303,334)],[None,(254,341)],
        [None,(201,345)],[None,(148,348)],[None,(95,350)]])),
    'left_repeater': dict(zip(FRAMES, [
        [(570,348),None],[(500,338),None],[(451,325),None],
        [(405,317),None],[(366,307),None],[(330,294),None],
        [(303,286),None],[(280,277),None],[(262,271),(597,325)],
        [(247,264),(546,317)],[(231,257),(496,307)],[(218,252),(451,300)]]))}


def observations(cam,seq,params):
    for sign,uv in zip((1,-1),CONTACTS[cam].get(seq,())):
        if uv is not None:
            yield np.array([-params[5]/2,sign*params[6]/2]),np.array(uv)


def fit_contacts(params,models):
    samples=[]
    for seq in FRAMES:
        if seq in HELD_OUT: continue
        for cam in CONTACTS:
            model=models[cam]
            for offset,uv in observations(cam,seq,params):
                samples.append((seq,model,offset,uv,ground(model,uv)))
    def residual(delta):
        trial=params.copy()
        trial[:3]+=delta
        terms=[delta/[.15,.15,2.]]
        for seq,model,offset,uv,measured in samples:
            center,orient=pose(trial,seq)
            point=center+offset@orient
            # Balance image error and ground error across near and distant tires.
            terms.extend(((point-measured)/.040,(project(model,np.r_[point,0])[0]-uv)/5))
        return np.concatenate(terms)
    return least_squares(residual,np.zeros(3),loss='soft_l1',f_scale=3).x


def local_params(params,delta,seq):
    # Ease back to the original trajectory outside the remeasured handoff.
    weight=np.clip(min((seq-392)/12,(438-seq)/12),0,1)
    result=params.copy()
    result[:3]+=weight**2*(3-2*weight)*delta
    return result


def contact_centers(seq,params,models):
    _,orient=pose(params,seq)
    return {cam:np.mean([ground(models[cam],uv)-offset@orient
                         for offset,uv in observations(cam,seq,params)],axis=0)
            for cam in CONTACTS}


def draw_contacts(image,cam,seq,params,model):
    center,orient=pose(params,seq)
    for offset,uv in observations(cam,seq,params):
        predicted=project(model,np.r_[center+offset@orient,0])[0]
        cv2.circle(image,np.rint(predicted).astype(int),6,(67,217,248),1,cv2.LINE_AA)
        cv2.drawMarker(image,uv,(255,255,255),cv2.MARKER_CROSS,7,1,cv2.LINE_AA)


def contact_checks(params,delta,models):
    checks=[]
    for seq in FRAMES:
        row={'seq':seq,'held_out':seq in HELD_OUT}
        for label,trial in [('before',params),('after',local_params(params,delta,seq))]:
            centers=contact_centers(seq,trial,models)
            row[label+'_m']=float(np.linalg.norm(centers['left_pillar']-centers['left_repeater']))
            center,orient=pose(trial,seq)
            residuals={}
            for cam in CONTACTS:
                errors=[]
                for offset,uv in observations(cam,seq,trial):
                    predicted=project(models[cam],np.r_[center+offset@orient,0])[0]
                    errors.append(float(np.linalg.norm(predicted-uv)))
                residuals[cam]=errors
            row[label+'_px']=residuals
        checks.append(row)
    return checks
