"""Use the published dashsplat HW4 Model 3 table as a soft Model Y reference."""
import json
import numpy as np
from scipy.optimize import least_squares
from calibrate_hw4_road import OUT, PARAMS, SPLIT, basis, epipolar, project, read_inputs, trajectory

SOURCE = "https://github.com/R44VC0RP/dashsplat/blob/56c652ff96df4667009f3e7e2bb30985e1963c2f/pipeline/calib/REPORT.md"
# Sensor (not masked) FOVs, rear-axle FLU position, left/up angles and optical roll.
TABLE = {
    "front": (46.2,29.6,1.721,.038,1.302,-.38,.01,-.38),
    "back": (180.3,113.6,-.977,.052,.836,179.24,-33.32,-1.03),
    "left_pillar": (83,52.3,.944,.697,1.260,70.32,-4.13,.14),
    "right_pillar": (83.6,52.7,.948,-.709,1.263,-68.76,-4.4,-.23),
    "left_repeater": (83.3,52.5,2.389,.911,.733,142.84,-4.81,.35),
    "right_repeater": (83.2,52.5,2.402,-.898,.725,-141.83,-3.11,.43),
}
CENTER = np.array([319.5,207.5])
AXLE_FROM_CENTER = -1.44


def initial(cam):
    hf,vf,forward,left,h,yaw,pitch,roll = TABLE[cam]
    # Re-express the two symmetric edge bearings in our one-term division model.
    rx,ry=320.,208.
    bx,by=np.array([rx,ry])/np.tan(np.deg2rad([hf,vf])/2)
    f=(rx**2*by-ry**2*bx)/(rx**2-ry**2)
    k=f*(f-bx)/rx**2
    return np.array([f,-yaw,-pitch,roll,h,k,-left,forward+AXLE_FROM_CENTER])


def motion(obs, path, xy):
    first,pos,a=path
    i,j=obs[:,:2].astype(int).T-first
    delta=pos[i]-pos[j]
    ca,sa=np.cos(a[j]),np.sin(a[j])
    dx=ca*delta[:,0]-sa*delta[:,1]
    dy=sa*delta[:,0]+ca*delta[:,1]
    c,s=np.cos(a[i]-a[j]),np.sin(a[i]-a[j])
    x,y=xy
    return np.column_stack((dx+(c-1)*x+s*y,dy-s*x+(c-1)*y,c,s))


def rays(model, uv):
    p=np.asarray(model)
    raw=(uv-CENTER)/p[0]
    return np.concatenate((raw,(1-p[5]*np.sum(raw**2,axis=-1))[...,None]),axis=-1) @ basis(*p[1:4])


def ground(model,uv):
    ray=rays(model,uv)
    distance=-model[4]/ray[...,2:3]
    return np.where(distance>0,model[6:8]+ray[...,:2]*distance,np.nan)


def fit(cam,path):
    p0=initial(cam)
    prev=json.loads((OUT/"road_camera_fit.json").read_text())["cameras"][cam]
    pprev=np.r_[[prev["model"][key] for key in PARAMS],prev["fixed_xy_m"]]
    allroad=np.load(OUT/f"{cam}_tracks.npz")["tracks"]
    road=allroad[allroad[:,1]<SPLIT]
    scene=np.load(OUT/f"{cam}_background.npz")["tracks"]
    rng=np.random.default_rng(34)
    road=road[rng.choice(len(road),min(3000,len(road)),replace=False)]
    scene=scene[rng.choice(len(scene),min(4000,len(scene)),replace=False)]
    # Normalize prior residuals; the two bodies can have different ride heights and mounts.
    sigma=np.array([p0[0]*.07,2.,2.,2.,.10,.075,.15,.35])
    def residual(p):
        pred=project(p[:6],road[:,2:4],motion(road,path,p[6:]),CENTER)
        epi=epipolar(p[:6],scene,motion(scene,path,p[6:]),CENTER)
        return np.r_[(pred-road[:,4:]).ravel(),epi*1.5,np.tile((p-p0)/sigma,150)]
    lower,upper=p0-4*sigma,p0+4*sigma
    lower[5]=max(0,lower[5])
    result=least_squares(residual,np.clip(p0,lower+1e-6,upper-1e-6),bounds=(lower,upper),
                         loss="cauchy",f_scale=2.,x_scale="jac")
    if not result.success:
        raise RuntimeError((cam,result.message))
    pv=result.x
    sample=allroad[(allroad[:,0]>=SPLIT)&(allroad[:,1]-allroad[:,0]==18)]
    stats={}
    for name,model in [("previous",pprev),("public_prior",p0),("refit",pv)]:
        delta=project(model[:6],sample[:,2:4],motion(sample,path,model[6:]),CENTER)-sample[:,4:]
        stats[name]=np.percentile(np.linalg.norm(delta,axis=1),[50,90]).tolist()
    return {"prior":p0.tolist(),"model":pv.tolist(),"previous":pprev.tolist(),"half_second_median_p90_px":stats}


if __name__=="__main__":
    path=trajectory(read_inputs()[0],1)
    doc={"source":SOURCE,"public_vehicle":"Model 3 HW4","target_vehicle":"Model Y HW4",
         "source_table_columns":"horizontal FOV, vertical FOV, forward, left, up, yaw left, pitch up, roll",
         "source_table":TABLE,"assumed_rear_axle_y_m":AXLE_FROM_CENTER,
         "parameters":PARAMS+["x_right_m","y_forward_m"],"size":[640,416],"center":CENTER.tolist(),
         "fit_shared_seq":[120,371],"test_shared_seq":[372,551],"cameras":{}}
    for cam in TABLE:
        doc["cameras"][cam]=fit(cam,path)
        print(cam,doc["cameras"][cam]["half_second_median_p90_px"],flush=True)
    (OUT/"public_refit.json").write_text(json.dumps(doc,indent=2)+"\n")
