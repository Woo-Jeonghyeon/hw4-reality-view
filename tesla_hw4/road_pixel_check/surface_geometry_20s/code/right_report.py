"""Save the criteria and counts alongside the one comparison, outside the cache."""
from right_road import *
from clip import FIXED,HERE
from right_warp import corrections
from right_correspondence import matched
from right_eval import refs,stats,NAMES
import hashlib,json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exposure_check(rows,ref):
    """Count each held-out camera section once at its own display time."""
    idx=rows[:,1].astype(int)
    take=rows[:,0]==ref[idx,0]
    if len(np.unique(idx[take]))!=take.sum():
        raise ValueError('Repeated witness in same-exposure score')
    out={}
    for label,kind in enumerate(NAMES):
        a=rows[take & (rows[:,2]==label)]
        s=stats(a)
        if len(a):
            s['within10cm_pct']=round(float(100*np.mean((a[:,5]>=10)&(abs(a[:,6])<=.1))),2)
        out[kind]=s
    return out


def compare_images():
    rows=[]
    for k in range(len(SEQ)):
        before,after=[cv2.imread(str(STUDY/m/f'{k:03}.png')) for m in ['laneFusion','rightRoad']]
        assert before.shape==after.shape==(360,640,3)
        delta=cv2.absdiff(before,after).max(2)
        rows.append([int(delta[:,:320].max()),int((delta[:,320:]>2).sum())])
    p=np.array(rows)
    return dict(n=len(p),left_max=int(p[:,0].max()),right_changed_frames=int((p[:,1]>0).sum()),
                median_changed_right_pixels=float(np.median(p[:,1])))


def save():
    def read(n,base=RDIR):
        return json.loads((base/(n+'.json')).read_text())
    case=FIXED/'joint_fit'
    res={}
    for m in ['laneFusion','rightRoad']:
        res[m]=dict(score=read(m+'_results'),temporal=read(m+'_temporal'),gap_check=read(m+'_gaps'),
              inside_white=read(m+'_white',STUDY),yellow=read(m+'_eval',STUDY))
    pairs=matched()
    assert np.all(pairs[:,0]>pairs[:,1])
    assert np.all((pairs[:,0]%3!=1)&(pairs[:,1]%3!=1))
    data=refs()['ref']
    for mode in ['laneFusion','rightRoad']:
        with np.load(RDIR/(mode+'_scores.npz')) as scores:
            a=scores['paint']
        res[mode]['same_exposure']=exposure_check(a,data)
        res[mode]['around_577']={kind:stats(a[(abs(a[:,0]-173)<=15)&(a[:,2]==i)])
                                 for i,kind in enumerate(NAMES)}
    res['method']={
       'sequence':'20 s, 600 displays at 30 Hz, 640 x 360 per panel. Identical camera and frozen base.',
       'units':'metres on registered ground, source-camera agreement, not surveyed 3D error',
       'baseline':'laneFusion, immediately preceding composite',
       'after':'rightRoad, joint static map plus camera-measured pavement',
       'camera_inputs':'right pillar colour and road labels, earlier front and right-pillar geometry, existing registered pavement',
       'surface':'existing height and tilt. Eligibility and residuals use exposure time. Images are drawn at display time.',
       'registration_exposures':400,'excluded_from_new_layer':200,
       'validation':'Middle frame of each triple is held out of the new right-hand photo updates. The base, poses and existing height map are reused. Development and evaluation use this one drive.',
       'same_exposure':'Only the display at the source exposure for each held-out section. The same physical spot can still be observed by different exposures.',
       'around_577':'Display frames 158 to 188 inclusive, half a second on each side of frame 173. For diagnosis only.',
       'metric':'Bright stripe peak relative to both shoulders >= 10 and centre within 15 cm, counted over projected camera witnesses including misses. Repeated samples of the same paint are correlated.',
       'jumps':'Absolute change > 10 cm of the same visible measured cross section between consecutive outputs. Paired uses detections shared across both versions.',
       'endpoint':'Bright-to-asphalt drop >= 12 within 28 cm of a measured dash end. Only visible paint edges score.',
       'appearance':'Mean absolute channel error vs a nearby road-labelled right-pillar observation. Illumination and occlusion also contribute.',
       'dark':'Dark narrow source strokes below 118 display intensity count as retained. This does not identify the material.',
       'gap_check':'Fraction of independently observed dark or grey intervals between dashes that appear bright. Lower is better.',
       'temporal':'Same ground coordinates in adjacent displays, mean absolute channel difference. Not a processing latency.',
       'limitations':'Offline scene and calibration. No independent route. A false association, incomplete road label, or height error can still affect the edge.'
    }
    res['inputs']={'first':int(SEQ[0]),'last':int(SEQ[-1]),'witness_exposures':int(len(np.unique(data[:,0]))),
                   'sections':len(data),'matched_observation_pairs':len(pairs),
                   'front_supported_exposures':int(np.sum(corrections()[:,8]>0))}
    res['paired']=read('rightRoad_paired')
    res['project_at_measured_height']=read('rightRoad_zcheck')
    res['unchanged_pixels']=compare_images()
    res['mp4_decode_check']=read('movie')
    res['hashes']={p.name:digest(p) for p in [case/'right_road_photos.js',case/'right_lane_20s.mp4',case/'right_lane_577.png',FIXED/'playback_30.js',FIXED.parent/'near_lane.js',FIXED.parent/'joint_fit.html']}
    file=HERE/'right_lane_results.json'
    file.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
    print(file.name,res['unchanged_pixels'],res['inputs'],flush=True)


if __name__=='__main__':save()
