"""Replay YOLO26m on the rear camera and YOLO26n on the other five views."""
from hw4_detection_audit import ROOT, D, CAMS, timeline, detections, SHA, json, gzip, cv2
from hw4_live_vehicles import Replay, CALIBRATION
from export_hw4_viewer_objects import recording_key
import hashlib

S=ROOT/'.orbit-review/vehicle_stability'
def build():
    S.mkdir(exist_ok=True,parents=True)
    seqs=timeline()
    original=detections('cached')
    alt=detections('m')
    replay=Replay(None,joint_centers=True)
    assert replay.frames==seqs
    frames=[]; associations=[]
    temp=S/'hybrid.tmp'
    try:
        with gzip.open(temp,'wt',encoding='utf8',compresslevel=2) as out:
            out.write(json.dumps(dict(weights={c:SHA['m' if c=='back' else 'n'] for c in CAMS}))+'\n')
            for k,seq in enumerate(seqs):
                masks={**original[k],'back':alt[k]['back']}
                packet=replay.step(k,masks)
                assert packet['seq']==seq
                out.write(json.dumps([seq,masks],separators=(',',':'))+'\n')
                objects=[{name:o[name] for name in ['id','cls','dims','pose','body']} for o in packet['objects']]
                frames.append(objects)
                associations.append(packet['image_tracks'])
                if k%60==0:print(k,len(objects),len(masks['back']),flush=True)
    finally:
        for r in replay.streams.values():r.cap.release()
    rig=hashlib.sha256(CALIBRATION.read_bytes()).hexdigest()
    result=dict(seq=seqs,frames=frames,track_key=recording_key(frames),rig_sha256=rig,image_tracks=associations)
    with gzip.open(S/'tracks.part','wt',compresslevel=3) as out:
        json.dump(result,out,allow_nan=False,separators=(',',':'))
    temp.replace(S/'hybrid.gz')
    (S/'tracks.part').replace(S/'tracks.gz')
    print('hybrid',len(frames),sum(map(len,frames)))
if __name__=='__main__':
    cv2.setNumThreads(2)
    build()
