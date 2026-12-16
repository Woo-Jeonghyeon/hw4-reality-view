"""Segment observed HW4 traffic in synchronized 640x416 source cameras.

The raw-head 480x640 ONNX export is yolo26n-seg.onnx from
https://huggingface.co/unileon-robotics/YOLO26-ONNX.
"""
import json
import cv2
import duckdb
import numpy as np
import onnxruntime as ort

from hw4_frame_tracking import ROOT, Reader

CAMS = ('front','left_pillar','left_repeater','right_pillar','right_repeater','back')
VEHICLE_MODEL = ROOT/'models/yolo26n-seg.onnx'
DEST = ROOT/'vehicle_tracks20_contact'
CACHE = DEST/'traffic_masks.json'


def camera_readers():
    rows = duckdb.connect().execute(
        "select camera,frame_seq_no,frame_index from read_parquet(?) where clip_id='clip_00'",
        [str(ROOT/'data/camera_frames.parquet')]).fetchall()
    return {cam:Reader(cam,{s:i for c,s,i in rows if c==cam}) for cam in CAMS}


def detect(net, image, *, confidence=.24):
    padded = cv2.copyMakeBorder(image,32,32,0,0,cv2.BORDER_CONSTANT,value=(114,114,114))
    pred, proto = net.run(None,{'images':cv2.dnn.blobFromImage(padded,1/255.,swapRB=True)})
    rows = pred[0].T
    classes = rows[:,4:84].argmax(axis=1)
    probs = rows[np.arange(len(rows)),classes+4]
    keep = np.isin(classes,[2,3,5,7]) & (probs>confidence)
    rows,probs,classes = rows[keep],probs[keep],classes[keep]
    boxes = rows[:,:4].copy()
    boxes[:,:2] -= boxes[:,2:]/2
    out = []
    for i in cv2.dnn.NMSBoxes(boxes.tolist(),probs.tolist(),confidence,.52):
        x,y,w,h = boxes[i]
        l,t = max(0,int(x)),max(0,int(y)-32)
        r,b = min(640,int(np.ceil(x+w))),min(416,int(np.ceil(y+h))-32)
        if r-l<6 or b-t<5:
            continue
        logits = (rows[i,84:] @ proto[0].reshape(32,-1)).reshape(120,160)
        mask = cv2.resize(logits,(640,480))[t+32:b+32,l:r] > 0
        contours,_ = cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        outline = max(contours,key=cv2.contourArea)
        if cv2.contourArea(outline)<12:
            continue
        poly = cv2.approxPolyDP(outline,.9,True)[:,0] + [l,t]
        out.append(dict(box=[l,t,r,b],cls=int(classes[i]),score=round(float(probs[i]),3),
                        poly=poly.tolist()))
    return out


def segment():
    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads=3
    opts.inter_op_num_threads=1
    net=ort.InferenceSession(str(VEHICLE_MODEL),opts,providers=['CPUExecutionProvider'])
    streams=camera_readers()
    results={}
    try:
        for cam,reader in streams.items():
            # Extra keyframes cover the pre-roll used in the road mosaic.
            seqs=[*range(192,372,6),*range(372,1092,2)]
            results[cam]={seq:detect(net,reader.read(seq)) for seq in seqs}
            print(cam,len(seqs),flush=True)
    finally:
        for reader in streams.values():
            reader.cap.release()
    temp=CACHE.with_suffix('.partial.json')
    temp.write_text(json.dumps(results,separators=(',',':')))
    temp.replace(CACHE)


if __name__=='__main__':
    segment()
