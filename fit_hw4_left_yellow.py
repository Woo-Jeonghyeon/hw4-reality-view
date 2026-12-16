"""Match the vehicle-side median stripe across the two left cameras by road station."""
import json

import cv2
import numpy as np

from check_hw4_road_pixels import DST, photo, label_canvas
from pickup_track import CAMERAS, POSES
from refit_hw4_public import ground
from render_hw4_road_pass import AX, OUT

PILLAR = "left_pillar"
REPEATER = "left_repeater"
PILLAR_MODEL = np.array(json.loads((OUT/"side_road_projection.json").read_text())[PILLAR]["model"])
PRIOR = CAMERAS[REPEATER]
OUTPUT = DST/"left_yellow_alignment.json"


def centers(cam, seq):
    im = cv2.resize(photo(cam,seq),(640,416),interpolation=cv2.INTER_AREA)
    mask = cv2.inRange(cv2.cvtColor(im,cv2.COLOR_BGR2HSV),(10,55,90),(40,255,255))
    # Both edges must be visible. The nearer stripe enters at lower right
    # on the pillar; the broad line across its middle is on the OTHER side.
    columns = range(598,626,2) if cam==PILLAR else range(124,279,10)
    points = []
    for u in columns:
        rows = np.flatnonzero(mask[:,u])
        runs = np.split(rows,np.flatnonzero(np.diff(rows)>1)+1)
        lower = 366 if cam==PILLAR else 240
        candidates = [r for r in runs if 4<=len(r)<=40 and r[0]>=lower and r[-1]<414]
        if candidates:
            points.append([u,np.mean(candidates[-1])])
    return np.asarray(points).reshape(-1,2)


def road_coords(model,seq,uv):
    pos,rot = POSES[seq]
    return (ground(model,uv)@rot.T+pos)@AX.T


def dataset(start,end):
    reference = []
    repeats = []
    for seq in range(start,end+1,2):
        p = centers(PILLAR,seq)
        if len(p)>=3:
            reference.append(np.median(road_coords(PILLAR_MODEL,seq,p),axis=0))
        if seq>=458:
            uv = centers(REPEATER,seq)
            if len(uv)>=6:
                repeats.append((seq,uv))
    reference = np.array(sorted(reference,key=lambda p:p[0]))
    # Keep identical observations before/after fitting and avoid extrapolating
    # either end of the pillar reference.
    result = []
    for seq,uv in repeats:
        station = road_coords(PRIOR,seq,uv)[:,0]
        use = (station>reference[0,0]+1)&(station<reference[-1,0]-1)
        if np.any(use):
            result.append((seq,uv[use]))
    return reference,result


def measurements(data):
    ref,rows = data
    coords = np.vstack([road_coords(PRIOR,seq,uv) for seq,uv in rows])
    if np.any((coords[:,0]<ref[0,0])|(coords[:,0]>ref[-1,0])):
        raise ValueError("outside pillar reference")
    return coords,coords[:,1]-np.interp(coords[:,0],ref[:,0],ref[:,1])


def main():
    train = dataset(444,492)
    test = dataset(494,550)
    # A single longitudinal stripe constrains lateral separation. Keep
    # camera rays and along-road position fixed and fit just that offset.
    offset = -float(np.median(measurements(train)[1]))
    nose = json.loads((OUT/"road_metrics.json").read_text())["raised_median_m"]
    report = dict(prior=PRIOR.tolist(),pillar=PILLAR_MODEL.tolist(),
                  units="lateral separation in estimated road-plane metres",
                  lateral_offset_m=offset,fade_station_m=[nose,nose+3])
    for name,data in (("train",train),("test",test)):
        coords,old = measurements(data)
        new = old + offset*np.clip((coords[:,0]-nose)/3,0,1)
        report[name] = dict(pillar_stations=len(data[0]),repeater_frames=[s for s,_ in data[1]],
                            samples=len(old),median_before_after_m=[np.median(abs(a)) for a in (old,new)],
                            p90_before_after_m=[np.percentile(abs(a),90) for a in (old,new)])
    OUTPUT.write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
    seq = test[1][len(test[1])//2][0]
    panels = []
    for cam in (PILLAR,REPEATER):
        im = cv2.resize(photo(cam,seq),(640,416),interpolation=cv2.INTER_AREA)
        for uv in centers(cam,seq):
            cv2.circle(im,tuple(np.rint(uv).astype(int)),2,(255,50,255),-1,cv2.LINE_AA)
        panels.append(im)
    header = label_canvas(1280,44,[(12,6,"왼쪽 필러 · 오른쪽 아래 모서리",21,(240,242,242)),
                                   (652,6,"왼쪽 리피터 · 차량 쪽 노란 선",21,(240,242,242))])
    # Enlarge the actual pillar observation at the edge of the sensor.
    corner = cv2.resize(panels[0][367:416,566:640],(185,122))
    panels[0][34:156,12:197] = corner
    cv2.rectangle(panels[0],(566,367),(638,414),(255,50,255),1)
    chart = label_canvas(1280,238,[(12,5,"검증 구간 · 같은 도로 위치의 노란 선 중심",20,(240,242,242)),
        (565,8,"필러 기준",17,(235,240,240)),(750,8,"리피터 보정 전",17,(255,186,70)),
        (960,8,"리피터 보정 후",17,(85,224,210))])
    coords,old = measurements(test)
    x0,x1=coords[:,0].min(),coords[:,0].max()
    x=95+((coords[:,0]-x0)/(x1-x0)*1110).astype(int)
    for value in (0.,.3,.6):
        y=int(172-150*value)
        cv2.line(chart,(90,y),(1210,y),(120,130,135),1)
        cv2.putText(chart,f"{value:.1f} m",(14,y+5),0,.55,(220,225,225),1,cv2.LINE_AA)
    for residual,color in [(old,(70,186,255)),(old+offset,(210,224,85))]:
        for px,err in zip(x,residual):
            cv2.circle(chart,(px,int(172-150*err)),2,color,-1)
    for station in np.arange(np.ceil(x0/5)*5,x1,5):
        px=int(95+(station-x0)/(x1-x0)*1110)
        cv2.putText(chart,f"{station:.0f} m",(px-15,223),0,.52,(220,225,225),1,cv2.LINE_AA)
    cv2.imwrite(str(DST/"left_yellow_observations.jpg"),np.vstack([header,np.hstack(panels),chart]))


if __name__=="__main__":
    main()
