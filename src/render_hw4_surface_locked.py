"""Render the same HW4 chase view with source-locked history on static surfaces."""
import json
import cv2
import numpy as np

from refine_hw4_history_seams import CAMERAS, extra_objects, rear_rim_fix
from render_hw4_registered_history import ROOT, SEQS, history_inputs, road, screen_surface, writer
from render_hw4_full_overlap import live_frames
from pickup_track import CAMERAS as MOUNTS
from hw4_left_history_patch import REGION, left_patch, native_pillar_frames

DEST = ROOT / "hw4_surface_locked_5s.mp4"
EYE, VIEW = road.camera(len(SEQS) - 1)
FOCAL = 737 * 640 / 1152


def screen(xyz):
    q = (xyz - EYE) @ VIEW.T
    return np.array([319.5, 179.5]) + q[..., :2] / q[..., 2:] * [FOCAL, -FOCAL]


def sample_pixels(image, uv):
    n = len(uv)
    grid = np.zeros(((n + 255) // 256 * 256, 2), np.float32)
    grid[:n] = (uv + .5) * 1.5 - .5
    return cv2.remap(image, grid.reshape(-1, 256, 2), None, cv2.INTER_LINEAR).reshape(-1, 3)[:n]


def history_rgb(seq, xyz, poses, sources):
    # Scores depend on where a world point appeared in a source image.
    # Keep the same recording as the ego vehicle moves over that point.
    pos, rot = poses[seq]
    world = xyz[:, :2] @ rot.T + pos
    best = np.full(len(xyz), np.inf)
    dst = np.zeros((len(xyz), 3), np.uint8)
    for cam, model in CAMERAS:
        for key in range(192, seq, 12):
            if (cam, key) not in sources:
                continue
            p, r = poses[key]
            local = np.column_stack(((world-p) @ r, xyz[:, 2]))
            uv, z = road.project(model, local)
            u, v = uv.T
            margin = np.minimum.reduce([u, 639-u, v, 415-v])
            valid = (margin > 3) & (z > .6) & ~extra_objects(cam, key, u, v)
            # Prefer texture photographed with good detail, away from the
            # lens edge. The score never compares the RGB of adjacent pixels.
            score = abs(np.log(np.maximum(z, 1) / 12)) + 24 / np.maximum(margin, 1)
            score += .16 * (cam == "left_pillar")
            use = np.flatnonzero(valid & (score < best))
            if not len(use):
                continue
            colors = sample_pixels(sources[cam, key], uv[use])
            # An object projected onto the road moves between exposures.
            # Prefer a source confirmed by the next available earlier frame.
            if key+6 < seq and (cam,key+6) in sources:
                pp,rr = poses[key+6]
                coords = np.column_stack(((world[use]-pp) @ rr,xyz[use,2]))
                link,depth = road.project(model,coords)
                lu,lv = link.T
                eligible = (depth>.6) & (lu>3) & (lu<636) & (lv>3) & (lv<412)
                eligible &= ~extra_objects(cam,key+6,lu,lv)
                neighbor = sample_pixels(sources[cam,key+6],link)
                residual = abs(colors.astype("int16")-neighbor).mean(axis=1)
                score[use] += np.where(eligible,np.minimum(residual,55)*.065,3.)
            else:
                score[use] += 3.
            take = score[use] < best[use]
            dst[use[take]] = colors[take]
            best[use[take]] = score[use[take]]
    return dst, np.isfinite(best)


def luma(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype("f")


def transport(points, old, seq):
    p, r = road.POSES[seq]
    po, ro = road.POSES[old]
    local = ((points[:, :, :2] @ r.T + p) - po) @ ro
    return screen(np.dstack((local, points[:, :, 2]))).astype("f")


def diagnostic(image):
    v = image.copy()
    p = screen(np.array([[0,-2.35,0], [0,2.35,0], [0,0,0], [-.15,0,0]]))
    rear, front, center, trial = np.rint(p).astype(int)
    cv2.line(v, rear, front, (230,210,80), 1, cv2.LINE_AA)
    cv2.drawMarker(v, center, (250,230,80), cv2.MARKER_CROSS, 11, 1)
    cv2.circle(v, trial, 3, (80,160,255), 1, cv2.LINE_AA)
    for y in range(240,350,8):
        cv2.line(v,(320,y),(320,y+3),(180,180,180),1)
    caption = road.label_canvas(640,58,[(10,3,"청록 십자 · 추정 차체 중심 (304, 278)     점선 · 화면 중앙",16,(230,236,235)),
                                          (10,30,"주황 원 · 왼쪽으로 15 cm 옮겼을 때의 비교 위치",16,(239,189,128))])
    return np.vstack((v,caption))


def run():
    cv2.setNumThreads(2)
    points, ground = screen_surface()
    poses, sources = history_inputs()
    patch_sources = {**sources, **native_pillar_frames(int(SEQS[-1]))}
    body = ground & (abs(points[:,:,0]) <= .96) & (abs(points[:,:,1]) <= 2.35)
    outline = np.rint(screen(np.array([[-.96,-2.35,0],[-.96,2.35,0],[.96,2.35,0],[.96,-2.35,0]]))).astype(int)
    rim = rear_rim_fix(points)
    old_movie = cv2.VideoCapture(str(ROOT / "hw4_refined_seams_5s.mp4"))
    video = writer(DEST, "640x360")
    metrics = []; samples = {}; last = None
    try:
        for i,(seq,live,count,_) in enumerate(live_frames(points)):
            ok, old = old_movie.read()
            if not ok:
                raise EOFError(i)
            out = live.copy()
            rim(seq, out, np.zeros_like(out))
            missing = (count == 0) & ~body
            rgb, valid = history_rgb(seq, points[missing], poses, sources)
            out[missing] = rgb
            history = np.zeros_like(missing)
            history[missing] = valid
            patch, support = left_patch(seq,points[REGION],live[REGION],count[REGION]>0,poses,patch_sources,old[REGION])
            # Use the skyline/traffic consensus only in the diagonal left gap.
            # The central road keeps the same world-space exposure selection.
            yy,xx = np.indices(support.shape)
            take = support & missing[REGION] & (xx+55 < 168+.50*yy) & (yy<209)
            out[REGION][take] = patch[take]
            history[REGION] |= take
            if last is not None:
                grid = transport(points,last[0],seq)
                prior = cv2.remap(last[3],grid,None,cv2.INTER_LINEAR)
                good = cv2.remap(last[4].astype("f"),grid,None,cv2.INTER_LINEAR)>.999
                use = history & ground & good
                delta = out[use].astype("f") - prior[use]
                # Limit abrupt innovations only for previously observed static
                # ground, retaining the original sample for small innovations.
                strength = np.minimum(1,7/np.maximum(1,np.max(abs(delta),axis=1)))
                out[use] = np.rint(prior[use]+delta*strength[:,None]).astype("uint8")
            out[body] = (36,36,36)
            cv2.polylines(out,[outline], True,(203,210,211),1,cv2.LINE_AA)
            video.stdin.write(out.tobytes())
            # Compare innovations on the same historical road pixels after
            # compensating translation and yaw with telemetry.
            mask = cv2.erode((history & ground & (points[:,:,1] < 26)).astype('uint8'),np.ones((5,5),np.uint8))
            if last:
                os, om, a, b, _ = last
                grid = transport(points, os, seq)
                use = (mask > 0) & (cv2.remap(om, grid,None,cv2.INTER_NEAREST)>0)
                if use.sum():
                    row = [int(use.sum())]
                    for prev, cur in ((a,old),(b,out)):
                        delta = abs(luma(cur) - cv2.remap(luma(prev),grid,None,cv2.INTER_LINEAR))
                        row.extend(np.percentile(delta[use],[50,95,99]).tolist())
                    metrics.append(row)
            last = seq, mask, old, out, history & ground
            if i in (31,89):
                samples[i] = (live.copy(),old.copy(),out.copy())
            if i % 30 == 0:
                print(i, "missing", missing.sum(), "observed history", valid.sum(),flush=True)
    finally:
        old_movie.release(); video.stdin.close()
        if video.wait():
            raise RuntimeError("video encoder failed")
    result = {}
    for i, rect in [(31,(89,2,252,240)),(89,(243,43,360,183))]:
        x,y,r,b = rect
        tiles = []
        for title,im in zip(("Current cameras", "Previous render", "Revised render"),samples[i]):
            tile = cv2.resize(im[y:b,x:r],(2*(r-x),2*(b-y)),interpolation=cv2.INTER_NEAREST)
            header = np.full((32,tile.shape[1],3),32,np.uint8)
            cv2.putText(header,title,(6,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(230,230,230),1,cv2.LINE_AA)
            tiles.append(np.vstack([header,tile]))
        cv2.imwrite(str(road.DST / f"surface_check_{i}.png"),np.hstack(tiles))
    cv2.imwrite(str(road.DST/"surface_ego.png"),diagnostic(samples[89][-1]))
    result["median_pair_quantiles_old_new"] = np.median(np.array(metrics),axis=0).tolist()
    result["worst_pair_p95_old_new"] = np.max(np.array(metrics)[:,[2,5]],axis=0).tolist()
    result["pairs"] = len(metrics)
    result["origin_pixel"] = screen(np.zeros(3)).tolist()
    result["pair_mount_midpoints_m"] = {part:float((MOUNTS["left_"+part][6]+MOUNTS["right_"+part][6])/2) for part in ("pillar","repeater")}
    (road.DST/"surface_check.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__ == "__main__":
    run()
