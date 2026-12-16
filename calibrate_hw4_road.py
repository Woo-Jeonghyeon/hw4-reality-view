"""Fit a telemetry-constrained camera model to road tracks in HW4 clip_00.

Run with numpy, scipy, duckdb and opencv-python. Fit before sequence 372,
then evaluate the unchanged fit on the full five-second chase interval.
"""
import json
from pathlib import Path

import cv2
import duckdb
import numpy as np
from scipy.optimize import least_squares

from render_hw4_chase import RIG, ROOT

OUT = ROOT / "calibration"
SIZE = (640, 416)
FIRST, SPLIT, LAST = 120, 372, 551
LAGS = (6, 18)
PARAMS = ["focal_px", "yaw_right_deg", "pitch_down_deg", "roll_deg",
          "height_m", "division_k"]


def read_inputs():
    telemetry = duckdb.sql(f"""select frame_seq_no, vehicle_speed_mps, heading_change_deg
        from read_parquet('{(ROOT/'data/telemetry.parquet').as_posix()}')
        where clip_id='clip_00' order by frame_seq_no""").fetchnumpy()
    mapping = duckdb.sql(f"""select camera, frame_index, frame_seq_no
        from read_parquet('{(ROOT/'data/camera_frames.parquet').as_posix()}')
        where clip_id='clip_00' and frame_seq_no between {FIRST} and {LAST}
        order by frame_index""").fetchall()
    return telemetry, mapping


def trajectory(data, sign):
    t = data["frame_seq_no"]
    assert np.all(np.diff(t) == 1)
    yaw = np.unwrap(np.deg2rad(data["heading_change_deg"].astype(float))) * sign
    v = data["vehicle_speed_mps"].astype(float)
    a = (yaw[1:] + yaw[:-1]) / 2
    step = np.column_stack((np.sin(a), np.cos(a))) * ((v[1:] + v[:-1])/72)[:, None]
    pos = np.vstack((np.zeros(2), np.cumsum(step, axis=0)))
    return t[0], pos, yaw


def roi(cam):
    # Broad road strips with fixed margins for visible bodywork and fisheye edges.
    boxes = {"front": (36, 250, 604, 367), "left_pillar": (65, 232, 570, 346),
             "right_pillar": (68, 232, 577, 346), "left_repeater": (105, 247, 575, 355),
             "right_repeater": (65, 247, 535, 355), "back": (115, 147, 525, 280)}
    return boxes[cam]


def collect(cam, mapping, background=False):
    by_index = {idx: seq for name, idx, seq in mapping if name == cam and (not background or seq < SPLIT)}
    cap = cv2.VideoCapture(str(ROOT / "videos/clip_00" / f"{cam}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(by_index))
    frames = {}
    for idx in range(min(by_index), max(by_index) + 1):
        ok, img = cap.read()
        if not ok:
            raise EOFError((cam, idx))
        if idx in by_index:
            frames[by_index[idx]] = cv2.cvtColor(cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA),
                                                  cv2.COLOR_BGR2GRAY)
    cap.release()
    x0, y0, x1, y1 = (36, 48, 604, 235) if background else roi(cam)
    mask = np.zeros(SIZE[::-1], np.uint8)
    mask[y0:y1, x0:x1] = 255
    obs = []
    for s in range(FIRST, LAST, 8):
        if s not in frames:
            continue
        p = cv2.goodFeaturesToTrack(frames[s], 180, 0.003, 8, mask=mask, blockSize=5)
        if p is None:
            continue
        start = p.copy()
        for lag in range(1, max(LAGS) + 1):
            target = s + lag
            if target not in frames or s < SPLIT <= target:
                break
            args = dict(winSize=(21, 21), maxLevel=3)
            q, ok1, _ = cv2.calcOpticalFlowPyrLK(frames[target-1], frames[target], p, None, **args)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(frames[target], frames[target-1], q, None, **args)
            u, v = q[:, 0].T
            valid = (ok1.ravel().astype(bool) & ok2.ravel().astype(bool)
                     & (np.linalg.norm(p[:, 0]-back[:, 0], axis=1) < .7)
                     & (u > 20) & (u < 620) & (v > y0-25) & (v < min(407, y1+35)))
            start, p = start[valid], q[valid]
            if not len(p):
                break
            if lag in LAGS:
                obs.extend(np.column_stack((np.full(len(p), s), np.full(len(p), target),
                                            start[:, 0], p[:, 0])))
    if not obs:
        raise ValueError(f"No tracks for {cam}")
    return np.asarray(obs, dtype=float)


def motion(obs, path, cam):
    first, positions, angles = path
    i, j = obs[:, :2].astype(int).T - first
    x, y = RIG[cam][:2]
    def origin(k):
        c, s = np.cos(angles[k]), np.sin(angles[k])
        return positions[k] + np.column_stack((c*x+s*y, -s*x+c*y))
    dx, dy = (origin(i)-origin(j)).T
    c, s = np.cos(angles[j]), np.sin(angles[j])
    d = angles[i]-angles[j]
    return np.column_stack((c*dx-s*dy, s*dx+c*dy, np.cos(d), np.sin(d)))


def basis(yaw, pitch, roll):
    a, b, g = np.deg2rad([yaw, pitch, roll])
    right = np.array([np.cos(a), -np.sin(a), 0.])
    flat = np.array([np.sin(a), np.cos(a), 0.])
    up = np.array([0., 0., 1.])
    forward = np.cos(b)*flat - np.sin(b)*up
    down = -np.sin(b)*flat - np.cos(b)*up
    return np.stack([np.cos(g)*right+np.sin(g)*down,
                     -np.sin(g)*right+np.cos(g)*down, forward])


def project(p, uv, move, center):
    f, yaw, pitch, roll, h, k = p
    axes = basis(yaw, pitch, roll)
    raw = (uv-center)/f
    ray = np.column_stack((raw, 1-k*np.sum(raw**2, axis=1))) @ axes
    # Homogeneous ground intersection avoids divisions near the horizon.
    inv = -ray[:, 2] / h
    x, y = ray[:, :2].T
    dx, dy, c, s = move.T
    local = np.column_stack((c*x+s*y+dx*inv, -s*x+c*y+dy*inv, -h*inv))
    xx, yy, zz = (local @ axes.T).T
    r2 = xx**2 + yy**2
    scale = 2*f/np.maximum(.02, zz+np.sqrt(np.maximum(.0001, zz**2+4*k*r2)))
    return np.column_stack((xx*scale, yy*scale)) + center


def epipolar(p, pairs, move, center):
    """Point-to-epipolar-curve residual in target pixels, independent of road height."""
    f, yaw, pitch, roll, _, k = p
    axes = basis(yaw, pitch, roll)
    raw = (pairs[:, 2:4]-center)/f
    ray = np.column_stack((raw, 1-k*np.sum(raw**2, axis=1))) @ axes
    dx, dy, c, s = move.T
    x, y, z = ray.T
    # Plane through both camera centers and the source bearing.
    normal = np.column_stack((dy*z, -dx*z, dx*(-s*x+c*y)-dy*(c*x+s*y))) @ axes.T
    a,b,d = normal.T
    u,v = ((pairs[:,4:]-center)/f).T
    value = a*u+b*v+d*(1-k*(u*u+v*v))
    return f*value/np.maximum(1e-7,np.hypot(a-2*d*k*u,b-2*d*k*v))


def prior(cam):
    x, y, h, yaw, f, horizon, cx = RIG[cam]
    return np.array([f*640/480, yaw, 0, 0, h, 0.]), np.array([cx*640/480, horizon*416/311])


def estimate(cam, obs, scene, telemetry):
    p0, old_center = prior(cam)
    center = np.array([319.5, 207.5])
    uv, target = obs[:, 2:4], obs[:, 4:]
    train = obs[:, 1] < SPLIT
    init = p0.copy()
    init[2] = np.rad2deg(np.arctan((center[1]-old_center[1])/p0[0]))
    init[5] = .12
    low = [100, p0[1]-48, -20, -22, p0[4]*.67, 0]
    high = [1400, p0[1]+48, 52, 22, p0[4]*1.4, .75]
    fit_indices = np.flatnonzero(train)
    # Deterministic cap keeps CPU numerical Jacobians inexpensive.
    if len(fit_indices)>4000:
        fit_indices = np.random.default_rng(42).choice(fit_indices, 4000, replace=False)
    if len(scene)>6000:
        scene = scene[np.random.default_rng(73).choice(len(scene), 6000, replace=False)]
    fits = []
    for sign in (1, -1):
        move = motion(obs, trajectory(telemetry, sign), cam)
        other_move = motion(scene, trajectory(telemetry, sign), cam)
        def residual(p):
            err = project(p, uv[fit_indices], move[fit_indices], center) - target[fit_indices]
            other = epipolar(p, scene, other_move, center)
            # Repeated pseudo-observations retain weight in the robust objective.
            prior_err = [(p[4]-p0[4])/.14, (p[0]-p0[0])/220, p[3]/8, (p[5]-.16)/.18]
            return np.r_[err.ravel(), other*1.5, np.tile(prior_err, 40)]
        fit = least_squares(residual, init, bounds=(low, high), loss="cauchy", f_scale=2.,
                            x_scale="jac", max_nfev=100)
        score = fit.cost
        fits.append((score, sign, fit.x, move))
    score, sign, p, move = min(fits, key=lambda a: a[0])
    before = project(p0, uv, motion(obs, trajectory(telemetry, 1), cam), old_center)
    after = project(p, uv, move, center)
    metrics = {}
    for lag in LAGS:
        ix = (obs[:, 0] >= SPLIT) & (obs[:, 1]-obs[:, 0] == lag)
        item = {"tracks": int(ix.sum())}
        for name, pred in [("before", before), ("after", after)]:
            err = np.linalg.norm(pred[ix]-target[ix], axis=1)
            item[name] = dict(zip(("median_px","p90_px"), np.percentile(err,[50,90])))
        metrics[str(lag)] = item
    return {"model":dict(zip(PARAMS,p)), "center_px":center.tolist(),
            "fixed_xy_m":list(RIG[cam][:2]), "heading_sign":sign,
            "train_tracks":int(train.sum()), "train_scene_constraints":len(scene),
            "training_sign_costs":{str(s):v for v,s,_,_ in fits}, "held_out":metrics}


def main():
    OUT.mkdir(exist_ok=True)
    telemetry, mapping = read_inputs()
    results = {}
    for cam in RIG:
        cache = OUT/f"{cam}_tracks.npz"
        if cache.exists():
            obs = np.load(cache)["tracks"]
        else:
            obs = collect(cam, mapping)
            np.savez_compressed(cache, tracks=obs)
        scene_file = OUT/f"{cam}_background.npz"
        if scene_file.exists():
            scene = np.load(scene_file)["tracks"]
        else:
            scene = collect(cam, mapping, background=True)
            np.savez_compressed(scene_file, tracks=scene)
        results[cam] = estimate(cam, obs, scene, telemetry)
        print(cam, json.dumps(results[cam]), flush=True)
    doc = {"resolution_px":SIZE, "fit_seq":[FIRST,SPLIT-1], "holdout_seq":[SPLIT,LAST],
           "timebase":"shared frame_seq_no at 36 Hz, subframe offset fixed at zero",
           "projection":"camera ray proportional to [u, v, 1-k*(u*u+v*v)] with centered focal-normalized pixels",
           "axes":"vehicle x right, y forward, z up; see basis() for angle conventions",
           "cameras":results}
    (OUT/"road_camera_fit.json").write_text(json.dumps(doc, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    cv2.setNumThreads(4)
    main()
