"""Check 1280x402 paired exports. Usage: python qa_road.py [candidate.mp4] [--old path].

Visual proxies only. Paint, shadows and moving objects can score as seams or flicker.
Lower scores can also mean blur. Neither metric checks absolute lane position.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FIT = HERE.parents[1] / "tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view/fixed_calibration/joint_fit"
# Local 640x360 coordinates. Sample both sides of the car and the road just ahead.
X, Y, W, H = 174, 156, 308, 151
MASK = np.ones((H, W), np.uint8)
MASK[188-Y:271-Y, 279-X:361-X] = 0
LSD = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE, 0.9, 0.6, 1.1)


def seams(grey, valid):
    """Length in pixels of transverse line segments with a modest luma step."""
    lines = LSD.detect(grey)[0]
    if lines is None:
        return 0.
    p = lines[:, 0, :2]
    d = lines[:, 0, 2:] - p
    length = np.linalg.norm(d, axis=1)
    pick = (length >= 14) & (np.abs(d[:, 1]) <= 1.15 * np.abs(d[:, 0]))
    p, d, length = p[pick], d[pick], length[pick]
    mid = p[:, None] + d[:, None] * np.linspace(.08, .92, 9)[None, :, None]
    normal = np.stack([-d[:, 1], d[:, 0]], axis=1) * (2.5 / length[:, None])
    # Measure nine luminance steps across each segment, 2.5 px on either side.
    a = np.rint(mid - normal[:, None]).astype(int)
    b = np.rint(mid + normal[:, None]).astype(int)
    x1, y1 = a[..., 0].clip(0, W-1), a[..., 1].clip(0, H-1)
    x2, y2 = b[..., 0].clip(0, W-1), b[..., 1].clip(0, H-1)
    delta = grey[y1, x1].astype(int) - grey[y2, x2]
    keep = (valid[y1, x1] & valid[y2, x2]).all(axis=1)
    contrast = np.abs(np.median(delta, axis=1))
    return float(length[keep & (contrast >= 3) & (contrast <= 24)].sum())


def crops(cap):
    ok, bgr = cap.read()
    if not ok or bgr.shape[:2] != (402, 1280):
        raise ValueError("Need 600 frames at 1280x402 (42px header and two 640x360 panels)")
    return [cv2.cvtColor(bgr[42+Y:42+Y+H, x:x+W], cv2.COLOR_BGR2GRAY) for x in (X, X+640)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("candidate", nargs="?", type=Path)
    ap.add_argument("--old", type=Path, default=FIT / "approved_drive_20s.mp4")
    opt = ap.parse_args()
    videos = [opt.old] + ([opt.candidate] if opt.candidate else [])
    caps = [cv2.VideoCapture(str(f)) for f in videos]
    if any(not c.isOpened() or abs(c.get(cv2.CAP_PROP_FPS)-30) > .01 for c in caps):
        raise ValueError(f"Could not open 30 Hz sources: {videos}")
    names = ["legacy", "approved"] + (["candidate"] if opt.candidate else [])
    edges, flicker, mismatch = [], [], []
    history = []
    for i in range(600):
        imgs = crops(caps[0])
        if len(caps) > 1:
            left, right = crops(caps[1])
            mismatch.append(cv2.norm(left, imgs[0], cv2.NORM_L1)/(W*H))
            imgs.append(right)
        valid = cv2.erode((np.minimum.reduce(imgs) > 44).astype(np.uint8) * MASK, np.ones((7, 7), np.uint8)).astype(bool)
        edges.append([seams(im, valid) for im in imgs])
        history.append((np.stack([cv2.GaussianBlur(im, (5, 5), 1) for im in imgs]).astype(np.int16), valid))
        if i >= 2:
            (a, va), (b, vb), (c, vc) = history
            # Screen-space midpoint residual, no compensation for real travel.
            err = np.abs(a + c - 2*b)[:, va & vb & vc] * .5
            flicker.append((err >= 8).mean(axis=1) * 100)
            history.pop(0)
    for cap in caps:
        if cap.read()[0]:
            raise ValueError("Unexpected frames after 20s")
        cap.release()
    result = {"files": [str(f) for f in videos], "frames": 600, "roi_xywh": [X, Y, W, H]}
    if mismatch:
        result["left_pair_luma_mae"] = round(float(np.mean(mismatch)), 4)
    for key, data in (("transverse_px", edges), ("temporal_spikes_pct", flicker)):
        result[key] = {}
        for name, values in zip(names, np.array(data).T):
            result[key][name] = dict(mean=round(float(values.mean()), 4),
                                     p95=round(float(np.percentile(values, 95)), 4))
    print(json.dumps(result, indent=2))
    self_check = opt.candidate and opt.candidate.resolve() == opt.old.resolve()
    if self_check:
        assert mismatch and max(mismatch) == 0
        assert np.array_equal(np.array(edges)[:, 1], np.array(edges)[:, 2])
        assert np.array_equal(np.array(flicker)[:, 1], np.array(flicker)[:, 2])
        return
    stem = HERE / ("road_qa_compare" if opt.candidate else "road_qa_original")
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    rows = np.c_[np.arange(600)/30, edges, np.pad(flicker, ((1, 1), (0, 0)), constant_values=np.nan)]
    header = ",".join(["seconds"] + [metric+"_"+n for metric in ("edge_px", "spike_pct") for n in names])
    np.savetxt(stem.with_suffix(".csv"), rows, delimiter=",", fmt="%.5f", comments="", header=header)


if __name__ == "__main__":
    main()
