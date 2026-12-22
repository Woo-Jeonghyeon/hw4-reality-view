"""Append a synchronized, causal identity and motion pass to a joint replay.

Input masks, local camera files and output payloads are private. Only tracker
proposals from the current tick are passed to the two online filters.
"""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import cv2
import duckdb
import numpy as np

from hw4_ego_dynamics import EgoClock
from hw4_fixed_calibration import RIG_PATH
from hw4_frame_tracking import Reader
from hw4_identity import IdentityBank, extract
from hw4_motion_guard import MotionGuard
from render_hw4_chase import ROOT

MARKER = "window.hw4MultiReview="


def make_readers(folder, clip, models):
    with duckdb.connect() as con:
        table = con.execute(
            "SELECT camera, frame_seq_no, frame_index FROM read_parquet(?) WHERE clip_id=?",
            [str(ROOT / "data/camera_frames.parquet"), clip],
        ).fetchall()
    lookup = {c: {} for c in models}
    for camera, stamp, index in table:
        if camera in lookup:
            lookup[camera][stamp] = index
    if not all(lookup.values()):
        raise ValueError("Missing camera clock")
    return {c: Reader(c, mapping, folder=folder) for c, mapping in lookup.items()}


def body_key(row):
    return "%d/%d" % tuple(row[:2])


def pack(base, groups):
    """Never reuse a texture belonging to a different mask or a different ID."""
    result = dict(
        seq=base["seq"], rig=base["rig"], frames=[], links=[], assigned=[], bodies={}
    )
    anchors = {}
    for k, (rows, links, views, items) in enumerate(
        zip(base["frames"], base["links"], base["assigned"], groups, strict=True)
    ):
        old = {
            body_key(r): (src, list(map(tuple, refs)))
            for r, src, refs in zip(rows, links, views, strict=True)
            if not r[12]
        }
        frame, sources, assigned = [], [], []
        present, used = set(), set()
        for row, refs, size in items:
            key = body_key(row)
            if row[0] in present or not np.isfinite(row[2:12]).all():
                raise ValueError("Conflicting or invalid pose")
            present.add(row[0])
            body = base["bodies"][key]
            if not np.array_equal(size, body["size"]):
                raise ValueError("Body dimensions changed")
            result["bodies"][key] = body
            link = None
            if row[12]:
                if anchors.get(key) != row[15] or row[15] >= base["seq"][k]:
                    raise ValueError(
                        "Prediction does not reference the last measurement"
                    )
            else:
                if row[15] != base["seq"][k] or any(q in used for q in refs):
                    raise ValueError("Stale or duplicate observation")
                anchors[key] = row[15]
                used.update(refs)
                if key in old and old[key][1] == refs[: len(old[key][1])]:
                    link = old[key][0]
            frame.append(row)
            sources.append(link)
            assigned.append(refs)
        result["frames"].append(frame)
        result["links"].append(sources)
        result["assigned"].append(assigned)
    return result


def stream(db, base, cache, readers, models):
    bank = IdentityBank(models)
    guard = MotionGuard(models)
    clock = EgoClock.recording(db["seq"], clip=db.get("validation_clip", "clip_00"))
    with gzip.open(cache, "rt", encoding="ascii") as f:
        if json.loads(next(f)) != db["config"]:
            raise ValueError("Mask configuration mismatch")
        for k, stamp in enumerate(base["seq"]):
            signature, masks = json.loads(next(f))
            if signature[:2] != [stamp, db["stamps"][k]]:
                raise ValueError("Mask timestamp mismatch")
            ego = clock.advance(stamp)
            t = stamp / db["hz"]
            delay = max(0.0, k / db["fps"] - (stamp - db["seq"][0]) / db["hz"])
            rows, refs = base["frames"][k], base["assigned"][k]
            sizes = [np.array(base["bodies"][body_key(row)]["size"]) for row in rows]
            by_id, crops = {}, {}
            for c, detections in db["images"][k].items():
                exposure = db["stamps"][k][c]
                if exposure is None and detections:
                    raise ValueError("Missing camera exposure")
                image = readers[c].read(exposure) if detections else None
                for item, mask in zip(detections, masks[c], strict=True):
                    ref = (c, item["id"])
                    if ref in by_id:
                        raise ValueError("Repeated detection")
                    by_id[ref] = mask
                    x, y, u, v = mask["box"]
                    crops[ref] = image[y:v, x:u]
            obs = extract(models, by_id, crops)
            owned = bank.step(t, ego, delay, rows, refs, obs, sizes)
            yield guard.step(t, ego, delay, owned, obs, bank.actions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("audit", "before", "cache", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--videos", type=Path, help="Directory of synchronized camera files")
    a = p.parse_args()
    if a.output.resolve() in [f.resolve() for f in (a.before, a.audit, a.cache)]:
        p.error("Use a separate output file")
    db = json.loads(gzip.decompress(a.audit.read_bytes()))
    raw = a.before.read_text(encoding="ascii").strip()
    if not raw.startswith(MARKER):
        p.error("Expected the joint replay")
    base = json.loads(raw.removeprefix(MARKER).rstrip(";"))
    if (
        db["seq"] != base["seq"]
        or db["rig"] != base["rig"]
        or db["rig"] != sha256(RIG_PATH.read_bytes()).hexdigest()
        or db["control"]
        or not db["telemetry_pose"]
        or "beforeHeading" not in base
    ):
        p.error("Incompatible baseline, ego clock or fixed calibration")
    models = {
        c: np.asarray(v) for c, v in json.loads(RIG_PATH.read_bytes())["models"].items()
    }
    clip = db.get("validation_clip", "clip_00")
    cv2.setNumThreads(1)
    readers = make_readers(a.videos or ROOT / "videos" / clip, clip, models)
    try:
        result = pack(base, stream(db, base, a.cache, readers, models))
    finally:
        for reader in readers.values():
            reader.cap.release()
    text = json.dumps(
        dict(base, identity=result), separators=(",", ":"), allow_nan=False
    )
    a.output.write_bytes((MARKER + text + ";").encode("ascii"))
    print(len(result["frames"]), "frames,", len(result["bodies"]), "vehicle segments")


if __name__ == "__main__":
    main()
