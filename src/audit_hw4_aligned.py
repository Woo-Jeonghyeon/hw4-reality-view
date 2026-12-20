"""Local camera correspondences independent of tracker IDs, for replay audits.

These edges measure label consistency, not object identity ground truth. Use
them on common input masks and count missing endpoints separately from an ID
change. They are never fed to the forward tracker.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from hw4_camera_clock import CAMERAS
from hw4_vehicle_motion import rot, world_pose
from hw4_frame_tracking import box_points, project


def samples(gray, items):
    labels = np.zeros_like(gray, np.uint16)
    for j, item in enumerate(items, 1):
        cv2.fillPoly(labels, [np.asarray(item['poly'], np.int32)], j)
    xy = []
    ids = []
    for j, item in enumerate(items, 1):
        x, y, r, b = map(int, item['box'])
        if min(r-x, b-y) < 10:
            continue
        region = (labels[y:b, x:r] == j).astype('uint8')
        mask = cv2.erode(region, np.ones((3, 3), np.uint8), borderValue=0)
        points = cv2.goodFeaturesToTrack(gray[y:b, x:r], 24, .01, 3., mask=mask)
        if points is None or len(points) < 5:
            continue
        xy.extend(points[:, 0] + [x,y])
        ids.extend([j]*len(points))
    return labels, np.asarray(xy, np.float32).reshape(-1, 2), np.asarray(ids)


def correspond(prev, curr, previous, current):
    """Mutual majority of feature tracks in two independently detected masks."""
    old, p, src = previous
    new, _, _ = current
    if not len(p) or not new.max():
        return []
    options = dict(winSize=(15,15), maxLevel=3, criteria=(3, 18, .03))
    q, ok, err = cv2.calcOpticalFlowPyrLK(prev, curr, p, None, **options)
    back, status, _ = cv2.calcOpticalFlowPyrLK(curr, prev, q, None, **options)
    u, v = np.rint(q).astype(int).T
    good = ((ok*status > 0) & (err < 18)).ravel()
    good &= np.linalg.norm(back-p, axis=1) <= .75
    good &= (u >= 0) & (u < new.shape[1]) & (v >= 0) & (v < new.shape[0])
    dst = new[v[good],u[good]]
    if not len(dst):
        return []
    votes = np.zeros((int(src.max())+1, int(new.max())+1), int)
    np.add.at(votes, (src[good], dst), 1)
    counts = np.bincount(src)
    result = []
    for i in np.unique(src):
        j = int(votes[i].argmax())
        n = int(votes[i,j])
        if (j and n >= 5 and n >= .57*counts[i] and n >= .8*votes[i].sum()
                and n >= .8*votes[:,j].sum()):
            result.append((int(i-1), j-1, n))
    return result


def pct(x):
    if not len(x):
        return None
    return np.round(np.percentile(np.array(x), [50, 95], axis=0), 4).tolist()


def read_file(path):
    with gzip.open(path, 'rt', encoding='utf-8') as fp:
        return json.load(fp)


def previous(view, saved):
    """Expand the previous sparse viewer patch against its own original IDs."""
    from export_hw4_motion import js
    a = js(view/'near_vehicle_data.js')
    b = js(view/'continuity_vehicle_data.js')
    raw = read_file(saved)
    if (a['hybrid'] != raw['track_key'] or b['hybrid'] != raw['track_key']
            or a['rig'] != raw['rig_sha256'] or a['seq'] != b['seq'] or a['seq'] != raw['seq']):
        raise ValueError('previous export does not correspond to the saved 2D tracks')
    for k, extras in enumerate(b['frames']):
        for i, ref, *coords in extras:
            p = next(v for v in a['frames'][ref] if v[0] == i and not v[12])
            a['frames'][k].append([*p[:2], *coords[:6], *p[8:10], *coords[6:8],
                                   1, p[13], 'predict', a['seq'][ref], 0., 'legacy'])
    a.update(images=raw['image_tracks'], offsets=dict.fromkeys(CAMERAS, 0), telemetry_pose=False)
    return a


def check_hold(hold, k, stamp, rows):
    """Require a valid decision and a live 3D anchor for every displayed pose."""
    minimum = hold['minimum']
    seen = set()
    shown = {(r[0],r[1]):r for r in rows}
    if not 0. < minimum < 1.:
        raise ValueError('invalid support threshold')
    for i,seg,last,p,side,depth,support,reason in hold['decisions'][k]:
        key = (i,seg)
        if (key in seen or not np.isfinite([p,side,depth,support]).all() or
                not 0 <= support <= p <= 1 or min(side,depth)<0 or last>stamp):
            raise ValueError('invalid confidence record')
        seen.add(key)
        row = shown.get(key)
        if row is None:
            if reason not in ('existence','uncertain','conflict','occupied','unconfirmed'):
                raise ValueError('missing vehicle without suppression reason')
        elif (row[15] != last or row[17] != reason or
              (row[12] and support < minimum) or (not row[12] and reason!='observed')):
            raise ValueError('inconsistent vehicle confidence or anchor')
    if not shown.keys() <= seen:
        raise ValueError('missing decision')


class Run:
    def __init__(self, db, egos):
        self.db = db
        self.frames = []
        self.by_id = defaultdict(list)
        self.show = []
        hold = db.get('hold')
        if hold is not None and len(hold['decisions']) != len(db['seq']):
            raise ValueError('confidence timebase mismatch')
        for k, (s, rows) in enumerate(zip(db['seq'], db['frames'], strict=True)):
            if hold is not None:
                check_hold(hold,k,s,rows)
            if s != egos[k].seq:
                raise ValueError('invalid exposure')
            dt = max(0., k/db['fps']-(s-db['seq'][0])/36.)
            self.show.append(egos[k].pose(dt))
            frame = {r[0]: r for r in rows}
            if len(frame) != len(rows):
                raise ValueError('duplicate ID')
            self.frames.append(frame)
            for r in rows:
                self.by_id[tuple(r[:2])].append(k)
                body = db['bodies'][f'{r[0]}/{r[1]}']
                if (not np.isfinite(r[2:12]).all() or min(body['size']) <= 0 or body['lock'] > s
                        or r[15] > s or not r[12] and r[15] != s):
                    raise ValueError('invalid pose, body or exposure')
                if db.get('timing') and not db.get('control') and r[12]:
                    old = self.frames[k-1].get(r[0]) if k else None
                    limit = 2 if r[17] == 'motion' else 6
                    if (not old or old[1] != r[1] or old[15] != r[15] or s <= r[15]
                            or (hold is None and s-r[15] > limit)
                            or r[17] not in ('mask', 'patch', 'motion', 'seam')):
                        raise ValueError('unbounded or unanchored prediction')

    def point(self, k, i):
        return world_pose(self.frames[k][i][2:5], self.show[k])

    def overlaps(self):
        """Count pairs per frame. The same pair can recur in multiple frames."""
        from itertools import combinations
        from math import hypot
        from hw4_track_visibility import collides
        counts = dict(all_pairs=0, with_prediction=0, within_20m=0)
        for frame in self.frames:
            records = [(r,self.db['bodies'][f'{r[0]}/{r[1]}']['size']) for r in frame.values()]
            for (a,sa),(b,sb) in combinations(records,2):
                if collides(a,sa,b,sb):
                    counts['all_pairs'] += 1
                    counts['with_prediction'] += int(bool(a[12] or b[12]))
                    counts['within_20m'] += int(min(hypot(*a[5:7]),hypot(*b[5:7])) <= 20.)
        return counts

    def stats(self):
        gaps, innovations = [], []
        tail = Counter()
        measured = 0
        for (i, segment), ticks in self.by_id.items():
            direct = [k for k in ticks if not self.frames[k][i][12]]
            if not direct:
                raise ValueError('prediction without measurement')
            measured += len(direct)
            for t in ticks:
                if t > direct[-1]:
                    r = self.frames[t][i]
                    tail[r[17] if len(r) > 17 else 'legacy'] += 1
            for a,b in zip(ticks, ticks[1:]):
                if b > a+1:
                    gaps.append(b-a-1)
            for a,b in zip(direct, direct[1:]):
                if b <= a+1 or any(i not in self.frames[t] or self.frames[t][i][1] != segment
                                   for t in range(a+1,b)):
                    continue
                forward = np.array(self.frames[b-1][i][8:10])/self.db['fps']
                delta = self.point(b, i)[0] - self.point(b-1, i)[0]
                innovations.append(float(np.linalg.norm(delta-forward)))
        return dict(segments=len(self.by_id), measured=measured, displayed=sum(map(len,self.frames)),
                    gaps=len(gaps), single_frame=gaps.count(1), missing_frames=sum(gaps),
                    after_last_measurement=dict(tail), overlaps=self.overlaps(), returns=len(innovations),
                    return_m=pct(innovations), over_one_m=sum(v>1 for v in innovations))

    def measured_id(self, k, cam, index):
        i = self.db['images'][k][cam][index]['track_id']
        r = self.frames[k].get(i)
        return tuple(r[:2]) if r and not r[12] else None


def checked_matches(first, second, cache, streams):
    """Use only unchanged source images and identical masks for direct checks."""
    from export_hw4_aligned import Segmenter, exposures
    a, b = first.db, second.db
    cams = [c for c in CAMERAS if a['offsets'][c] == b['offsets'][c]]
    if (a['seq'] != b['seq'] or a['rig'] != b['rig'] or a['fps'] != b['fps']
            or a['telemetry_pose'] != b['telemetry_pose'] or not cams or not cache.is_file()):
        raise ValueError('cannot compare unpaired runs or missing masks')
    history = {}
    paired = {}
    counts = Counter()
    with Segmenter(cache, b['config'], None) as detector:
        for k, s in enumerate(b['seq']):
            images, stamps = exposures(streams, s, b['offsets'])
            masks = detector.masks(s, stamps, images)
            if stamps != b['stamps'][k]:
                raise ValueError('inconsistent sensor stamps')
            for c in cams:
                items = masks[c]
                boxes = [v['box'] for v in items]
                for db in (a,b):
                    if boxes != [v['box'] for v in db['images'][k][c]]:
                        raise ValueError(f'unpaired masks at {s} in {c}')
                for j,d in enumerate(items):
                    p, q = [run.measured_id(k, c, j) for run in (first,second)]
                    if p and q:
                        paired[k,p,q,c] = d['box']
                gray = cv2.cvtColor(images[c],cv2.COLOR_BGR2GRAY)
                points = samples(gray, items)
                if k:
                    prev, labels = history[c]
                    for u,v,_ in correspond(prev, gray, labels, points):
                        counts['feature_pairs'] += 1
                        labels_at_ends = [(r.measured_id(k-1,c,u), r.measured_id(k,c,v))
                                          for r in (first,second)]
                        if all(p and q for p,q in labels_at_ends):
                            counts['paired'] += 1
                            counts['before_changes'] += int(labels_at_ends[0][0] != labels_at_ends[0][1])
                            counts['after_changes'] += int(labels_at_ends[1][0] != labels_at_ends[1][1])
                        else:
                            x, y = [all(pair) for pair in labels_at_ends]
                            counts['before_only' if x else 'after_only' if y else 'neither'] += 1
                history[c] = gray, points
    return paired, dict(cameras=cams, **counts)


def matched_hold_intervals(before, after):
    """Pair *all* intervals of the same measured ID and segment, without an age cutoff.

    The independent camera correspondences below are a different, shorter-window
    diagnostic. Here only the visibility policy may change. Display offsets after
    re-observation may differ, so compare measurement keys and anchors, not poses.
    """
    for field in ('seq','fps','bodies','rig','stamps','offsets','config','images'):
        if before.get(field) != after.get(field):
            raise ValueError('unmatched visibility inputs: '+field)

    def unpack(db):
        seen, held = defaultdict(list), defaultdict(set)
        ages = []
        for k, (s, group) in enumerate(zip(db['seq'],db['frames'],strict=True)):
            for row in group:
                key = tuple(row[:2])
                if row[12]:
                    held[key].add(k)
                    ages.append(s-row[15])
                else:
                    seen[key].append(k)
        return seen, held, max(ages, default=0)

    seen, a, old_age = unpack(before)
    other, b, new_age = unpack(after)
    if seen != other:
        raise ValueError('visibility compared across different measured IDs or segments')
    out = dict(intervals=0, recovered=0, lost=0, shortened=0, lengthened=0,
               added_after_final=0, removed_after_final=0,
               prior_max_age_ticks=old_age, max_age_ticks=new_age)
    for key, ticks in seen.items():
        for start, end in zip(ticks,ticks[1:]):
            if end == start+1:
                continue
            out['intervals'] += 1
            interior = set(range(start+1,end))
            left, right = len(interior-a[key]), len(interior-b[key])
            if left == right:
                continue
            if not right:
                out['recovered'] += 1
            elif not left:
                out['lost'] += 1
            else:
                out['shortened' if right < left else 'lengthened'] += 1
        out['added_after_final'] += sum(k > ticks[-1] for k in b[key]-a[key])
        out['removed_after_final'] += sum(k > ticks[-1] for k in a[key]-b[key])
    return out


def shared_intervals(first, second, paired):
    """Visible poses between two common measured IDs in matched lens images.

    Count a pair once per tick even if two cameras see it. Each start is
    paired only with the next common direct observation of that ID pair.
    This deliberately excludes one-sided disappearances and changed IDs.
    """
    times = defaultdict(set)
    for k,p,q,_ in paired:
        times[p,q].add(k)
    result = Counter()
    for (p,q),ticks in times.items():
        seq = sorted(ticks)
        for left,right in zip(seq,seq[1:]):
            if right-left < 2 or first.db['seq'][right]-first.db['seq'][left] > 7:
                continue
            holes = []
            for run,key in ((first,p),(second,q)):
                missing = 0
                for tick in range(left+1,right):
                    r = run.frames[tick].get(key[0])
                    if r is None or r[1]!=key[1]:
                        missing += 1
                holes.append(missing)
            result['intervals'] += 1
            result['interior'] += right-left-1
            result['before_missing'] += holes[0]
            result['after_missing'] += holes[1]
            group = ('both_missing' if holes[1] else 'recovered') if holes[0] else (
                'lost' if holes[1] else 'both_continuous')
            result[group] += 1
    return dict(result)


def bottom(run, key, k, end, ego, model):
    row = run.frames[k][key[0]]
    dt = (run.db['seq'][end] - run.db['seq'][k])/36.
    point, yaw = world_pose(row[5:8], ego.pose())
    future = ego.pose(dt)
    xy = (point + np.array(row[8:10])*dt - future[:2]) @ rot(future[2])
    body = run.db['bodies'][f'{key[0]}/{key[1]}']
    corners = box_points(xy, rot(yaw-future[2]).T, *body['size'])
    uv, z = project(model, corners)
    if z.min() <= .3:
        return None
    return np.array([.5*(uv[:,0].max()+uv[:,0].min()), uv[:,1].max()])


def geometry(first, second, paired, egos, models):
    """Paired proxies, not physical ground truth. No estimated IDs cross runs."""
    by_key = set((k,p,q) for k,p,q,c in paired)
    result = defaultdict(list)
    for (k,p,q,c), (l,t,r,b) in paired.items():
        if min(l, t, 640-r, 416-b) < 3:
            continue
        for skip, name in ((0, 'reprojection_px'), (6, 'forecast_px')):
            if (k-skip,p,q) not in by_key:
                continue
            endpoints = [bottom(a,key,k-skip,k,egos[k-skip],models[c])
                         for a,key in ((first,p),(second,q))]
            if any(z is None for z in endpoints):
                continue
            d = np.linalg.norm(np.array(endpoints)-[.5*(l+r), b], axis=1)
            result[name].append(d)
            if np.linalg.norm(first.frames[k][p[0]][5:7]) <= 20:
                result['near_'+name].append(d)
    for k,p,q in sorted(by_key):
        for half,name in ((3,'lateral_m'),(1,'second_difference_m')):
            if (k-half,p,q) not in by_key or (k+half,p,q) not in by_key:
                continue
            if any(r.frames[n].get(key[0], [0,-1])[1] != key[1] for r,key in
                   ((first,p),(second,q)) for n in range(k-half,k+half+1)):
                continue
            side = rot(first.point(k,p[0])[1])[:,0]
            values = []
            for run,key in ((first,p),(second,q)):
                x,y,z = (run.point(n,key[0])[0] for n in (k-half,k,k+half))
                values.append(abs((z-x)@side) if half == 3 else np.linalg.norm(z-2*y+x))
            result[name].append(values)
    return {name:dict(n=len(x), p50_p95=pct(x)) for name,x in result.items()}


def main():
    from hw4_ego_dynamics import EgoClock
    from hw4_fixed_calibration import RIG_PATH
    from hw4_traffic_masks import camera_readers
    from export_hw4_motion import VIEW
    import hashlib
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--control', type=Path,
                        help='a matched control audit, otherwise use the previous viewer export')
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    new = read_file(args.audit)
    if hashlib.sha256(RIG_PATH.read_bytes()).hexdigest() != new['rig']:
        raise ValueError('camera rig changed')
    old = read_file(args.control) if args.control else previous(
        VIEW/'fixed_calibration/joint_fit',
        Path(__file__).resolve().parent/'.orbit-review/vehicle_stability/tracks.gz')
    models = {c: np.array(m) for c,m in json.loads(RIG_PATH.read_text())['models'].items()}
    clock = EgoClock.recording(new['seq'])
    egos = [clock.advance(s) for s in new['seq']]
    first, second = Run(old, egos), Run(new, egos)
    streams = camera_readers()
    try:
        matches, flow = checked_matches(first, second, args.cache, streams)
    finally:
        for reader in streams.values():
            reader.cap.release()
    report = dict(before=first.stats(), after=second.stats(), flow=flow,
                  shared_intervals=shared_intervals(first,second,matches),
                  paired=geometry(first,second,matches,egos,models))
    if 'hold' in new and args.control and not old.get('control') and 'hold' not in old:
        report['matched_hold_intervals'] = matched_hold_intervals(old,new)
    print(json.dumps(report, indent=2))
    if args.save:
        args.save.write_text(json.dumps(report, indent=2)+'\n', encoding='ascii')


if __name__ == '__main__':
    main()
