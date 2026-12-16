"""Register photographed stripe ends once, in the 4 cm world road atlas."""
import json
import base64
import gzip
import sys

import cv2
import numpy as np

from hw4_register_photo_seams import (
    CELL, COLMAP, GROUND, OUT, VISIBLE, ObservationTimes, endpoint,
    label_canvas, outlines, paint, rotations, writer,
)


def stripe_ends(image, stamps, key):
    yellow, white = paint(image)
    b, g, r = image.astype('i2').transpose(2, 0, 1)
    yellow |= ((r + g) * .5 - b > 21) & (r > b + 10)
    for kind, mask in enumerate((yellow, white)):
        for new in (False, True):
            allowed = stamps == key if new else (stamps > 0) & (stamps < key)
            n, labels, stats, _ = cv2.connectedComponentsWithStats((mask & allowed).astype('u1'))
            for j in range(1, n):
                x, y, w, h, area = stats[j]
                if h < 12 or w > 2 * h or area < 24:
                    continue
                ys, xs = np.where(labels[y:y+h, x:x+w] == j)
                for bottom in (False, True):
                    fit = endpoint(xs + x, ys + y, bottom)
                    if fit is not None and abs(fit[0]) < 1:
                        yield kind, new, bottom, fit, h


def pairs(image, stamps, key):
    ends = list(stripe_ends(image, stamps, key))
    found = []
    for i, (kind, new, bottom, line, h) in enumerate(ends):
        if not new:
            continue
        m, b, y, width = line
        for j, (other, incoming, old_bottom, reference, _) in enumerate(ends):
            if incoming or bottom == old_bottom or kind != other:
                continue
            om, ob, oy, ow = reference
            gap = (oy - y) * (1 if bottom else -1)
            if not -3 <= gap <= 9 or abs(np.arctan(m) - np.arctan(om)) > np.deg2rad(12):
                continue
            if abs(width - ow) > max(3, .7 * max(width, ow)):
                continue
            cy = (y + oy) * .5
            dx = (om - m) * cy + ob - b
            if 1 <= abs(dx) <= .65 / CELL:
                score = abs(gap) + .45 * abs(dx) + 12 * abs(m - om)
                found.append((score, i, j, kind, line, bottom, h, dx))
    used = set()
    for _, i, j, kind, line, bottom, h, dx in sorted(found):
        if i not in used and j not in used:
            used.update((i, j))
            yield kind, line, bottom, h, dx


class WorldRoad(ObservationTimes):
    def __init__(self, directory=None):
        super().__init__(directory)
        self.delta = np.zeros((*self.stamps.shape, 3), 'i2')

    def update(self, k, pos, rot):
        self.at(k, pos, rot)
        # Retire only texels superseded by this acquisition. All other atlas
        # adjustments survive both playback frames and acquisition boundaries.
        for name in self.load('map', k)['tiles']:
            tx, ty = map(int, name.split(','))
            x, y = tx*self.tile, ty*self.tile
            tile = np.s_[y:y+self.tile, x:x+self.tile]
            self.delta[tile][self.stamps[tile] == k+1] = 0
        if k == 0:
            return []
        # Metric orthophoto for fitting. Both axes use four cm per pixel.
        center = np.array([400., 1000.])
        local_to_world = np.diag([1., -1.]) @ rot.T
        car = (pos - self.origin) / CELL
        yy, xx = np.indices((1320, 800), dtype='f')
        uv = ((np.stack((xx, yy), axis=-1)-center) @ local_to_world + car).astype('f')
        height, width = self.stamps.shape
        lo = np.maximum([0, 0], np.floor(uv.min(axis=(0,1))).astype(int)-4)
        hi = np.minimum([width, height], np.ceil(uv.max(axis=(0,1))).astype(int)+5)
        x0, y0 = lo
        x1, y1 = hi
        raw = np.zeros((y1-y0, x1-x0, 3), 'u1')
        for ty in range(y0//self.tile, (y1-1)//self.tile+1):
            for tx in range(x0//self.tile, (x1-1)//self.tile+1):
                patch = self.previous.get(f'{tx},{ty}')
                if patch is None:
                    continue
                x, y = tx*self.tile, ty*self.tile
                a, b = max(x0,x), max(y0,y)
                c, d = min(x1,x+self.tile), min(y1,y+self.tile)
                raw[b-y0:d-y0,a-x0:c-x0] = patch[b-y:d-y,a-x:c-x,:3]
        delta = self.delta[y0:y1,x0:x1]
        stamp = self.stamps[y0:y1,x0:x1]
        lookup = (uv-lo.astype('f')).astype('f')
        view = cv2.remap(np.clip(raw+delta,0,255).astype('u1'),lookup,None,cv2.INTER_LINEAR)
        versions = cv2.remap(stamp,lookup,None,cv2.INTER_NEAREST)
        changes = []
        for kind, line, bottom, h, dx in pairs(view, versions, k+1):
            m, b, cy, stripe_width = line
            span = min(h, 165)
            band = max(8., stripe_width*2+abs(dx))
            end = cy-span if bottom else cy+span
            corners = np.array([[m*y+b+off, y] for y in (cy-4, cy+4, end)
                                for off in (-3*band, 3*band)])
            box = (corners-center) @ local_to_world + car-lo
            left, top = np.maximum([0,0],np.floor(box.min(0)).astype(int)-2)
            right, bot = np.minimum(hi-lo,np.ceil(box.max(0)).astype(int)+3)
            if right <= left or bot <= top:
                continue
            ys, xs = np.mgrid[top:bot,left:right].astype('f')
            local = (np.dstack((xs,ys))+lo-car) @ local_to_world.T + center
            u, v = local.transpose(2,0,1)
            distance = (cy-v) if bottom else (v-cy)
            t = np.clip((distance-span*.45)/max(1,span*.55),0,1)
            along = 1-t*t*(3-2*t)
            side = np.clip((abs(u-(m*v+b+dx*along))-band)/band,0,1)
            offset = (dx*along*(1-side*side*(3-2*side))).astype('f')
            mx, my = (xs-offset*local_to_world[0,0]).astype('f'), (ys-offset*local_to_world[0,1]).astype('f')
            region = np.s_[top:bot,left:right]
            valid = (stamp[region]==k+1) & (distance>=-4) & (abs(offset)>.04)
            valid &= cv2.remap((stamp==k+1).astype('f'),mx,my,cv2.INTER_LINEAR) > .9999
            valid &= ~np.any(delta[region],axis=2)
            if valid.any():
                warped = cv2.remap(raw,mx,my,cv2.INTER_LINEAR)
                delta[region][valid] = warped[valid].astype('i2')-raw[region][valid]
                changes.append((kind, round(float(dx*CELL),3), int(valid.sum())))
        return changes


def export_viewer(directory=None):
    """Store the signed world-space RGB adjustment for every acquisition."""
    cv2.setNumThreads(2)
    road = WorldRoad(directory)
    trajectory = np.loadtxt(COLMAP/'trajectory.csv', delimiter=',', skiprows=1)
    expected = json.loads((OUT/'world_photo_updates.json').read_text()) if directory is None else None
    patches, frames, seen = [], [], {}
    payload = bytearray()
    size = road.tile
    for k, row in enumerate(trajectory[::9]):
        events = road.update(k, row[4:6], rotations(row[None, 6])[0])
        if expected is not None and [list(event) for event in events] != expected[k]:
            raise ValueError(f'World-road fit differs from reference at key {k}')
        frame = {}
        for name in road.load('map', k)['tiles']:
            tx, ty = map(int, name.split(','))
            x, y = tx*size, ty*size
            x0, y0 = max(0, x-1), max(0, y-1)
            # Include the neighbouring texels sampled across each tile boundary.
            part = road.delta[y0:y+size+1, x0:x+size+1]
            yy, xx = np.nonzero(np.any(part, axis=2))
            if not len(xx):
                continue
            left, top = int(xx.min()), int(yy.min())
            crop = part[top:int(yy.max())+1, left:int(xx.max())+1, ::-1]
            rgb = np.pad(crop, ((1,1),(1,1),(0,0))).astype('<f2')
            blob = rgb.tobytes()
            rect = (left+x0-x, top+y0-y, rgb.shape[1], rgb.shape[0])
            key = (rect, blob)
            if key not in seen:
                seen[key] = len(patches)
                patches.append([*rect, len(payload)//2])
                payload.extend(blob)
            frame[name] = seen[key]
        frames.append(frame)
    packed = base64.b64encode(gzip.compress(payload, mtime=0)).decode('ascii')
    data = dict(frames=frames, patches=patches, packed=packed)
    dest = road.dir/'world_road_delta.js'
    temp = dest.with_suffix('.tmp')
    temp.write_text('window.worldRoadDelta='+json.dumps(data, separators=(',', ':'))+';', encoding='ascii')
    temp.replace(dest)
    print(f'{len(frames)} keys, {len(patches)} patches, {len(packed)} encoded bytes', flush=True)


def main():
    cv2.setNumThreads(2)
    trajectory = np.loadtxt(COLMAP/'trajectory.csv',delimiter=',',skiprows=1)
    road = WorldRoad()
    src = cv2.VideoCapture(str(OUT/'photo_lane_ab_20s.mp4'))
    previous = cv2.VideoCapture(str(OUT/'photo_lane_registered_20s.mp4'))
    ego = np.zeros((360,640),'u1')
    cv2.fillConvexPoly(ego,outlines()[1],1)
    allowed = VISIBLE & ~cv2.dilate(ego,np.ones((3,3),'u1')).astype(bool)
    header = label_canvas(1280,38,[(10,4,'이전 · 화면에서 매 프레임 보정',20,(235,240,244)),
                                    (650,4,'이번 · 노면 좌표에 보정 저장',20,(235,240,244))])
    output = OUT/'photo_lane_world_20s.mp4'
    temp = output.with_suffix('.partial.mp4')
    proc = writer(temp,'1280x398')
    events = []
    try:
        for k, start in enumerate(range(0,len(trajectory),9)):
            rows = trajectory[start:start+9]
            grids = []
            for row in rows:
                rot = rotations(np.array([row[6]]))[0]
                world = GROUND[:,:,:2] @ rot.T + row[4:6]
                grids.append(((world-road.origin)/CELL).astype('f'))
            last = [cv2.remap(road.delta,uv,None,cv2.INTER_LINEAR) for uv in grids]
            events.append(road.update(k, rows[0,4:6],rotations(rows[:1,6])[0]))
            for j,uv in enumerate(grids):
                ok, original = src.read()
                got, before = previous.read()
                if not (ok and got):
                    raise EOFError(start+j)
                phase = (j+1)/9
                alpha = phase*phase*(3-2*phase)
                cur = cv2.remap(road.delta,uv,None,cv2.INTER_LINEAR)
                adjustment = cv2.addWeighted(last[j],1-alpha,cur,alpha,0)
                base = original[38:,:640]
                after = np.clip(base+adjustment*allowed[:,:,None],0,255).astype('u1')
                frame = np.vstack((header,np.hstack((before[38:,640:],after))))
                cv2.putText(frame,f'{(start+j)/18:.2f} s',(1164,26),0,.6,(240,240,240),1,cv2.LINE_AA)
                proc.stdin.write(frame.tobytes())
            if k%10==0:
                print('key',k,'registered',sum(map(len,events)),flush=True)
    finally:
        proc.stdin.close()
        proc.wait()
        src.release()
        previous.release()
    if proc.returncode:
        raise RuntimeError(proc.returncode)
    temp.replace(output)
    (OUT/'world_photo_updates.json').write_text(json.dumps(events))


if __name__=='__main__':
    export_viewer() if '--viewer' in sys.argv else main()
