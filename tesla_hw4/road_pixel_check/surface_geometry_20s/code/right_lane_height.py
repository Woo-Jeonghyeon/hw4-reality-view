"""Export a comparison-only DEM lookup aligned to the published right-road atlas.

The saved clock is the first *available* frame. Registration and paint retention
may have blended older exposures, so this is height at the published world XY
and release time, not a reconstruction of the original donor camera ray.
Never regenerate the BEV, marks, lane textures or registered witnesses here.
"""
import base64
import json

from clip import CACHE, FIXED, SEQ, cv2, np, source_clock
from lane_sources import chunk
from pack_lane_lock import encode
from render_review import lookup
from surface_trial import Surface


LEVELS = ('far_registered', 'middle_registered', 'right_near')
SOURCE = FIXED / 'joint_fit/right_road_photos.js'
DEST = SOURCE.with_name('right_lane_height.js')


def geometry(surface, k, world):
    """Use the original DEM and require full support at its sampling precision."""
    origin, dem = chunk(k // 15)[k % 15]
    uv = (world - origin).astype('f')
    z = lookup(dem, uv)
    # Unsupported nodes were exported as zero, as were measured near-zero
    # heights. Reuse the original causal estimator's validity flag to tell
    # them apart. Test only the portion of the metre grid used by this layer.
    x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int) + 1, dem.shape[::-1])
    valid = np.zeros_like(dem)
    for y in range(y0, y1):
        for x in range(x0, x1):
            raw, ok = surface.node(k, int(origin[0] + x), int(origin[1] + y), False)
            if np.rint(np.float32(raw) * np.float32(10000)) != np.rint(dem[y, x] * 10000):
                raise ValueError(f'DEM and registered witnesses disagree at {k}, {x}, {y}')
            valid[y, x] = ok
    # Source DEM lookup uses OpenCV's 1/32-pixel bilinear weights. A zero
    # weight corner is immaterial. A missing positive weight corner is not.
    good = lookup(valid, uv) == 1.
    code = np.rint(z * 10000)
    if not np.isfinite(code).all() or np.any(abs(code) > 32767):
        raise ValueError('DEM outside the signed 16-bit range')
    return np.where(good, code, 0).astype(np.int16), good


def extract(info, surface):
    w, h, rows, pages = info['shape']
    levels = len(LEVELS)
    if info['levels'] != levels or (info['frames'], info['first'], info['last']) != (
            len(SEQ), int(SEQ[0]), int(SEQ[-1])):
        raise ValueError('Unexpected lane asset or clip')
    clock = cv2.imdecode(np.frombuffer(base64.b64decode(info['clock']), 'u1'), 1)
    if clock.shape != (rows, w * pages * levels, 3):
        raise ValueError('Clock layout mismatch')
    axes = np.asarray(info['axes']).reshape(2, 2)
    out = np.zeros_like(clock)
    for level, name in enumerate(LEVELS):
        offset = level * pages * w
        stamp = clock[:, offset:offset + pages * w]
        py, px = np.nonzero(stamp[:, :, 0])
        time = stamp[py, px, 1].astype(int) * 256 + stamp[py, px, 2] - 1
        if np.any((time < 0) | (time >= len(SEQ)) | (time % 3 == 1)):
            raise ValueError('Out-of-range or held-out release frame')
        # Undo exact page layout, leaving the rows in the original PNG order.
        x, y = px % w, py + rows * (px // w)
        if np.any(y >= h):
            raise ValueError('Non-zero padding')
        world = (np.column_stack((x, y)) * info['step'] + info['origin']) @ axes
        order = time.argsort()
        end = np.cumsum(np.bincount(time, minlength=len(SEQ)))
        code = np.zeros(len(py), np.int16)
        valid = np.zeros(len(py), bool)
        for k, idx in enumerate(np.split(order, end[:-1])):
            if len(idx):
                code[idx], valid[idx] = geometry(surface, k, world[idx])
        # Browser RGB = low byte, high byte, support. OpenCV writes BGR.
        out[py, px + offset, 0] = valid.astype('u1') * 255
        out[py, px + offset, 1] = (code.view('u2') >> 8).astype('u1')
        out[py, px + offset, 2] = (code.view('u2') & 255).astype('u1')
        print(name, dict(cells=len(py), supported=int(valid.sum()),
                         nonzero=int(np.count_nonzero(code)),
                         over_2mm=int(np.sum(abs(code) > 20)),
                         min_mm=code.min() / 10., max_mm=code.max() / 10.), flush=True)
    return out


def roundtrip(out, packed):
    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(packed), 'u1'), 1)
    np.testing.assert_array_equal(decoded, out)
    rgb = decoded[:, :, ::-1]
    z = rgb[:, :, 0].astype(np.int32) + 256 * rgb[:, :, 1].astype(np.int32)
    z[z >= 32768] -= 65536
    if not ((z < 0).any() and (z > 0).any()):
        raise ValueError('Missing expected signed height range')
    if np.any((rgb[:, :, 2] == 0) & (z != 0)):
        raise ValueError('Height without geometry support')


def main():
    info = json.loads(SOURCE.read_text(encoding='ascii').split('=', 1)[1].strip().rstrip(';'))
    surface = Surface(np.load(CACHE / 'registered_witness.npy'), 12)
    with source_clock(True):
        out = extract(info, surface)
    packed = encode(out)
    roundtrip(out, packed)
    data = dict(shape=info['shape'], packed=packed,
                basis='published XY and first available frame, full DEM support only')
    DEST.parent.mkdir(exist_ok=True)
    tmp = DEST.with_suffix('.part')
    tmp.write_text('window.rightLaneHeight=' + json.dumps(data, separators=(',', ':')) + ';',
                   encoding='ascii')
    tmp.replace(DEST)
    print('Verified signed RGB height atlas', DEST, DEST.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
