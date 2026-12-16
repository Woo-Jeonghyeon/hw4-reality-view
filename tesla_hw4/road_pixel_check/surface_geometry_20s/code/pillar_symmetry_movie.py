"""Before/after physical calibration cuts, including both larger pillar seams.

The overview uses the historical 640x360 Cuts selection. Only the two zooms
extend the top source boundary to row 202 and use the camera road masks.
"""
import argparse
import json
from pathlib import Path
import subprocess

from compare_projection_cuts import (
    BG, CACHE, MODELS, ORDER, OUT, SEQ, Cuts, RegisteredFloor, cv2, font,
    imageio_ffmpeg, inview, labels, np, open_sources, points, project,
)
from PIL import Image, ImageDraw

WORK = CACHE / 'pillar_symmetry'
NAME = 'pillar_symmetry_20s'
SIZE = 1296, 1080
PANELS = (5, 651)
SAMPLES = (32, 79, 173, 255, 394, 515)


class PillarCuts(Cuts):
    """Reuse the same projector, masks, priority and cropping on both sides."""
    def __init__(self, drive, variants):
        self.d = drive
        self.maps = {}
        self.left = {}
        self.sides = tuple(range(len(variants)))
        crop = np.arange(360 * 640).reshape(360, 640)[116:250, :320].ravel()
        for side, models in enumerate(variants):
            for cam in ORDER:
                m = models[cam]
                if m.shape != (8,) or not np.isfinite(m).all():
                    raise ValueError(f'Invalid camera vector for {cam}')
                if side and np.array_equal(variants[0][cam], m):
                    self.maps[side, cam] = self.maps[0, cam]
                    if (0, cam) in self.left:
                        self.left[side, cam] = self.left[0, cam]
                    continue
                uv, z = project(m, points)
                u, v = uv.T
                idx = np.flatnonzero(inview & (z > .1) & (u > -80) & (u < 720)
                                     & (v > 145) & (v < 520))
                self.maps[side, cam] = self.extract(cam, idx, uv[idx], z[idx], points[idx, :2])
                if cam in ('front', 'left_pillar'):
                    valid = inview & (z > 1.2) & (u > 8) & (u < 631) & (v > 202) & (v < 405)
                    self.left[side, cam] = (uv[crop].reshape(134, 320, 2).astype('f'),
                                             valid[crop].reshape(134, 320))

    def panels(self, k, pics):
        views = self.render(k, pics, sides=self.sides)
        masks = {c: cv2.dilate((labels(k, c) == 6).astype('u1'), np.ones((5, 5), 'u1'))
                 for c in ('front', 'left_pillar')}
        result = []
        for side, (overview, right, count) in enumerate(views):
            left = np.full((134, 320, 3), BG, dtype='u1')
            # The frontal observation has priority, just as for the right crop.
            for cam in ('left_pillar', 'front'):
                grid, valid = self.left[side, cam]
                ok = valid & (cv2.remap(masks[cam], grid, None, cv2.INTER_NEAREST) > 0)
                img = cv2.remap(pics[cam], grid, None, cv2.INTER_LINEAR)
                left[ok] = img[ok]
            result.append((overview, left, right[6:140], count))
        return result


def layout(variants):
    canvas = Image.new('RGB', SIZE, (14, 20, 24))
    d = ImageDraw.Draw(canvas)
    for x, title, color, rig in zip(PANELS, ['보정 전   ·   기존 물리 캘리', '보정 후   ·   필러 대칭 제약'],
                                     ['#ffda91', '#96e5d7'], variants):
        def label(y, text, size, ink=color):
            d.text((x + 12, y), text, fill=ink, anchor='lm', font=font(size, True))
        label(22, title, 22)
        for cam, name, y in [('left_pillar', '왼쪽', 422), ('right_pillar', '오른쪽', 728)]:
            m = rig[cam]
            label(y, f'전방과 {name} 필러   ·   2배 확대', 18)
            d.text((x + 625, y), f'높이 {m[4]:.3f} m    하향각 {m[2]:.2f}°',
                   fill='#c1ced0', anchor='rm', font=font(17, False))
    d.text((16, 1047), '위는 6개 카메라의 노면 조각입니다. 아래 두 줄은 전방과 각 필러에서 관측한 노면의 표시 범위를 넓혔습니다.',
           fill='#b9c8ca', font=font(17, False), anchor='lm')
    return np.array(canvas)[:, :, ::-1].copy()


def compose(base, k, views):
    out = base.copy()
    for x, (overview, left, right, _) in zip(PANELS, views):
        out[44:404, x:x+640] = overview
        for y, img in [(442, left), (748, right)]:
            out[y:y+268, x:x+640] = cv2.resize(img, (640, 268), interpolation=cv2.INTER_LINEAR)
    stamp = f'{k/30:05.2f} s    /    HW4 #{SEQ[k]}'
    width = cv2.getTextSize(stamp, 0, .58, 1)[0][0]
    cv2.putText(out, stamp, (1278-width, 28), 0, .58, (213, 224, 230), 1, cv2.LINE_AA)
    return out


def run(path, probe):
    WORK.mkdir(exist_ok=True, parents=True)
    models = json.loads(path.read_text(encoding='utf-8-sig'))['models']
    variants = MODELS, {c: np.asarray(models[c], dtype=float) for c in ORDER}
    identical = all(np.array_equal(MODELS[c], variants[1][c]) for c in ORDER)
    base = layout(variants)
    temp = WORK / (NAME + '.partial.mp4')
    counts = []
    drive = RegisteredFloor()
    readers, encoder = {}, None
    try:
        readers = open_sources()
        renderer = PillarCuts(drive.drive, variants)
        reference = Cuts(drive.drive) if probe else None
        if not probe:
            encoder = subprocess.Popen([
                imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
                '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{SIZE[0]}x{SIZE[1]}',
                '-r', '30', '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '4',
                '-preset', 'veryfast', '-crf', '14', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str(temp)], stdin=subprocess.PIPE)
        for k in SAMPLES if probe else range(len(SEQ)):
            pics = {c: reader.read(int(SEQ[k])) for c, reader in readers.items()}
            views = renderer.panels(k, pics)
            if probe:
                overview, close, _ = reference.render(k, pics, (0,))[0]
                assert np.array_equal(overview, views[0][0])
                assert np.array_equal(close[6:140], views[0][2])
                if identical:
                    assert all(np.array_equal(a, b) for a, b in zip(*views))
            counts.append([v[-1] for v in views])
            shown = compose(base, k, views)
            if k in SAMPLES:
                prefix = 'probe' if probe else 'paired'
                assert cv2.imwrite(str(WORK / f'{prefix}_{k}.png'), shown)
            if encoder:
                encoder.stdin.write(memoryview(shown))
            if probe or k % 100 == 0:
                print(k, np.array(counts[-1]).tolist(), flush=True)
    finally:
        drive.close()
        for reader in readers.values():
            reader.cap.release()
        if encoder:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('ffmpeg encoding failed')
    if not probe:
        a = np.asarray(counts)
        assert a.shape == (600, 2, 6) and np.all(a.sum(axis=0) > 0)
        np.save(WORK / 'crop_pixel_counts.npy', a)
        OUT.mkdir(exist_ok=True, parents=True)
        temp.replace(OUT / (NAME + '.mp4'))
        (OUT / (NAME + '.png')).write_bytes((WORK / 'paired_255.png').read_bytes())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    run(args.candidate, args.probe)
