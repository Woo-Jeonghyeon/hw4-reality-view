"""Compare observed photographic road texels with the fixed 640x360 GS chase replay."""
import json
import subprocess

from hw4_final_calibration_gs import FinalDrive, BASELINE, initial, observed, outlines, session
from hw4_ground_spacing import SOURCE
from hw4_lane_fragments import OUTPUT as PREVIOUS, dark_dips
from hw4_marking_preservation import TimeChecks
from hw4_ground_spacing_metrics import stripe_amplitude
from gaussian_view import Renderer
from render_hw4_full_overlap import screen_surface
import cv2
import imageio_ffmpeg
import numpy as np

OUTPUT = SOURCE.with_name(SOURCE.name + "_photo_road")
CELL = .04
GROUND, VISIBLE = screen_surface()


class RoadTexture:
    def __init__(self, drive):
        path = drive.pos[np.array(drive.ids) - drive.first]
        self.origin = path.min(axis=0) - 55
        width, height = np.ceil((path.max(axis=0) + 55 - self.origin) / CELL).astype(int) + 1
        self.score = np.zeros((height, width), "f")
        self.color = np.zeros((height, width, 3), np.uint8)
        self.counts = {cam: 0 for cam in drive.cams}
        self.depth = session("depth_v2_small_int8.onnx")
        self.segment = session("yolov8n-seg.onnx")

    def source_world(self, cam, s, world, pos, rot):
        return world

    def store(self, cam, region, grid, image, inside, quality):
        take = inside & (quality > self.score[region]*1.05)
        if take.any():
            photo = cv2.remap(image, grid, None, cv2.INTER_LINEAR)
            self.score[region][take] = quality[take]
            self.color[region][take] = photo[take]
            self.counts[cam] += int(take.sum())

    def observe(self, drive, cam, s):
        image = drive.frame(cam, s)
        if image is None:
            return
        view = drive.view(cam, s)
        valid, _ = observed(self.segment, image)
        seed = initial(view, image, valid, self.depth, 4, drive.uv)
        if seed is None:
            return
        floor = seed[np.abs(seed[:, 2]) < 1e-5, :3]
        if not len(floor):
            return
        uv = np.rint(view.project(floor)[0]).astype(int)
        support = np.zeros((90, 160), np.uint8)
        support[uv[:, 1] // 4, uv[:, 0] // 4] = 255
        support = cv2.resize(support, (640, 360), interpolation=cv2.INTER_NEAREST)
        support = cv2.erode(support, np.ones((5, 5), np.uint8))
        support[~valid] = 0
        # A small margin includes the calibrated pillar and repeater offsets.
        lo = np.maximum(0, np.floor((floor[:, :2].min(0)-2-self.origin)/CELL).astype(int))
        hi = np.minimum(self.score.shape[::-1], np.ceil((floor[:, :2].max(0)+2-self.origin)/CELL).astype(int))
        x = self.origin[0] + np.arange(lo[0], hi[0])*CELL
        pos = drive.pos[s-drive.first]
        rot = drive.world_axes(s)[:2, :2]
        for y0 in range(lo[1], hi[1], 96):
            y1 = min(y0+96, hi[1])
            y = self.origin[1] + np.arange(y0, y1)*CELL
            world = np.stack(np.broadcast_arrays(x[None, :], y[:, None]), -1)
            shape = world.shape[:2]
            sampled = self.source_world(cam, s, world.reshape(-1, 2), pos, rot)
            xyz = np.column_stack((sampled, np.zeros(world.size//2)))
            pixels, z = view.project(xyz)
            if cam in drive.floor_cams:
                local = (xyz[:, :2]-pos) @ rot
                raw = drive.floor_uv(cam, s, local)
                model = drive.models[cam]
                distorted = (raw - [319.5, 207.5])/model[0]
                denom = 1-model[5]*(distorted**2).sum(axis=1)
                pixels = view.center + view.focal*distorted/np.maximum(.01, denom[:, None])
            grid = pixels.reshape(*shape, 2).astype("f")
            inside = cv2.remap(support, grid, None, cv2.INTER_LINEAR) == 255
            if not inside.any():
                continue
            # Prefer near, well-resolved observations away from lens/image boundaries.
            radius = np.sum(((pixels-view.center)/view.focal)**2, axis=1)
            quality = (1/(np.maximum(z, 1)**2*(1+radius))).reshape(shape)
            region = np.s_[y0:y1, lo[0]:hi[0]]
            self.store(cam, region, grid, image, inside & (z.reshape(shape)>1), quality)

    def draw(self, drive, s, base, foreground, ego):
        world = GROUND[:, :, :2] @ drive.world_axes(s)[:2, :2].T + drive.pos[s-drive.first]
        grid = ((world-self.origin)/CELL).astype("f")
        photo = cv2.remap(self.color, grid, None, cv2.INTER_LINEAR)
        # Require all bilinear neighbours to have a real camera observation.
        valid = cv2.remap((self.score > 0).astype("f"), grid, None, cv2.INTER_LINEAR) > .9999
        weight = (valid & VISIBLE & ~ego)*(1-foreground)
        result = np.rint(base+(photo.astype("f")-base)*weight[:, :, None]).astype(np.uint8)
        return result, int(np.count_nonzero(weight>.5))


def main():
    OUTPUT.mkdir(exist_ok=True)
    drive = FinalDrive(2)
    texture = RoadTexture(drive)
    renderer = Renderer()
    with np.load(SOURCE/"model.npz") as data:
        scene, keys, counts = (data[k] for k in ("gaussians", "frames", "prefix_sizes"))
    # On a downward ray, elevated scene elements occlude the ground plane.
    raised = scene[:, 2] > .16
    cumulative = np.cumsum(raised)[counts-1]
    objects = scene[raised].copy()
    objects[:, 9:12] = 1
    del scene
    ego = np.zeros((360, 640), np.uint8)
    cv2.fillConvexPoly(ego, outlines()[1], 1)
    ego = cv2.dilate(ego, np.ones((3, 3), np.uint8)).astype(bool)
    old = cv2.VideoCapture(str(PREVIOUS/"hw4_lane_fragments_20s.mp4"))
    reference = cv2.VideoCapture(str(BASELINE))
    out = OUTPUT/"hw4_road_texture_ab_20s.mp4"
    temp = out.with_suffix(".partial.mp4")
    args = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", "1280x400", "-r", "18", "-i", "-", "-c:v", "libx264", "-crf", "15", "-pix_fmt",
            "yuv420p", "-movflags", "+faststart", str(temp)]
    checks = TimeChecks()
    rows = []
    with subprocess.Popen(args, stdin=subprocess.PIPE) as writer:
        try:
            for i, s in enumerate(drive.ids[::2]):
                k = keys.searchsorted(s, side="right")-1
                if keys[k] == s:
                    for cam in drive.cams:
                        texture.observe(drive, cam, s)
                ok, prior = old.read()
                rok, ref = reference.read()
                if not (ok and rok):
                    raise EOFError(i)
                base = prior[43:403, 640:1280]
                eye, aim, _, _ = drive.chase(s)
                occ = renderer.draw(objects[:cumulative[k]], eye, aim, 737, background=(0,0,0))
                foreground = cv2.resize(occ[:, :, 0], (640, 360), interpolation=cv2.INTER_AREA)/255
                after, area = texture.draw(drive, s, base, foreground, ego)
                checks.frame(i, ref, base, after)
                rows.append([i, area, *[int((dark_dips(im)[166:227,340:394]>12).sum()) for im in (base,after)],
                             *[stripe_amplitude(im) for im in (base,after)]])
                panel = np.zeros((400, 1280, 3), np.uint8)
                for x, label, im in ((0, "GS road", base), (640, "Observed road texture", after)):
                    panel[40:, x:x+640] = im
                    cv2.putText(panel, label, (x+12, 28), cv2.FONT_HERSHEY_SIMPLEX, .75, (235,235,235), 1, cv2.LINE_AA)
                cv2.putText(panel, f"{i/18:.2f} s", (1160,28), cv2.FONT_HERSHEY_SIMPLEX,.7,(230,230,230),1,cv2.LINE_AA)
                writer.stdin.write(panel.tobytes())
                if i in (126,216,306):
                    cv2.imwrite(str(OUTPUT/f"comparison_{i//18}s.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY,95])
                if i%45 == 0:
                    print("Frame", i, "photographic road pixels", area, flush=True)
        finally:
            writer.stdin.close()
            old.release()
            reference.release()
            drive.close()
    if writer.returncode or len(rows)!=360:
        raise RuntimeError("Incomplete movie")
    temp.replace(out)
    checks.save(OUTPUT)
    (OUTPUT/"coverage_and_fragments.json").write_text(json.dumps(dict(
        cell_m=CELL, accepted_texel_updates=texture.counts,
        fields=["frame","photo_pixels","dark_old","dark_new","bands_old","bands_new"],rows=rows)))


if __name__ == "__main__":
    main()
