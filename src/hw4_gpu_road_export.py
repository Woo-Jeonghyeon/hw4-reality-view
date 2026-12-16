"""Bake time-indexed photographic road tiles and 4px road splats in the same COLMAP frame."""
import base64
import gzip
import json
import os
import shutil
import argparse
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"

from hw4_colmap_gaussians import COLMAP, SEQS, inputs, cv2, np
from hw4_photo_exposure_optimized import RefinedTexture
from hw4_photo_lane_registration import measure
from hw4_photo_road import CELL

OUT = COLMAP / "gpu_road_view"
TILE = 256


def lane_segments(paths, pos, rotation):
    segments=[]
    for line in paths:
        breaks=np.flatnonzero(np.linalg.norm(np.diff(line,axis=0),axis=1)>.6)+1
        for part in np.split(line,breaks):
            if len(part)<2:continue
            simple=cv2.approxPolyDP(part.astype("f"),.045,False).reshape(-1,2)
            world=simple@rotation.T+pos
            segments.extend(np.column_stack([world[:-1],world[1:]]).round(3).tolist())
    return segments


def export_playback(directory=OUT, pillar_transform=None):
    from gs_drive_inputs import HW, duckdb
    from hw4_sfm_trajectory import indices, rotations
    from validate_hw4_next20_yellow import Reader, detect
    table=np.loadtxt(COLMAP/"trajectory.csv",delimiter=",",skiprows=1)
    np.testing.assert_array_equal(table[:,0],SEQS)
    ticks=np.arange(600)*36/30+SEQS[0]
    samples=np.floor(ticks).astype(int)
    rows=duckdb.sql("select frame_seq_no,vehicle_speed_mps,heading_change_deg from read_parquet(?) where clip_id='clip_00' and frame_seq_no between ? and ? order by frame_seq_no",
                    params=[str(HW/"data/telemetry.parquet"),int(SEQS[0]),int(np.ceil(ticks[-1]))]).fetchall()
    seq,speed,heading=np.asarray(rows).T
    np.testing.assert_array_equal(seq,np.arange(SEQS[0],np.ceil(ticks[-1])+1))
    yaw=np.unwrap(np.deg2rad(heading))
    displacement=rotations(yaw)[:,:,1]*speed[:,None]/36
    displacement[0]=0
    native=np.column_stack((np.cumsum(displacement,axis=0),yaw))
    fixed=table[:,4:7].copy()
    fixed[:,2]=np.unwrap(fixed[:,2])
    # Keep the measured between-exposure motion and anchor it at each COLMAP pose.
    for axis in range(3):
        residual=fixed[:,axis]-np.interp(SEQS,seq,native[:,axis])
        native[:,axis]+=np.interp(seq,SEQS,residual)
    pose=np.column_stack([np.interp(ticks,seq,axis) for axis in native.T])
    maps=indices()
    reader=Reader("left_pillar",maps["left_pillar"])
    corridors=[]
    try:
        for sample in samples:
            if sample not in reader.mapping:
                corridors.append([])
                continue
            pos=native[sample-int(seq[0])]
            paths=detect(reader.read(sample),"left_pillar")
            if pillar_transform is not None:
                paths=[pillar_transform(path) for path in paths]
            segments=lane_segments(paths,pos[:2],rotations(pos[None,2])[0])
            if len(segments)>64:raise ValueError(f"Shader lane limit at {sample}")
            corridors.append(segments)
    finally:
        reader.cap.release()
    # The chase camera moves at display time. A source comparison uses the
    # exposure of the image selected for that display frame.
    source_poses=native[samples-int(seq[0])]
    data=dict(fps=30,sourceSeq=samples.tolist(),poses=pose.tolist(),
              sourcePoses=source_poses.tolist(),lines=corridors)
    dest=directory/"playback_30.js"
    temp=dest.with_suffix(".tmp")
    temp.write_text("window.drivePlayback="+json.dumps(data,separators=(",",":"))+";",encoding="ascii")
    temp.replace(dest)
    print("600 timestamps; native exposures per camera:",{c:sum(s in mapping for s in samples) for c,mapping in maps.items()})


def lane_corridors():
    # Feather the handoff around existing paint geometry. The preceding pillar
    # exposure is separate from the exposure used by the 4px agreement check.
    from hw4_sfm_trajectory import indices, rotations
    from validate_hw4_next20_yellow import Reader, detect
    trajectory=np.loadtxt(COLMAP/"trajectory.csv",delimiter=",",skiprows=1)
    np.testing.assert_array_equal(trajectory[:,0],SEQS)
    reader=Reader("left_pillar",indices()["left_pillar"])
    corridors=[[]]
    try:
        for i,s in enumerate(SEQS[1:],1):
            pos=(trajectory[i-1,4:6]+trajectory[i,4:6])*.5
            angle=np.interp(s-1,SEQS,np.unwrap(trajectory[:,6]))
            rotation=rotations(np.array([angle]))[0]
            corridors.append(lane_segments(detect(reader.read(s-1),"left_pillar"),pos,rotation))
    finally:reader.cap.release()
    assert len(corridors)==360 and max(map(len,corridors))<=64
    return corridors


def install_viewer():
    root = Path(__file__).resolve().parent
    template = (root/"hw4_orbit_template.html").read_text(encoding="utf-8")
    worker = template.split('<script id="sort" type="text/plain">',1)[1].split('</script>',1)[0]
    shaders = template[template.index('const vert='):template.index('const dot=')]
    (OUT/"splat_shader.js").write_text(shaders + "\nconst sortSource=" + json.dumps(worker) + ";", encoding="utf-8")
    support = OUT/"photo_lane_support.json"
    template = (root/"hw4_gpu_road_view.html").read_text(encoding="utf-8")
    regions = support.read_text() if support.exists() else "[]"
    stamp = OUT/"pillar_overlay.json"
    guard = OUT/"transition_lanes.json"
    if not guard.exists():
        guard.write_text(json.dumps(lane_corridors(),separators=(",",":")))
    page = OUT/"index.html"
    tmp = page.with_suffix(".partial")
    tmp.write_text(template.replace("/*LANE_SUPPORT*/[]", regions).replace(
        "/*PILLAR_OVERLAY*/null",stamp.read_text() if stamp.exists() else "null").replace(
        "/*TRANSITION_LANES*/[]",guard.read_text()),encoding="utf-8")
    tmp.replace(page)
    shutil.copyfile(root/"hw4_road_server.cjs", OUT/"viewer_server.cjs")
    (OUT/"open_viewer.cmd").write_text(
        '@echo off\nsetlocal\n'
        'node "%~dp0viewer_server.cjs" --local-assets --ensure-running\n'
        'if errorlevel 1 (\n  echo Could not open the HW4 viewer.\n  pause\n  exit /b 1\n)\n'
        'set "viewerUrl=http://127.0.0.1:8766/index.html"\n'
        'if exist "%ProgramFiles%\\Google\\Chrome\\Application\\chrome.exe" (\n'
        '  start "" "%ProgramFiles%\\Google\\Chrome\\Application\\chrome.exe" "%viewerUrl%"\n'
        ') else (\n  start "" msedge "%viewerUrl%"\n)\n',encoding="ascii")


def write_script(name, variable, value, directory=OUT):
    dest = directory / name
    tmp = dest.with_suffix(".part")
    tmp.write_text(f"{variable}=" + json.dumps(value, separators=(",", ":")) + ";", encoding="utf-8")
    tmp.replace(dest)


def export_tiles(drive, keys, atlas, directory):
    # Include one texel from neighbouring tiles for seamless bilinear sampling.
    previous = {}
    for i, s in enumerate(keys):
        owner_from = atlas.next_owner
        for cam in dict.fromkeys(["front", *drive.cams]):
            atlas.observe(drive, cam, s)
        ys, xs = np.nonzero(atlas.owner >= owner_from)
        assert len(xs), f"Empty observation {s}"
        ny, nx = atlas.score.shape
        dirty = set()
        for dx, dy in ((-1,-1),(-1,1),(1,-1),(1,1)):
            cells = (np.clip(ys+dy,0,ny-1)//TILE)*65536 + np.clip(xs+dx,0,nx-1)//TILE
            dirty.update(np.unique(cells).tolist())
        changes = {}
        for token in sorted(dirty):
            ty, tx = divmod(token,65536)
            x, y = tx*TILE, ty*TILE
            xx = np.clip(np.arange(x-1,x+TILE+1),0,nx-1)
            yy = np.clip(np.arange(y-1,y+TILE+1),0,ny-1)
            region = np.ix_(yy,xx)
            tile = np.dstack((atlas.color[region], (atlas.score[region]>0).astype("u1")*255))
            ok, buf = cv2.imencode(".png",tile,[cv2.IMWRITE_PNG_COMPRESSION,2])
            assert ok
            key = f"{tx},{ty}"
            changes[key] = base64.b64encode(buf).decode("ascii")
            previous[key] = i
        write_script(f"tiles_{i:02d}.js",f"window.roadTiles[{i}]",changes, directory)
        # A version map supports direct seeks in either direction.
        write_script(f"map_{i:02d}.js",f"window.roadMaps[{i}]", dict(tiles=previous,
                     origin=atlas.origin.tolist(), cell=CELL, tile=TILE), directory)
        print(f"Key {i+1}/40, {len(previous)} observed tiles",flush=True)


def export(*, splats_only=False):
    OUT.mkdir(exist_ok=True)
    install_viewer()
    cv2.setNumThreads(2)
    drive, scene, keys, counts = inputs()
    try:
        with np.load(COLMAP/"asphalt_footprint/asphalt_patch.npz") as patch:
            scene[np.ix_(patch["indices"], patch["columns"])] = patch["values"]
        with np.load(COLMAP/"selective_2px/extra.npz") as extra:
            np.testing.assert_array_equal(keys, extra["keys"])
            extra_counts, additions = extra["counts"], extra["gaussians"]
        groups = []
        for group in (np.split(scene,counts[:-1]), np.split(additions,extra_counts[:-1])):
            groups.append([rows[np.abs(rows[:,2]) < .015] for rows in group])
        ordered = [np.concatenate(pair) for pair in zip(*groups,strict=True)]
        sizes = np.cumsum([len(points) for points in ordered])
        points = np.concatenate(ordered)
        print("Ground splats: base", sum(map(len,groups[0])), "extra", sum(map(len,groups[1])), flush=True)
        del groups, ordered
        packed = np.empty(len(points), dtype=[("xyz","<f4",3),("axes","<f2",6),("rgba","u1",4)])
        packed["xyz"], packed["axes"] = points[:, :3], points[:, 3:9]
        packed["rgba"] = np.rint(np.clip(points[:, 9:13], 0, 1)*255)
        route = [[*drive.pos[s-drive.first],drive.yaw[s-drive.first],
                  int(sizes[keys.searchsorted(s, side="right")-1])] for s in SEQS]
        write_script("splats.js","window.roadScene",dict(route=route, packed=base64.b64encode(
            gzip.compress(packed.tobytes(), compresslevel=2, mtime=0)).decode("ascii")))
        del scene, points, packed
        if splats_only:
            return
        fits, _, _ = measure(drive)
        atlas = RefinedTexture(drive, fits)
        export_tiles(drive, keys, atlas, OUT)
    finally:
        drive.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--splats-only", action="store_true")
    parser.add_argument("--playback-30", action="store_true")
    args=parser.parse_args()
    if args.playback_30:
        export_playback()
    else:
        export(splats_only=args.splats_only)
