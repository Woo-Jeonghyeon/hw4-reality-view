"""Export the two verified rig-relative tracks and their existing vehicle geometry."""
import base64
import csv
import json

from gs_drive_inputs import HW, cv2, np
from pickup_mesh import pickup_mesh
from render_hw4_model3 import PillarRoadTrack, TREAD_Z, door_observation, door_texture
from hw4_vehicle_tracks20 import readers

DEST = HW / "gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view"


def budget_mesh():
    vertices = []

    def face(points, rgb, uv=None):
        for i in range(1, len(points)-1):
            for j in (0, i, i+1):
                vertices.append([*points[j], *rgb, *(uv[j] if uv else [-1, -1])])

    for cy, width, length, low, high, bgr in [
        (2.65, 2.28, 1.98, .40, 2.66, (129,132,129)),
        (-.85, 2.48, 5.7, .68, 3.2, (173,174,167)),
        (0, 1.95, 6.9, .31, .69, (63,66,65)),
    ]:
        corners = np.array([[x*width/2, cy+y*length/2, z] for z in (low,high)
                            for x,y in ((-1,-1),(1,-1),(1,1),(-1,1))])
        for idx, light in [([0,1,5,4],.75),([1,2,6,5],.82),([2,3,7,6],.78),
                           ([3,0,4,7],.90),([4,5,6,7],1.06),([0,1,2,3],.62)]:
            face(corners[idx], np.array(bgr[::-1])*light/255)
    for sign in (-1,1):
        for axle in (-2.42,2.60):
            for radius, offset, gray in [(.43,0,.16),(.22,.013,.46)]:
                face([[sign*(1.12+offset),axle+radius*np.cos(a),.43+radius*np.sin(a)]
                      for a in np.arange(24)*np.pi/12], [gray]*3)
    face([[-1.15,-3.708,3.14],[1.15,-3.708,3.14],[1.15,-3.708,.91],[-1.15,-3.708,.91]],
         [1,1,1], [[0,0],[1,0],[1,1],[0,1]])
    return np.asarray(vertices, dtype="<f4")


def encode(data):
    return base64.b64encode(data).decode("ascii")


def main():
    track = PillarRoadTrack()
    source = json.loads((DEST/"playback_30.js").read_text().split("=",1)[1].rstrip(";\n"))
    with (HW/"vehicle_tracks20_contact/tracks.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["vehicle"] == "budget"]
    seq = np.array([int(r["seq"]) for r in rows])
    coords = np.array([[float(r[k]) for k in ("rig_right_m","rig_forward_m","yaw_right_deg")] for r in rows])
    coords[:,2] = np.unwrap(np.deg2rad(coords[:,2]))
    poses = {"budget": [], "pickup": []}
    for s in source["sourceSeq"]:
        poses["budget"].append([float(np.interp(s,seq,col)) for col in coords.T])
        if s <= 474:
            a = 372 + (s-372)//2*2
            b = min(a+2,474)
            mix = (s-a)/2
            p,axes = track.pose(a)
            q,other = track.pose(b)
            direction = (1-mix)*axes[1]+mix*other[1]
            poses["pickup"].append([*((1-mix)*p+mix*q),np.arctan2(*direction)])
        else:
            poses["pickup"].append(None)
    pickup = pickup_mesh(track.wheelbase)
    pickup[:,2] -= TREAD_Z
    light = .82+.18*np.abs(pickup[:,3:6]@np.array([-.34,-.54,.77]))
    body = np.column_stack((pickup[:,:3], pickup[:,6:9]*light[:,None],
                            np.full((len(pickup),2),-1))).astype("<f4")
    streams = readers()
    try:
        photo = streams["front"].read(372)
        door,_ = door_observation(photo,372)
        texture = door_texture(photo,door)
    finally:
        for reader in streams.values():
            reader.cap.release()
    data = dict(poses=poses, meshes=dict(budget=encode(budget_mesh().tobytes()),pickup=encode(body.tobytes())),
                door=encode(cv2.imencode(".png",texture)[1]))
    (DEST/"vehicle_tracks.js").write_text("window.vehicleTracks="+json.dumps(data,separators=(",",":"))+";")


if __name__ == "__main__":
    main()
