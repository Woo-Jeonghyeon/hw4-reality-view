"""Render the DashSplat Model 3 at the fixed ego pose in the registered HW4 clip."""
import csv
import json
import struct
from contextlib import ExitStack

import cv2
import numpy as np

from chase_car import Vehicle
from hw4_vehicle_tracks20 import BOXES, axes
from render_hw4_ego_mesh20 import run
from render_hw4_pickup_road_lock import TREAD_Z
from render_hw4_pickup_yellow_clearance import PillarRoadTrack
from render_hw4_vehicle_review20 import (
    DEST, EYE, PICKUP, ROOT, SEQUENCES, SIDE, VIEW, PickupRenderer, RoadPlate,
    box_points, door_observation, door_texture, readers, source_mask, truck_mask, truck_model,
)


MODEL = ROOT / 'models/dashsplat-model3.glb'
OUTPUT = DEST / 'hw4_chase_model3_20s.mp4'
CREDIT = ('2024 Tesla Model 3 by RBLXSupercars, CC BY 4.0, via DashSplat. '
          'https://sketchfab.com/3d-models/2024-tesla-model-3-fd22be415215453693d67e33aa7812d0')
WHEELS = {'wheel_fl': 'WheelFrontL', 'wheel_fr': 'WheelFrontR',
          'wheel_rl': 'WheelRearL', 'wheel_rr': 'WheelRearR'}


def model3_mesh(path, **_):
    blob = path.read_bytes()
    size, = struct.unpack_from('<I', blob, 12)
    doc = json.loads(blob[20:20+size])
    raw = memoryview(blob)[28+size:]

    def array(index):
        acc = doc['accessors'][index]
        view = doc['bufferViews'][acc['bufferView']]
        dtype = np.dtype({5122:'<i2', 5123:'<u2', 5125:'<u4', 5126:'<f4',
                          5121:'u1', 5120:'i1'}[acc['componentType']])
        dim = {'VEC3':3, 'SCALAR':1}[acc['type']]
        data = np.ndarray((acc['count'], dim), dtype, raw,
                          view.get('byteOffset',0) + acc.get('byteOffset',0),
                          (view.get('byteStride', dim*dtype.itemsize), dtype.itemsize))
        if acc.get('normalized'):
            return np.maximum(data.astype('f') / np.iinfo(dtype).max, -1)
        return data

    # DashSplat's prepared GLB uses x forward, y left, z up, in metres.
    basis = np.array([[0,-1,0],[1,0,0],[0,0,1]], dtype='f')
    wheels, batches, wheel_rows = {}, [], []
    bounds = []
    for node in doc['nodes']:
        if 'mesh' not in node:
            continue
        wheel = WHEELS.get(node['name'])
        tires = []
        for prim in doc['meshes'][node['mesh']]['primitives']:
            attr = prim['attributes']
            pos = (array(attr['POSITION'])*node['scale'] + node['translation']) @ basis.T
            normal = (array(attr['NORMAL']) / node['scale']) @ basis.T
            indices = array(prim['indices']).ravel()
            mat = doc['materials'][prim['material']]
            name = mat['name']
            color = np.sqrt(mat.get('pbrMetallicRoughness',{}).get('baseColorFactor',[.19]*3)[:3])
            kind = 0
            if name == 'Paint_Color':
                color, kind = [.82,.85,.86], 1
            elif mat.get('alphaMode') == 'BLEND' or 'window' in name.lower():
                color, kind = [.055,.08,.10], 2
            elif name == 'Tail_Lamp':
                color, kind = [.60,.055,.045], 3
            elif name == 'Head_Lamp':
                color, kind = [.72,.78,.82], 1
            elif name == 'Tire1Mtl':
                color = [.075,.078,.08]
                tires.append(pos)
            data = np.zeros((len(indices),14),dtype='f')
            data[:,:3] = pos[indices]
            data[:,3:6] = normal[indices]
            data[:,6:9] = color
            data[:,9] = kind
            batches.append(data)
            bounds.extend([pos.min(0),pos.max(0)])
            if wheel:
                wheel_rows.append((wheel,data))
        if wheel:
            tread = np.vstack(tires)
            wheels[wheel] = (tread.min(0)+tread.max(0))/2
    lo, hi = np.min(bounds,axis=0), np.max(bounds,axis=0)
    origin = np.array([(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]])
    wheels = {wheel:p-origin for wheel,p in wheels.items()}
    for wheel, data in wheel_rows:
        data[:,10:13] = wheels[wheel]
        data[:,13] = 2 if 'Front' in wheel else 1
    vertices = np.vstack(batches)
    vertices[:,:3] -= origin
    return vertices,wheels


def render():
    cv2.setNumThreads(2)
    cv2.setRNGSeed(17)
    with (DEST/'tracks.csv').open() as f:
        budget = {int(r['seq']):r for r in csv.DictReader(f) if r['vehicle']=='budget'}
    track = PillarRoadTrack()
    params = PICKUP.copy()
    params[6] = track.wheelbase
    mesh = PickupRenderer(params)
    pickup_frames = {}
    for seq in SEQUENCES:
        if seq > 474:
            break
        center, orient = track.pose(seq)
        rgba = mesh.draw(np.r_[center,-TREAD_Z],orient,EYE,VIEW,int(seq))
        pickup_frames[seq] = cv2.resize(rgba,(640,360),interpolation=cv2.INTER_AREA)
    plate = RoadPlate()
    streams = readers()
    with ExitStack() as stack:
        for reader in streams.values():
            stack.callback(reader.cap.release)
        texture = None

        def overlay(seq,frame):
            nonlocal texture
            images = {cam:r.read(seq) for cam,r in streams.items()}
            obs,_ = door_observation(images['front'],seq)
            if texture is None:
                texture = door_texture(images['front'],obs)
            row = budget[seq]
            yaw = np.deg2rad(float(row['yaw_right_deg']))
            orient = axes(np.array([np.sin(yaw),np.cos(yaw)]))
            xy = np.array([float(row['rig_right_m']),float(row['rig_forward_m'])])
            truck = (xy,orient,box_points(xy,orient,2.48,7.4,3.2))
            masks = {'front':truck_mask(images['front'],truck[2],obs)}
            for cam in SIDE:
                masks[cam] = (source_mask(cam,int(seq)) if seq<=BOXES[cam][-1][0]
                              else np.zeros((416,640),np.uint8))
            plate.recover(frame,seq,images,{cam:cv2.dilate(mask,np.ones((9,9),np.uint8))
                                             for cam,mask in masks.items()})
            truck_model(frame,truck,texture)
            if seq in pickup_frames:
                rgba = pickup_frames[seq]
                frame = np.clip(frame*(1-rgba[:,:,3:]/255.)+rgba[:,:,2::-1],0,255).astype('uint8')
            if (seq-SEQUENCES[0])%180 == 0:
                print('Rendered exposure',seq,flush=True)
            return frame

        run(OUTPUT,lambda ctx:Vehicle(ctx,MODEL,mesh_loader=model3_mesh),overlay,CREDIT)


if __name__ == '__main__':
    render()
