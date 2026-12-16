"""Place the rigid pickup on the same photographed road as the pillar-side yellow line."""
import json

import numpy as np

from check_hw4_pickup_heading import SourceHeadingTrack
from hw4_vehicle_tracks20 import OBJECT_CAM
from pickup_contacts import CONTACTS, FRAMES
from pickup_track import project
from refit_hw4_public import ground
from render_hw4_pickup_road_lock import ANCHOR, DEST, ROOT, render, treads


OUTPUT = DEST/'hw4_chase_yellow_clearance_20s.mp4'


class PillarRoadTrack:
    def __init__(self):
        self.source = SourceHeadingTrack()
        self.wheelbase = self.source.wheelbase
        self.road_model = np.array(json.loads(
            (ROOT/'road_pass/side_road_projection.json').read_text())['left_pillar']['model'])
        # Measure the small pickup reprojection bias in source pixels. Keep the
        # observed anchor exact and reserve neighboring exposures for validation.
        def error(seq):
            return CONTACTS['left_pillar'][seq][1] - self.pillar_uv(seq)
        self.bias = error(ANCHOR)
        fit = [s for s in FRAMES if s not in (414,416,418,426)]
        times = np.array(fit)-ANCHOR
        self.slope = times @ np.array([error(s)-self.bias for s in fit]) / (times@times)

    def pillar_uv(self,seq):
        center,orient = self.source.pose(seq)
        rear = treads(center,orient,self.wheelbase)[1]
        return project(OBJECT_CAM['left_pillar'],np.r_[rear,0])[0]

    def offset(self,seq):
        center,orient = self.source.pose(seq)
        rear = treads(center,orient,self.wheelbase)[1]
        uv = self.pillar_uv(seq)
        t = np.clip(seq,FRAMES[0],FRAMES[-1])-ANCHOR
        return ground(self.road_model,uv+self.bias+self.slope*t)-rear

    def pose(self,seq):
        center,orient = self.source.pose(seq)
        end = FRAMES[-1]
        if seq <= end:
            shift = self.offset(seq)
        else:
            # Continue the last derivative without projecting beyond the pillar's FOV.
            distance = seq-end
            shift = self.offset(end) + (self.offset(end)-self.offset(end-2)) * (
                3 * np.tanh(distance/6))
        return center+shift,orient


if __name__=='__main__':
    render(PillarRoadTrack(),OUTPUT)
