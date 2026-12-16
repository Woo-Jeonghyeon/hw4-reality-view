"""Rebuild the right road on the existing six-camera joint viewer.

From the project root, with the 20 s clip, levelled.npz, observed_surface and
the original calibration in place:
    python tesla_hw4/road_pixel_check/surface_geometry_20s/code/right_build.py
    node tesla_hw4/road_pixel_check/surface_geometry_20s/code/capture_viewer.mjs --lane-pass laneFusion rightRoad
    python tesla_hw4/road_pixel_check/surface_geometry_20s/code/right_build.py --report
    node tesla_hw4/road_pixel_check/surface_geometry_20s/code/capture_viewer.mjs --check-lanes

Only export() writes the viewer asset. The image evidence for the new pass is
collected in increasing exposure order. All poses, joint GS, the previous
photo atlas and road heights are supplied by the unchanged offline experiment.
"""
from right_road import RDIR,rectified
from right_marks import marks
from right_correspondence import matched
from right_warp import corrections
from right_guide import guides
from right_texture import make_texture
from right_seam import adjust
from right_retain import retain
from right_pack import publish
from pathlib import Path
import sys


def export(verify_only=False):
    rectified()
    marks(True);matched(True);corrections(True);guides(True)
    # These are forward distances in the moving car frame, not route locations.
    # Strong perspective foreshortening needs more correction at longer range.
    make_texture('far_side',9.,1.,1.,1.,.65,.92,1.20)
    make_texture('middle_side',6.4,.63,1.,1.,.60,.10,1.05)
    make_texture('near_side',3.7,0.,0.,1.,0.,0.,.91)
    prev=None
    for src,lead in [('far',9.),('middle',6.4),('near',3.7)]:
        prev=adjust(src+'_side',src+'_registered',lead,prev,.28,.93)
    retain()
    publish(['far_registered','middle_registered','right_near'],verify_only)


def report():
    import right_eval,right_gaps,right_temporal,right_compare,right_movie
    import lane_white,lane_metrics
    from right_report import save
    refs=lane_metrics.independent()
    white=lane_white.locate()
    for name in ['laneFusion','rightRoad']:
        right_eval.evaluate(name)
        right_gaps.check(name)
        right_temporal.measure(name)
        lane_white.score(name,white)
        lane_metrics.score(name,refs)
    right_compare.common();right_compare.height_check()
    right_movie.make()
    save()


if __name__=='__main__':
    if '--report' in sys.argv:report()
    else:export('--verify-rebuild' in sys.argv)
