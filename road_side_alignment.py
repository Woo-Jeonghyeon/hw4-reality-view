"""Constrain the two side views to the shared crosswalk and longitudinal lines."""
import numpy as np
from scipy.optimize import least_squares
from refit_hw4_public import ground
from pickup_track import POSES, project

CHECK={
    'right_pillar':[(402,[(22,280),(77,252),(131,223)],[(274,379),(271,290),(277,224)]),
                    (414,[(240,404),(275,314),(305,225)],[(612,303),(539,262),(465,225)])],
    'left_pillar':[(392,[(120,242),(227,257),(309,272)],[(26,261),(99,313),(208,375)]),
                   (376,[(189,236),(328,244),(470,251)],[(112,256),(269,282),(457,301)])]}

def refine(cameras,axes,cross,observations,yellow,dash,far_y):
    stats={};result={}
    for cam,seq,a,b in observations[1:]:
        prior=cameras[cam];scales=np.array([4.0,3.0,2.0,.18])
        def mapped(m,s,pts):
            pos,rot=POSES[s];return (ground(m,np.array(pts))@rot.T+pos)@axes.T
        def params(v):
            m=prior.copy();m[1:5]+=v*scales
            return m
        def cross_dist(m,rows):
            residuals=[]
            for s,p0,p1 in rows:
                for i,pts in enumerate([p0,p1]):
                    u,v=mapped(m,s,pts).T
                    residuals.extend((u-cross[0]-cross[1]*v-i*cross[2])/np.hypot(1,cross[1]))
            return np.array(residuals)
        def fun(v):
            m=params(v);d=cross_dist(m,[(seq,a,b)])
            if cam=="right_pillar":
                rail=mapped(m,450,[(31,250),(170,275),(450,301)])[:,1]-(2*dash-yellow)
            else:
                rail=mapped(m,462,[(95,339),(270,336),(385,322),(540,291)])[:,1]-far_y
            return np.r_[d/.17,rail/.28,v*.95]
        fitted=params(least_squares(fun,np.zeros(4),bounds=(-2,2),loss="soft_l1").x)
        result[cam]=fitted
        stats[cam]={'model':fitted.tolist(),'old':abs(cross_dist(prior,CHECK[cam])).tolist(),
                    'new':abs(cross_dist(fitted,CHECK[cam])).tolist()}
    return result,stats
