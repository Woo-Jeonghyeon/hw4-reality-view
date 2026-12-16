"""An observation with little angular support is weak evidence for moving a Gaussian.
This affects learning only. The splat format, loss renderer and display path do not change.
"""
import os
from functools import lru_cache
import render
from gpu import Module,here
def install(amount,edge=0.):
    if not 0.<amount<=1.:raise ValueError(amount)
    @lru_cache(maxsize=1)
    def build():
        src=(here/'splat.cu').read_text(encoding='utf-8-sig')
        marker='float denom=1.f/(.20f+h.vis);'
        assert src.count(marker)==1
        # Compute projected footprint excluding the antialias term. Long, edge-on
        # splats cannot constrain depth from a distant view. The actual measured
        # contribution also falls off at occlusions. Keep a nonzero update floor.
        add="""
        V A=rd(p+3),B=rd(p+6);
        float ax=dot(jx,A),ay=dot(jy,A),bx=dot(jx,B),by=dot(jy,B);
        float area=fabsf(ax*by-bx*ay);
        float reliability=(area/(.75f+area))*(h.vis/(.30f+h.vis));
        float speed=1.f-ADAPT*(1.f-reliability);
        """
        src=src.replace(marker,add+marker)
        src=src.replace('float v=g[j]*denom;', 'float v=g[j]*denom*speed;')
        src=src.replace('p[j]-=lr*rate*a*rsqrtf(b+1.e-10f);','p[j]-=lr*rate*speed*a*rsqrtf(b+1.e-10f);')
        flags=('#define LIMITED 1\n' if os.getenv('RIG_LIMIT')=='1' else '')+('#define STRAIGHT 1\n' if render.straight else '')
        if edge:
            assert 0<edge<=3
            # Increase the influence of textured positive pixels. Classification
            # holes at boundaries do not count as an RGB gradient.
            before='    float T=1.f;'
            assert src.count(before)==1
            extra="""
            float gain=1.f;
            if(valid && u>=2 && u+2<W && v>=2 && v+2<H){
                uchar4 l=target[pixel-2], r=target[pixel+2];
                uchar4 t=target[pixel-2*W], b=target[pixel+2*W];
                float dx=(l.w==1 && r.w==1)?fabsf(float(l.y)-r.y):0.f;
                float dy=(t.w==1 && b.w==1)?fabsf(float(t.y)-b.y):0.f;
                gain+=EDGE*fminf(1.f, (dx+dy)/80.f);
            }
            dc=mul(dc,gain);
            da*=gain;
            """
            src=src.replace(before,extra+before)
            flags+=f'#define EDGE {edge:.6f}f\n'
        return Module(flags+f'#define ADAPT {amount:.7f}f\n'+src)
    render.kernel=build
