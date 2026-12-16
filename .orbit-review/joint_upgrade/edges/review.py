"""Check that improving the ground does not sacrifice thin structures or increase layer leakage."""
from inspect_scene import *
sys.path.insert(0,str(U/'geometry'))
import vertical_eval as ve
from collections import defaultdict
def run(tags):
    num,sel,checksum=ve.sources(raw_views('val'))
    out={}
    crops=defaultdict(list)
    for tag in tags:
        m=model(tag)[:BUDGET].copy()
        sc=renderer.Scene(m,False)
        rows=ve.score(sel,lambda k,c,r,s:render8(sc,k,c),tag,crops)
        sc.close()
        summary=ve.aggregate(rows)
        out[tag]=summary
        print(tag,[(g,summary[g]['supported_pct'],summary[g]['paired_edge_pct'],summary[g]['flank_on_pct']) for g in ['trunk_all','bright_all']],flush=True)
    save_json(D/('thin_'+tags[-1]+'.json'),out)
if __name__=='__main__':run(sys.argv[1:])
