"""Associate only the same measured solid stripe across successive photographs."""
from right_road import *
from right_seam import planes,identify
import base64


def register(first,old,second,current,step):
    difference=second-first
    accepted=(old>0)&(current>old)&np.isfinite(difference)&(abs(difference)*step<.37)
    a=np.zeros((len(first),4),'<f4')
    a[accepted]=np.c_[second[accepted],difference[accepted],current[accepted],np.ones(accepted.sum())]
    return a


def flow_array(records,info):
    edges=[]
    for m,lead in zip(records,[9.,6.4,3.7]):
        x0,rgb,alpha,clock,ix=planes(m)
        edges.append(identify(m,x0,rgb,alpha,clock,lead))
    u0,v0,w0,h0=info['grid']
    h=info['shape'][1]
    result=np.zeros((2,(h+255)//256*256,4),'<f4')
    for i in (0,1):
        a=register(*edges[i],*edges[i+1],info['step'])[v0:v0+h]
        valid=a[:,3]>0
        a[valid,0]-=u0
        if not np.all((a[valid,2].astype(int)-1)%3!=1):raise ValueError('Held out time')
        result[i,:h]=a
    return result


def encode_flow(records,info):
    a=flow_array(records,info)
    print('Registered edge sections',np.sum(a[:,:,3]>0,axis=1),flush=True)
    return base64.b64encode(a.tobytes()).decode('ascii')
