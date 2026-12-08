"""Prepare 24 Hz Comic 4 motion in travelling coordinates, with editable source provenance."""
from pathlib import Path
import json
import numpy as np
from capture import gauss, read_bvh, runs

SEED = 'seedance_full_curbs'
CLOSE = 'seedance_close_8688'
KLING = 'kling_full_curbs'
TAKES = {
    'aunt_walker_seedance': ('Aunt (Seedance 2.5 full curbs)', 'walker_seedance', SEED),
    'aunt_walker_seedance_8688': ('Aunt (Seedance 8688 + curb-down)', 'walker_8688', CLOSE),
    'aunt_walker_kling_curbs': ('Aunt (Kling-4 full curbs)', 'walker_kling', KLING),
}
# The IDs below are original BVH frame numbers, including the separate rest frame at zero.
CURBS = {SEED: ((29,0),(251,0)), CLOSE:(None,(179,0)), KLING:((37,1),(159,0))}
BONES={'UpperLeg':'UpLeg','LowerLeg':'Leg','Foot':'Foot','Toes':'ToeBase',
       'Shoulder':'Shoulder','UpperArm':'Arm','LowerArm':'ForeArm','Hand':'Hand'}
def smooth(t):
    t=np.clip(t,0,1)
    return t*t*t*(10+t*(-15+6*t))
def unit(q):
    return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-9)
def phase_floor(heights, intervals):
    a=np.arange(len(heights));floor=np.zeros_like(heights)
    levels=[np.median(heights[l:r+1]) for l,r in intervals]
    floor[:intervals[0][0]]=levels[0];floor[intervals[-1][1]:]=levels[-1]
    for (l,r),h in zip(intervals,levels):floor[l:r+1]=h
    for (_,r),(l,_),v,w in zip(intervals,intervals[1:],levels,levels[1:]):
        t=smooth((a[r:l+1]-r)/(l-r))
        floor[r:l+1]=v+(w-v)*t
    return floor
def read_take(directory,key):
    file=directory/(key+'_24fps.bvh')
    n,p,dt,m=read_bvh(file,rotations=True)
    assert abs(dt-1/24)<1e-6
    p=p[1:].copy();m=m[1:];j=n.index
    repairs=[]
    if key==SEED:
        # The reconstruction jumps vertically at frame 33, including the planted side.
        # A common body offset keeps the joint lengths and left/right relationship intact.
        acc=np.linalg.norm(np.diff(p[:,j('RightFoot')],n=2,axis=0),axis=1)*576
        f=30+np.argmax(acc[28:33])  # original BVH frame number
        if acc[f-2]>25:
            i=f-1
            delta=(p[i-1,j('RightFoot')]+p[i+1,j('RightFoot')])*.5-p[i,j('RightFoot')]
            p[i]+=delta
            repairs.append(dict(frame=int(f),ankle_acceleration_before_mps2=float(acc[f-2]),translation_mm=(delta*1000).tolist()))
    h=p[:,j('Hips')];xy=h[:,[0,2]]
    track=gauss(xy,16);F=unit(np.gradient(track,axis=0));L=F[:,::-1]*[1,-1]
    progress=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(track,axis=0),axis=1))]
    def project(x):
        return np.column_stack([np.sum((x[:,[0,2]]-track)*L,axis=1),x[:,1],
                                progress+np.sum((x[:,[0,2]]-track)*F,axis=1)])
    names=['Hips','Neck']+[b+'_'+s for s in 'LR' for b in BONES]
    raw=[j('Hips'),j('Neck')]+[j(side+BONES[b]) for side in ['Left','Right'] for b in BONES]
    q=np.stack([project(p[:,i]) for i in raw],axis=1)
    head=m[:,j('Head')][:,[0,2],2]
    gaze=np.degrees(np.arctan2((head*L).sum(1),(head*F).sum(1)))
    con=np.zeros((len(q),2))
    rows=[];ground=[];arms={}
    for si,(d,s) in enumerate(zip(['Left','Right'],'LR')):
        a,to=[p[:,j(d+b)] for b in ['Foot','ToeBase']]
        speed=lambda z: np.linalg.norm(np.gradient(z[:,[0,2]],axis=0),axis=1)*24
        iv=runs(np.minimum(speed(a),speed(to))<.37,4)
        floor=phase_floor(to[:,1],iv);ground.append(floor)
        for l,r in iv:
            con[l:r+1,si]=1
            mid=(l+r)//2
            rows.append(dict(side=s,first=int(l+1),last=int(r+1),s_m=float(q[mid,names.index('Foot_'+s),2]),sole_proxy_y_m=float(floor[mid])))
        for b in ['Foot','Toes']:
            q[:,names.index(b+'_'+s),1]-=floor
        sh,el,wr=[q[:,names.index(b+'_'+s)] for b in ('UpperArm','LowerArm','Hand')]
        u,v=unit(el-sh),unit(wr-el)
        arms[s]=dict(mean_flex_deg=float(np.degrees(np.arccos(np.clip((u*v).sum(1),-1,1))).mean()),
                     foreaft_wrist_p05_p95_m=np.percentile(wr[:,2]-sh[:,2],[5,95]).tolist())
    for i,b in enumerate(names):
        if b.split('_')[0] not in ('Foot','Toes'):
            q[:,i,1]-=gauss(np.mean(ground,axis=0),3.2)
    rows.sort(key=lambda r:(r['first'],r['s_m']))
    distances=[b['s_m']-a['s_m'] for a,b in zip(rows,rows[1:]) if b['side']!=a['side'] and b['first']!=1]
    stats=dict(source=key,animated_frames=len(q),root_route_m=float(q[-1,0,2]-q[0,0,2]),support_intervals=rows,
               new_strikes=sum(r['first']>1 for r in rows),median_step_m=float(np.median(distances)),
               lateral_pelvis_half_90pct_mm=float(np.ptp(np.percentile(q[:,0,0],[5,95]))*500),
               head_yaw_range_deg=np.round([gaze.min(),gaze.max()],2).tolist(),head_yaw_extreme_bvh_frame=int(np.argmax(abs(gaze))+1),
               source_head_yaw_deg=np.round(gaze,2).tolist(),curbs=CURBS[key],arms=arms,repairs=repairs)
    return names,q,con,gaze,stats

def prepare(directory,actor):
    family=TAKES[actor][2]
    takes={k:read_take(directory,k) for k in ([KLING] if family==KLING else [SEED,CLOSE])}
    # Each tuple specifies a chronological interval and the legal overlap search
    # window at its two ends. The intervals of each individual source are disjoint.
    if family==SEED:
        spec=[(CLOSE,(1,1),(90,105)),(SEED,(12,20),(324,329)),(CLOSE,(108,132),(169,169))]
    elif family==CLOSE:
        spec=[(SEED,(145,145),(211,229)),(SEED,(12,20),(90,106)),(CLOSE,(1,9),(230,233)),(SEED,(249,259),(336,336))]
    else:
        # Partition the late walkway at frame 285. The two disjoint pieces
        # supply the missing approach and mid-road steps. Every source frame
        # from 1 through 336 appears exactly once before crossfading.
        spec=[(KLING,(237,237),(283,283)),(KLING,(1,1),(113,113)),
              (KLING,(286,286),(334,334)),(KLING,(116,116),(236,236))]
    # Eight samples penalise position and velocity mismatch in the same support phase.
    width=3 if family==KLING else 8;names=takes[family][0];j=names.index
    links=[j(b+'_'+s) for s in 'LR' for b in ['Foot','Toes','LowerLeg','LowerArm','Hand']]
    cuts=[];joins=[]
    for (k,_,(a,b)),(v,(c,d),_) in zip(spec,spec[1:]):
        A,ca=takes[k][1:3];B,cb=takes[v][1:3]
        def feat(p):
            return (p[:,links]-p[:,0,None])
        ac,bc=feat(A),feat(B)
        def cost(i,t):
            dif=ac[i:i+width]-bc[t:t+width]
            return float(np.mean(dif**2)+12*np.mean(np.diff(dif,axis=0)**2)+.009*np.mean(abs(ca[i:i+width]-cb[t:t+width])))
        score,i,t=min((cost(i,t),i,t) for i in range(a-1,b) for t in range(c-1,d))
        cuts.append((i,t));joins.append(dict(from_take=k,to_take=v,from_frame=i+1,to_frame=t+1,frames=width,cost=score))
    portions=[];prev=0
    for k,(key,first,last) in enumerate(spec):
        a=cuts[k-1][1] if k else first[0]-1
        b=cuts[k][0]+width if k<len(cuts) else last[0]
        _,q,c,g,_=takes[key]
        if k:
            q=q.copy()
            q[:,:,2]+=np.mean(portions[-1][1][-width:,0,2]-q[a:a+width,0,2])
        portions.append((key,q[a:b].copy(),c[a:b],g[a:b],np.arange(a+1,b+1)))
    q=portions[0][1];c=portions[0][2];g=portions[0][3]
    provenance=[[(portions[0][0],int(i),1.)] for i in portions[0][4]]
    w=smooth(np.linspace(0,1,width))
    for k,p,ct,gz,frames in portions[1:]:
        def blend(a,b):
            wt=w.reshape((width,)+(1,)*(a.ndim-1))
            return np.concatenate((a[:-width],a[-width:]*(1-wt)+b[:width]*wt,b[width:]))
        q,c,g=blend(q,p),blend(c,ct),blend(g,gz)
        for i in range(width):
            provenance[-width+i]=[(a,b,v*(1-w[i])) for a,b,v in provenance[-width+i]]+[(k,int(frames[i]),float(w[i]))]
        provenance.extend([[(k,int(f),1.)] for f in frames[width:]])
    st=[runs(c[:,si]>=.5,4) for si in range(2)]
    def frame_at(key,bvh):
        return min((abs(f-bvh),-weight,i) for i,refs in enumerate(provenance) for k,f,weight in refs if k==key and weight>.5)[2]
    down=CURBS[KLING if family==KLING else SEED][0];up=CURBS[family][1]
    land=[(frame_at(KLING if family==KLING else SEED,down[0]),down[1]),(frame_at(family,up[0]),up[1])]
    # Remove any very short false contact from the static start pose at a join.
    for si in range(2):
        st[si]=[(int(a),int(b)) for a,b in st[si]]
    return names,q,st,land,dict(source_statistics={k:v[-1] for k,v in takes.items()},joins=joins,source_frames=provenance)
if __name__=='__main__':
    import sys
    for actor in TAKES:
        n,q,st,land,data=prepare(Path(sys.argv[1]),actor)
        print(actor,len(q),land,data['joins'])
        print(sorted((a,b,'LR'[si],round(q[(a+b)//2,n.index('Foot_'+'LR'[si]),2],2)) for si in range(2) for a,b in st[si]))
