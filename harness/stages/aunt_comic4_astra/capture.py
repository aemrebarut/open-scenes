"""BVH joint centres in metres. Both dataset-1 and Comic 4 are Y-up."""
from pathlib import Path
import numpy as np

def read_bvh(path, rotations=False):
    header, motion = Path(path).read_text().split("MOTION")
    names, offsets, parents, channels, stack = [], [], [], [], []
    for line in header.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] in ('ROOT','JOINT','End'):
            names.append(t[1] if t[0] != 'End' else names[stack[-1]]+'_End')
            parents.append(stack[-1] if stack else -1)
            stack.append(len(names)-1)
            offsets.append(None)
            channels.append([])
        elif t[0] == 'OFFSET':
            offsets[-1] = [float(x) for x in t[1:]]
        elif t[0] == 'CHANNELS':
            channels[-1] = t[2:]
        elif t[0] == '}':
            stack.pop()
    lines = motion.strip().splitlines()
    dt = float(lines[1].split()[-1])
    samples = np.loadtxt(lines[2:])
    n = len(samples)
    assert n == int(lines[0].split()[-1])
    scale = .01 if np.abs(offsets).max() > 5 else 1.
    points = np.empty((n,len(names),3))
    matrices = np.empty((n,len(names),3,3))
    column = 0
    for j, (offset, ch, parent) in enumerate(zip(offsets,channels,parents)):
        t = np.tile(offset,(n,1)) * scale
        r = np.tile(np.eye(3),(n,1,1))
        for name in ch:
            axis = 'XYZ'.index(name[0])
            val = samples[:,column]
            column += 1
            if name.endswith('position'):
                # These two BVH exporters store animated joint translations as the complete
                # parent-relative vector, including the offset (Bandai Hips has six channels).
                t[:,axis] = val*scale
            else:
                a,b = (axis+1)%3,(axis+2)%3
                ang = np.deg2rad(val)
                rot = np.tile(np.eye(3),(n,1,1))
                rot[:,a,a] = rot[:,b,b] = np.cos(ang)
                rot[:,a,b] = -np.sin(ang)
                rot[:,b,a] = np.sin(ang)
                r = r @ rot
        if parent < 0:
            points[:,j], matrices[:,j] = t,r
        else:
            points[:,j] = points[:,parent]+(matrices[:,parent] @ t[:,:,None])[:,:,0]
            matrices[:,j] = matrices[:,parent] @ r
    return (names,points,dt,matrices) if rotations else (names,points,dt)

def runs(mask, minimum=1):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return [(a,b-1) for a,b in edges.reshape(-1,2) if b-a>=minimum]

def gauss(x,sig):
    if sig == 0:
        return x.copy()
    r=int(np.ceil(3*sig))
    k=np.exp(-.5*(np.arange(-r,r+1)/sig)**2)
    return np.apply_along_axis(lambda a: np.convolve(np.pad(a,r,mode='edge'),k/k.sum(),mode='valid'),0,x)
