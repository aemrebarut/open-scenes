"""Small bounded trajectory fit for flight intervals. Reads/writes JSON over pipes."""
import json,sys
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize, linprog

def fit(p,low,a,b,fps):
    # Fixed context includes the toe-off and heel-strike velocities. All
    # stance positions remain exactly the rigid rocker solution.
    idx=np.arange(max(0,a-1),min(len(p),b+2))
    free=(idx>a)&(idx<b)
    if not free.any(): return
    d2=np.diff(np.eye(len(idx)),n=2,axis=0)
    d3=np.diff(np.eye(len(idx)),n=3,axis=0)
    reg=1.8*d2.T@d2+1.5*d3.T@d3
    H=(np.eye(len(idx))+reg)[free][:,free]
    for axis in range(3):
        ref=p[idx,axis].copy()
        fixed=ref.copy()
        fixed[free]=0
        rhs=(ref-reg@fixed)[free]
        x=np.linalg.solve(H,rhs)
        if axis==1:
            offsets=d2@fixed
            acc=11.3/fps**2
            # Constant rows can refer exclusively to locked frames.
            A=d2[:,free]
            valid=np.any(A!=0,axis=1)
            lim=LinearConstraint(A[valid],(-acc-offsets)[valid],(acc-offsets)[valid])
            floor=low[idx[free]]
            result=minimize(lambda v:.5*v@H@v-rhs@v,np.maximum(floor,x),jac=lambda v:H@v-rhs,
                bounds=Bounds(floor,np.inf),constraints=[lim],method='SLSQP',options={'ftol':1.e-12,'maxiter':140})
            if not result.success:
                # A short or clipped interval may require a higher acceleration
                # to respect the actual lip. Solve for the minimum feasible bound.
                D=A[valid]; off=offsets[valid]; ones=-np.ones((len(D),1))
                lp=linprog(np.r_[np.zeros(len(x)),1],A_ub=np.vstack([np.column_stack([D,ones]),np.column_stack([-D,ones])]),
                           b_ub=np.r_[-off,off],bounds=[(h,None) for h in floor]+[(acc,None)],method='highs')
                if not lp.success:raise ValueError(lp.message)
                limit=lp.x[-1]+1e-6
                print(f'Clearance requires {limit*fps**2:.2f} m/s2 at {a}..{b}',file=sys.stderr)
                result=minimize(lambda v:.5*v@H@v-rhs@v,lp.x[:-1],jac=lambda v:H@v-rhs,
                    bounds=Bounds(floor,np.inf),constraints=[LinearConstraint(D,-limit-off,limit-off)],method='SLSQP',
                    options={'ftol':1.e-11,'maxiter':140})
                if not result.success: raise ValueError(result.message)
            x=result.x
        p[idx[free],axis]=x

if __name__=='__main__':
    p,lower,spans,fps=json.load(sys.stdin)
    p=np.array(p)
    for a,b in spans:fit(p,np.array(lower),a,b,fps)
    json.dump(p.tolist(),sys.stdout)
