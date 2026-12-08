"""Measure knee-driven wool displacement in the direction of the moving thigh's front."""
import bpy,numpy as np
from mathutils.bvhtree import BVHTree

def measure(obj,arm,scene,vi,frames):
    me=obj.data;me.calc_loop_triangles()
    tri=np.array([t.vertices[:] for t in me.loop_triangles])
    xyz=np.array([v.co[:] for v in me.vertices])
    gi=obj.vertex_groups['layer_pants'].index
    pants=np.array([any(g.group==gi and g.weight>.5 for g in v.groups) for v in me.vertices])
    tris=tri[pants[tri].all(1)]
    centre=xyz[tris].mean(1)
    # The support includes the thigh and knee through the front of the shin.
    sides=[]
    for sign in [1,-1]:
        ts=tris[(sign*centre[:,0]>-.025)&(centre[:,2]>.25)&(centre[:,2]<1.01)]
        verts,local=np.unique(ts,return_inverse=True)
        sides.append((verts,local.reshape(-1,3)))
    rest=xyz[vi]
    smooth=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
    shell=smooth((-.012-rest[:,1])/.065)*smooth((.93-rest[:,2])/.105)
    raw=np.zeros((len(frames),len(vi),2),np.float32)
    dirs=np.empty((len(frames),2,3),np.float32)
    buf=np.empty(len(xyz)*3,np.float32)
    deps=bpy.context.evaluated_depsgraph_get()
    for ii,f in enumerate(frames):
        scene.frame_set(int(f)+1)
        eo=obj.evaluated_get(deps);posed=eo.to_mesh()
        posed.vertices.foreach_get('co',buf);eo.to_mesh_clear()
        p=buf.reshape(-1,3)
        for si,(s,sign) in enumerate([('l',1),('r',-1)]):
            axis=arm.pose.bones['calf_'+s].head-arm.pose.bones['thigh_'+s].head
            angle=np.clip(np.arctan2(-axis.y,-axis.z),.12,1.27)
            normal=np.array([0.,-np.cos(angle),np.sin(angle)])
            dirs[ii,si]=normal
            inds,t=sides[si]
            tree=BVHTree.FromPolygons(p[inds],t,all_triangles=True)
            select=np.flatnonzero((shell>0)&(sign*rest[:,0]>-.09))
            points=p[vi[select]]
            hits=np.zeros(len(select))
            for offset in [(0.,0.,0.),(.006,0.,0.),(-.006,0.,0.)]:
                orig=points+normal*.75+offset
                for k,start in enumerate(orig):
                    loc,_,face,dist=tree.ray_cast(start,-normal,1.4)
                    if loc is not None:
                        hits[k]=max(hits[k],.758-dist)
            raw[ii,select,si]=hits*shell[select]*smooth((sign*rest[select,0]+.09)/.065)
    return raw,dirs
