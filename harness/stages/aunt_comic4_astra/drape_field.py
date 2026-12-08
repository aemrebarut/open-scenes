"""Spread measured knee contact through adjacent wool, bounding the offset gradient."""
import sys
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import gaussian_filter1d

def smooth_contact(rest,edges,raw):
    n=len(rest)
    # Coincident material corners share contact even where a UV seam split the mesh.
    _,inverse=np.unique(np.round(rest,5),axis=0,return_inverse=True)
    m=inverse.max()+1
    seed=np.zeros((len(raw),m),dtype=np.float32)
    for i,row in enumerate(raw):np.maximum.at(seed[i],inverse,row)
    edge=np.unique(np.sort(inverse[edges],axis=1),axis=0)
    edge=edge[edge[:,0]!=edge[:,1]]
    _,rep=np.unique(inverse,return_index=True);coords=rest[rep]
    length=np.linalg.norm(coords[edge[:,0]]-coords[edge[:,1]],axis=1)
    both=np.concatenate([edge,edge[:,::-1]])
    graph=coo_matrix((.65*np.tile(length,2),(both[:,0],both[:,1])),shape=(m,m)).tocsr()
    # Allow the wool to start moving two frames before a high-knee contact.
    seed=np.maximum(seed,gaussian_filter1d(seed,1.5,axis=0))
    for j in range(1,len(seed)):seed[j]=np.maximum(seed[j],seed[j-1]-.011)
    for j in range(len(seed)-2,-1,-1):seed[j]=np.maximum(seed[j],seed[j+1]-.011)
    adjacency=graph.copy();adjacency.data[:]=1
    total=np.maximum(1,np.ravel(adjacency.sum(axis=1)))
    result=[]
    for row in seed:
        hi=row.max()
        if hi<1e-7:result.append(row.copy());continue
        starts=np.flatnonzero(row>1e-6)
        # The super-source encodes the uneven initial obstacle heights.
        G=csr_matrix((np.r_[graph.data,(hi-row[starts]).astype(float)+1e-8],
                      np.r_[graph.indices,starts],np.r_[graph.indptr,graph.nnz+len(starts)]),shape=(m+1,m+1))
        dist=dijkstra(G,directed=True,indices=m,limit=float(hi)+.001)
        field=np.maximum(0,hi-dist[:m])
        for _ in range(3):
            field=np.maximum(field,(adjacency@field)/total)
        result.append(field)
    return np.array(result,dtype='f4')[:,inverse]
if __name__=='__main__':
    z=np.load(sys.argv[1])
    amplitudes=np.stack([smooth_contact(z['rest'],z['edges'],z['raw'][:,:,si]) for si in range(2)],axis=-1)
    mix=amplitudes/np.maximum(amplitudes.sum(-1,keepdims=True),1e-8)
    field=np.einsum('fvs,fsc->fvc',mix,z['directions'])*amplitudes.max(-1,keepdims=True)
    np.save(sys.argv[2],field)
