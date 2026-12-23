"""Smooth visual surface reconstructed exclusively from simulated particles."""
import numpy as np
import mujoco
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes
from numba import njit

@njit(cache=True)
def deposit(points,origin,dx,field):
    for point in points:
        q=(point-origin)/dx;base=np.floor(q).astype(np.int64);frac=q-base
        for i in range(2):
            for j in range(2):
                for k in range(2):field[base[0]+i,base[1]+j,base[2]+k]+=(frac[0] if i else 1-frac[0])*(frac[1] if j else 1-frac[1])*(frac[2] if k else 1-frac[2])

class FluidSurface:
    def __init__(self,model,cfg):
        self.model=model;self.cfg=cfg;self.mid=model.mesh('fluid_surface').id;self.gid=model.geom('fluid_surface_geom').id
        self.va=model.mesh_vertadr[self.mid];self.na=model.mesh_normaladr[self.mid];self.fa=model.mesh_faceadr[self.mid];self.nv=model.mesh_vertnum[self.mid];self.nf=model.mesh_facenum[self.mid]
        # Compiler mesh recentering is removed for this non-colliding world-space surface.
        model.geom_pos[self.gid]=0;model.geom_quat[self.gid]=[1,0,0,0];self.vertices=0;self.faces=0
    def update(self,points):
        if len(points)==0:
            self.model.geom_rgba[self.gid,3]=0.;self.vertices=self.faces=0;return
        self.model.geom_rgba[self.gid,3]=1.
        dx=self.cfg['surface_grid'];threshold=(dx/self.cfg['spacing'])**3*.42
        # Mesh disconnected droplets locally: a distant spill must not allocate
        # a huge empty voxel grid or prevent recording a failed episode.
        pairs=cKDTree(points).query_pairs(.024,output_type='ndarray')
        graph=coo_matrix((np.ones(len(pairs)),(pairs[:,0],pairs[:,1])),shape=(len(points),len(points)))
        count,labels=connected_components(graph,directed=False)
        vv=[];ff=[];nn=[];offset=0
        for label in range(count):
            group=points[labels==label];lo=np.floor((group.min(0)-.012)/dx)*dx;hi=group.max(0)+.012;shape=np.ceil((hi-lo)/dx).astype(int)+2
            if np.prod(shape)>12000000:
                vv=[];break
            field=np.zeros(tuple(shape),np.float32);deposit(group,lo,dx,field);field=gaussian_filter(field,self.cfg['surface_sigma'])
            level=min(threshold,float(field.max())*.45)
            # Density is larger inside water. skimage's default face winding is
            # opposite to its outward normals; MuJoCo back-face culling exposes
            # holes unless the winding is reversed (gradient_direction=ascent).
            direction='ascent' if self.cfg.get('outward_winding',False) else 'descent'
            v,f,n,_=marching_cubes(field,level=level,spacing=(dx,dx,dx),allow_degenerate=False,gradient_direction=direction)
            vv.append(v+lo);ff.append(f+offset);nn.append(n);offset+=len(v)
        self.particle_fallback=not vv or offset>self.nv or sum(len(f) for f in ff)>self.nf
        if self.particle_fallback:
            # Diagnostic fallback displays every particle, including escaped water.
            unit=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],float)
            triangle=np.array([[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]])
            vertices=(points[:,None,:]+unit[None,:,:]*self.cfg['spacing']*.5).reshape(-1,3)
            normals=np.tile(unit,(len(points),1));faces=(triangle[None,:,:]+np.arange(len(points))[:,None,None]*6).reshape(-1,3)
        else:vertices=np.concatenate(vv);faces=np.concatenate(ff);normals=np.concatenate(nn)
        if len(vertices)>self.nv or len(faces)>self.nf:raise RuntimeError('fluid surface buffer overflow')
        self.model.mesh_vert[self.va:self.va+self.nv]=0;self.model.mesh_normal[self.na:self.na+self.nv]=[0,0,1];self.model.mesh_face[self.fa:self.fa+self.nf]=0;self.model.mesh_facenormal[self.fa:self.fa+self.nf]=0
        self.model.mesh_vert[self.va:self.va+len(vertices)]=vertices;self.model.mesh_normal[self.na:self.na+len(vertices)]=normals
        self.model.mesh_face[self.fa:self.fa+len(faces)]=faces;self.model.mesh_facenormal[self.fa:self.fa+len(faces)]=faces
        self.vertices=len(vertices);self.faces=len(faces)
    def upload(self,renderer):mujoco.mjr_uploadMesh(self.model,renderer._mjr_context,self.mid)
