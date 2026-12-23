"""Deterministic CPU position-based fluid (PBF) solver with two-way wall impulse coupling.

Density constraints use poly6/spiky SPH kernels with symmetric XSPH viscosity.
Particles persist throughout each episode (no nozzle spawning or deletion);
marching-cubes surface reconstruction is used for rendering only.
"""
import numpy as np
from numba import njit

# Radial sections measured from original ManiSkill2 meshes, in metres.
BOTTLE_INNER=np.array([[.025,0.],[.025,.1],[.018452,.113777],[.015671,.120710],[.013902,.125584],[.012701,.129335],[.011910,.132396],[.011458,.135045],[.011311,.1375],[.011311,.146679]])
BOTTLE_OUTER=np.array([[.028639,-.003428],[.028661,-.002407],[.029865,.099718],[.029881,.101086],[.029401,.102114],[.023030,.115785],[.020341,.122496],[.018633,.127201],[.017504,.130726],[.016799,.133445],[.016425,.135618],[.016309,.137650],[.016311,.145904],[.016311,.146679]])
BOTTLE_SECTION=np.vstack([[0.,0.],BOTTLE_INNER,BOTTLE_OUTER[::-1],[0.,-.003428]])
BEAKER_INNER=np.array([[.034454,.004164],[.035029,.079567]])
BEAKER_SECTION=np.array([[0,.004164],[.034454,.004164],[.035029,.079567],[.04,.079567],[.04,0],[0,0]])

@njit(cache=True)
def radius_at(z,profile):
    if z<=profile[0,1]:return profile[0,0]
    for k in range(1,len(profile)):
        if z<=profile[k,1]:
            t=(z-profile[k-1,1])/(profile[k,1]-profile[k-1,1]);return profile[k-1,0]*(1-t)+profile[k,0]*t
    return profile[-1,0]

@njit(cache=True)
def section_distance(r,z,section):
    inside=False;best=1e9;dr=0.;dz=0.
    for k in range(len(section)):
        a=section[k];b=section[(k+1)%len(section)]
        if (a[1]>z)!=(b[1]>z):
            if r<(b[0]-a[0])*(z-a[1])/(b[1]-a[1])+a[0]:inside=not inside
        dx=b[0]-a[0];dy=b[1]-a[1];t=max(0.,min(1.,((r-a[0])*dx+(z-a[1])*dy)/(dx*dx+dy*dy+1e-30)))
        vx=r-a[0]-t*dx;vy=z-a[1]-t*dy;dist=vx*vx+vy*vy
        if dist<best:best=dist;dr=vx;dz=vy
    dist=np.sqrt(best);sign=-1. if inside else 1.
    return sign*dist,sign*dr/max(dist,1e-12),sign*dz/max(dist,1e-12)

@njit(cache=True)
def hash_cell(x,y,z,mask):return ((x*73856093)^(y*19349663)^(z*83492791))&mask

@njit(cache=True)
def neighbors(p,h,maximum=128,query_count=-1):
    n=len(p);heads=np.full(65536,-1,np.int32);nxt=np.empty(n,np.int32);cell=np.empty((n,3),np.int64)
    for i in range(n):
        for d in range(3):cell[i,d]=int(np.floor(p[i,d]/h))
        k=hash_cell(cell[i,0],cell[i,1],cell[i,2],65535);nxt[i]=heads[k];heads[k]=i
    qn=n if query_count<0 else query_count
    ids=np.full((qn,maximum),-1,np.int32);counts=np.zeros(qn,np.int32);overflow=0
    for i in range(qn):
        for dx in range(-1,2):
            for dy in range(-1,2):
                for dz in range(-1,2):
                    cx=cell[i,0]+dx;cy=cell[i,1]+dy;cz=cell[i,2]+dz;j=heads[hash_cell(cx,cy,cz,65535)]
                    while j>=0:
                        if j!=i and cell[j,0]==cx and cell[j,1]==cy and cell[j,2]==cz:
                            xx=p[i,0]-p[j,0];yy=p[i,1]-p[j,1];zz=p[i,2]-p[j,2]
                            if xx*xx+yy*yy+zz*zz<h*h:
                                if counts[i]<maximum:ids[i,counts[i]]=j;counts[i]+=1
                                else:overflow+=1
                        j=nxt[j]
    return ids,counts,overflow

@njit(cache=True)
def density_correction(p,ids,counts,h,volume,epsilon,nfluid,ghost_bottle,dt,origin):
    n=len(p);lam=np.zeros(n);density=np.ones(nfluid);coef=315./(64*np.pi*h**9);spiky=-45./(np.pi*h**6)
    for i in range(nfluid):
        rho=volume*coef*h**6;denom=0.;gx=0.;gy=0.;gz=0.
        for k in range(counts[i]):
            j=ids[i,k];xx=p[i,0]-p[j,0];yy=p[i,1]-p[j,1];zz=p[i,2]-p[j,2];r2=xx*xx+yy*yy+zz*zz
            if r2>=h*h:continue
            r=np.sqrt(r2);rho+=volume*coef*(h*h-r2)**3
            if r>1e-10:
                factor=volume*spiky*(h-r)**2/r;gx+=xx*factor;gy+=yy*factor;gz+=zz*factor
                if j<nfluid:denom+=factor*factor*r2
        density[i]=rho;denom+=gx*gx+gy*gy+gz*gz;lam[i]=-max(0.,rho-1.)/(denom+epsilon)
    delta=np.zeros((nfluid,3));impulse=np.zeros(3);torque=np.zeros(3)
    for i in range(nfluid):
        for k in range(counts[i]):
            j=ids[i,k];xx=p[i,0]-p[j,0];yy=p[i,1]-p[j,1];zz=p[i,2]-p[j,2];r=np.sqrt(xx*xx+yy*yy+zz*zz)
            if 1e-10<r<h:
                f=(lam[i]+lam[j])*volume*spiky*(h-r)**2/r;dx=f*xx;dy=f*yy;dz=f*zz;delta[i,0]+=dx;delta[i,1]+=dy;delta[i,2]+=dz
                if nfluid<=j<nfluid+ghost_bottle:
                    rx=-volume*1000.*dx/dt;ry=-volume*1000.*dy/dt;rz=-volume*1000.*dz/dt
                    impulse[0]+=rx;impulse[1]+=ry;impulse[2]+=rz;px=p[i,0]-origin[0];py=p[i,1]-origin[1];pz=p[i,2]-origin[2]
                    torque[0]+=py*rz-pz*ry;torque[1]+=pz*rx-px*rz;torque[2]+=px*ry-py*rx
    return delta,density,impulse,torque

@njit(cache=True)
def project(p,old,origin,rot,old_origin,old_rot,cup,radius,dt,mass):
    impulse=np.zeros(3);torque=np.zeros(3);contacts=0
    for i in range(len(p)):
        xx=p[i,0]-origin[0];yy=p[i,1]-origin[1];zz=p[i,2]-origin[2]
        lx=rot[0,0]*xx+rot[1,0]*yy+rot[2,0]*zz;ly=rot[0,1]*xx+rot[1,1]*yy+rot[2,1]*zz;lz=rot[0,2]*xx+rot[1,2]*yy+rot[2,2]*zz;r=np.sqrt(lx*lx+ly*ly)
        ox=old[i,0]-old_origin[0];oy=old[i,1]-old_origin[1];oz=old[i,2]-old_origin[2]
        oldx=old_rot[0,0]*ox+old_rot[1,0]*oy+old_rot[2,0]*oz;oldy=old_rot[0,1]*ox+old_rot[1,1]*oy+old_rot[2,1]*oz;oldz=old_rot[0,2]*ox+old_rot[1,2]*oy+old_rot[2,2]*oz
        was_inside=0.<=oldz<.146679 and oldx*oldx+oldy*oldy<radius_at(oldz,BOTTLE_INNER)**2
        # Preserve the incident side of a thin wall: no crossing through the glass.
        if was_inside and lz<.146679:
            nx=lx;ny=ly;nz=max(lz,radius);limit=radius_at(nz,BOTTLE_INNER)-radius
            if r>limit:nx*=limit/max(r,1e-12);ny*=limit/max(r,1e-12)
            ddx=nx-lx;ddy=ny-ly;ddz=nz-lz
            dx=rot[0,0]*ddx+rot[0,1]*ddy+rot[0,2]*ddz;dy=rot[1,0]*ddx+rot[1,1]*ddy+rot[1,2]*ddz;dz=rot[2,0]*ddx+rot[2,1]*ddy+rot[2,2]*ddz
            p[i,0]+=dx;p[i,1]+=dy;p[i,2]+=dz;rx=-mass*dx/dt;ry=-mass*dy/dt;rz=-mass*dz/dt
            impulse[0]+=rx;impulse[1]+=ry;impulse[2]+=rz;torque[0]+=yy*rz-zz*ry;torque[1]+=zz*rx-xx*rz;torque[2]+=xx*ry-yy*rx
            lx=nx;ly=ny;lz=nz;r=np.sqrt(lx*lx+ly*ly)
        if r<.04 and -.012<lz<.155:
            dist,nr,nz=section_distance(r,lz,BOTTLE_SECTION)
            if dist<radius:
                nx=nr*lx/max(r,1e-12);ny=nr*ly/max(r,1e-12);amount=radius-dist
                dx=amount*(rot[0,0]*nx+rot[0,1]*ny+rot[0,2]*nz);dy=amount*(rot[1,0]*nx+rot[1,1]*ny+rot[1,2]*nz);dz=amount*(rot[2,0]*nx+rot[2,1]*ny+rot[2,2]*nz)
                p[i,0]+=dx;p[i,1]+=dy;p[i,2]+=dz;rx=-mass*dx/dt;ry=-mass*dy/dt;rz=-mass*dz/dt
                impulse[0]+=rx;impulse[1]+=ry;impulse[2]+=rz;torque[0]+=yy*rz-zz*ry;torque[1]+=zz*rx-xx*rz;torque[2]+=xx*ry-yy*rx;contacts+=1
        lx=p[i,0]-cup[0];ly=p[i,1]-cup[1];lz=p[i,2]-cup[2];r=np.sqrt(lx*lx+ly*ly)
        oldx=old[i,0]-cup[0];oldy=old[i,1]-cup[1];oldz=old[i,2]-cup[2]
        was_inside=.004164<=oldz<.079567 and oldx*oldx+oldy*oldy<radius_at(oldz,BEAKER_INNER)**2
        if was_inside and lz<.079567:
            nz=max(lz,.004164+radius);limit=radius_at(nz,BEAKER_INNER)-radius
            if r>limit:lx*=limit/max(r,1e-12);ly*=limit/max(r,1e-12)
            lz=nz;p[i,0]=cup[0]+lx;p[i,1]=cup[1]+ly;p[i,2]=cup[2]+lz;r=np.sqrt(lx*lx+ly*ly)
        if r<.05 and -.008<lz<.09:
            dist,nr,nz=section_distance(r,lz,BEAKER_SECTION)
            if dist<radius:
                p[i,0]+=(radius-dist)*nr*lx/max(r,1e-12);p[i,1]+=(radius-dist)*nr*ly/max(r,1e-12);p[i,2]+=(radius-dist)*nz
        if p[i,2]<.2+radius:p[i,2]=.2+radius
    return impulse,torque,contacts

@njit(cache=True)
def viscosity(p,v,ids,counts,h,volume,coefficient):
    result=v.copy();coef=315./(64*np.pi*h**9)
    for i in range(len(p)):
        for k in range(counts[i]):
            j=ids[i,k]
            if j<=i or j>=len(v):continue
            x=p[i,0]-p[j,0];y=p[i,1]-p[j,1];z=p[i,2]-p[j,2];r2=x*x+y*y+z*z
            if r2<h*h:
                weight=coefficient*volume*coef*(h*h-r2)**3
                for d in range(3):change=weight*(v[j,d]-v[i,d]);result[i,d]+=change;result[j,d]-=change
    return result

@njit(cache=True)
def advance(p,v,origin,rot,cup,dt,h,volume,radius,iterations,visc,bottle_ghost,cup_ghost,old_origin,old_rot):
    old=p.copy();v[:,2]-=9.81*dt;p+=v*dt
    impulse,torque,contacts=project(p,old,origin,rot,old_origin,old_rot,cup,radius,dt,volume*1000.)
    nfluid=len(p);ghost=np.vstack((bottle_ghost@rot.T+origin,cup_ghost+cup));allp=np.vstack((p,ghost))
    ids,counts,overflow=neighbors(allp,h,128,nfluid);density=np.ones(nfluid)
    for _ in range(iterations):
        delta,density,gi,gt=density_correction(allp,ids,counts,h,volume,200.,nfluid,len(bottle_ghost),dt,origin)
        largest=0.
        for i in range(nfluid):largest=max(largest,np.sqrt(np.dot(delta[i],delta[i])))
        scale=min(1.,.20*volume**(1./3.)/max(largest,1e-30))
        p+=delta*scale;impulse+=gi*scale;torque+=gt*scale
        im,tr,co=project(p,old,origin,rot,old_origin,old_rot,cup,radius,dt,volume*1000.);impulse+=im;torque+=tr;contacts+=co;allp[:nfluid]=p
    v=(p-old)/dt;v=viscosity(p,v,ids,counts,h,volume,visc)
    for i in range(nfluid):
        if p[i,2]<.2+radius+.00001:v[i,0]*=np.exp(-dt*12.);v[i,1]*=np.exp(-dt*12.)
    return p,v,impulse,torque,contacts,density,overflow

@njit(cache=True)
def boundary_samples(section,dx):
    pts=[];extent=np.max(section[:,0]);zmin=np.min(section[:,1]);zmax=np.max(section[:,1])
    for z in np.arange(zmin+dx*.5,zmax,dx):
        for x in np.arange(-extent+dx*.5,extent,dx):
            for y in np.arange(-extent+dx*.5,extent,dx):
                r=np.sqrt(x*x+y*y);dist,_,_=section_distance(r,z,section)
                if dist<0.:pts.append((x,y,z))
    return np.array(pts)

@njit(cache=True)
def classify(p,origin,rot,cup):
    labels=np.empty(len(p),np.int8)
    for i in range(len(p)):
        q=rot.T@(p[i]-origin);r=np.sqrt(q[0]**2+q[1]**2)
        if -.0005<=q[2]<=.147 and r<=radius_at(q[2],BOTTLE_INNER)+.0005:labels[i]=0;continue
        q=p[i]-cup;r=np.sqrt(q[0]**2+q[1]**2)
        if .003<=q[2]<=.080 and r<=radius_at(q[2],BEAKER_INNER)+.0005:labels[i]=1;continue
        labels[i]=3 if p[i,2]<.212 else 2
    return labels

class ParticleFluid:
    def __init__(self,config,origin):
        self.cfg=dict(config);dx=config['spacing'];self.volume=dx**3;self.h=dx*2.1;self.radius=dx*.4
        points=[]
        for z in np.arange(dx*.6,config['fill_height'],dx):
            for x in np.arange(-.025+dx*.6,.025,dx):
                for y in np.arange(-.025+dx*.6,.025,dx):
                    if x*x+y*y<(.025-self.radius-dx*.1)**2:points.append([x,y,z])
        if 'initial_ml' in config:
            count=round(config['initial_ml']/(self.volume*1e6))
            if count<0 or count>len(points):raise ValueError('initial_ml exceeds initialized fill capacity')
            # Fill bottom layers first; select the partial top layer symmetrically.
            points=sorted(points,key=lambda p:(round(p[2],10),p[0]*p[0]+p[1]*p[1]))[:count]
        self.bottle_ghost=boundary_samples(BOTTLE_SECTION,dx);self.cup_ghost=boundary_samples(BEAKER_SECTION,dx)
        self.p=np.asarray(points,dtype=float).reshape(-1,3)+origin;self.v=np.zeros_like(self.p);self.initial_ml=len(points)*self.volume*1e6
        self.last_origin=np.asarray(origin).copy();self.last_rot=np.eye(3)
        self.impulse=np.zeros(3);self.torque=np.zeros(3);self.contacts=0;self.density=np.ones(len(points));self.overflow=0
    def step(self,origin,rot,cup,dt):
        visc=self.cfg['viscosity']
        if 'viscosity_reference_dt' in self.cfg:visc=1-(1-visc)**(dt/self.cfg['viscosity_reference_dt'])
        self.p,self.v,self.impulse,self.torque,self.contacts,self.density,self.overflow=advance(self.p,self.v,np.asarray(origin),np.asarray(rot),np.asarray(cup),dt,self.h,self.volume,self.radius,self.cfg['iterations'],visc,self.bottle_ghost,self.cup_ghost,self.last_origin,self.last_rot)
        self.last_origin=np.asarray(origin).copy();self.last_rot=np.asarray(rot).copy()
        if self.overflow:raise RuntimeError('fluid neighbour capacity exceeded')
        if not np.isfinite(self.p).all() or not np.isfinite(self.v).all():raise RuntimeError('nonfinite fluid state')
        if len(self.v) and np.max(np.linalg.norm(self.v,axis=1))>8:raise RuntimeError('unstable fluid speed')
