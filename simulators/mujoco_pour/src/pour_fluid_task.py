"""Grasp, carry and pour with original ManiSkill props and CPU particle fluid."""
import copy
import time
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from pour_fluid_scene import fluid_scene
from particle_fluid import ParticleFluid,classify
from fluid_surface import FluidSurface

HOME = np.array([0., -.35, 0., -2.1, 0., 1.75, .785398])
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

def tilt_rotation(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])

def yaw_rotation(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])

class FluidPourEnvironment:
    def ik(self,target,rotation=None):
        d=self.ik_data;d.qpos[:]=self.data.qpos;d.qpos[self.qids]=self.previous_target[:7]
        desired=np.diag([1.,-1.,-1.]) if rotation is None else rotation;jp=np.zeros((3,self.model.nv));jr=jp.copy()
        for _ in range(35):
            mujoco.mj_forward(self.model,d);rot=d.site_xmat[self.sid].reshape(3,3)
            error=np.r_[np.asarray(target)-d.site_xpos[self.sid],.4*.5*sum(np.cross(rot[:,j],desired[:,j]) for j in range(3))]
            if np.linalg.norm(error)<1e-5:break
            mujoco.mj_jacSite(self.model,d,jp,jr,self.sid);jac=np.vstack([jp[:,self.dids],.4*jr[:,self.dids]])
            delta=jac.T@np.linalg.solve(jac@jac.T+np.eye(6)*1e-4,error)
            d.qpos[self.qids]=np.clip(d.qpos[self.qids]+np.clip(delta,-.12,.12),self.bounds[:,0]+.005,self.bounds[:,1]-.005)
        mujoco.mj_forward(self.model,d)
        return d.qpos[self.qids].copy()+d.qfrc_bias[self.dids]/self.model.actuator_gainprm[:7,0]
    def contacts(self):
        fingers=[self.model.body(name).id for name in ['left_finger','right_finger']];touch=[False,False]
        for c in self.data.contact:
            ids={int(self.model.geom_bodyid[c.geom1]),int(self.model.geom_bodyid[c.geom2])}
            for i,bid in enumerate(fingers):
                if self.tip_id in ids and bid in ids:touch[i]=True
        return touch
    def close(self):
        if self.renderer is not None:self.renderer.close();self.renderer=None
    @property
    def dt(self):return self.cfg['physics_dt']*self.cfg['frame_skip']
    @property
    def tcp(self):return self.data.site_xpos[self.sid].copy()
    @property
    def grip(self):return self.data.site_xpos[self.grip_sid].copy()
    @property
    def tip(self):return self.data.site_xpos[self.spout_sid].copy()
    @property
    def rotation(self):return self.data.xmat[self.tip_id].reshape(3,3)
    @property
    def origin(self):return self.data.xpos[self.tip_id].copy()
    @property
    def jaw(self):return float(self.data.qpos[self.finger_qids].sum())
    def __init__(self,cfg,seed=0,params=None,xml=None):
        self.task='pour_fluid';self.cfg=copy.deepcopy(cfg);self.seed=seed;rng=np.random.default_rng(seed)
        self.params=copy.deepcopy(params) if params is not None else dict(cup=(np.array(cfg['pour']['cup'])+[rng.uniform(-.003,.003),rng.uniform(-.003,.003),0]).tolist(),fill_height=cfg['fluid']['fill_height']+rng.uniform(-.001,.001),viscosity=cfg['fluid']['viscosity']*rng.uniform(.95,1.05))
        if params is None and 'randomization' in cfg:
            r=cfg['randomization']
            self.params=dict(cup=(np.array(cfg['pour']['cup'])+np.r_[rng.uniform(-r['cup_xy'],r['cup_xy'],2),0.]).tolist(),
                home=(np.array(cfg['pour']['home'])+np.r_[rng.uniform(-r['home_xy'],r['home_xy'],2),0.]).tolist(),
                fill_height=cfg['fluid']['fill_height']+rng.uniform(-r['fill_height'],r['fill_height']),
                viscosity=cfg['fluid']['viscosity']*rng.uniform(1-r.get('viscosity_fraction',0.),1+r.get('viscosity_fraction',0.)),
                grasp_yaw=cfg['pour']['grasp_yaw']+rng.uniform(-r['grasp_yaw'],r['grasp_yaw']))
        self.timings={k:0. for k in ['rigid','fluid','coupling_contacts','surface','render']}
        if xml:
            tree=ET.fromstring(xml);assets=Path(__file__).resolve().parents[1]/'assets'
            for node in tree.iter():
                for key in ['file','meshdir','texturedir']:
                    value=node.get(key)
                    if not value:continue
                    if '/assets/' in value:node.set(key,str(assets/value.split('/assets/',1)[1]))
                    elif value.startswith('assets/'):node.set(key,str(assets/value.split('assets/',1)[1]))
            xml=ET.tostring(tree,encoding='unicode')
        self.xml=xml or fluid_scene(cfg,self.params);self.model=mujoco.MjModel.from_xml_string(self.xml);self.data=mujoco.MjData(self.model);self.ik_data=mujoco.MjData(self.model)
        self.qids=np.array([self.model.joint(f'joint{i}').qposadr[0] for i in range(1,8)]);self.dids=np.array([self.model.joint(f'joint{i}').dofadr[0] for i in range(1,8)]);self.finger_qids=np.array([self.model.joint(f'finger_joint{i}').qposadr[0] for i in [1,2]]);self.bounds=self.model.jnt_range[[self.model.joint(f'joint{i}').id for i in range(1,8)]].copy()
        self.sid=self.model.site('tcp').id;self.grip_sid=self.model.site('grip').id;self.spout_sid=self.model.site('spout').id;self.tip_id=self.model.body('pitcher').id;self.renderer=None;self.surface=FluidSurface(self.model,cfg['fluid']);self.surface_dirty=True;self.reset()
    def reset(self):
        mujoco.mj_resetData(self.model,self.data);self.data.qpos[self.qids]=HOME;self.data.qpos[self.finger_qids]=.04;self.previous_target=np.r_[HOME,.08];mujoco.mj_forward(self.model,self.data)
        rz=yaw_rotation(self.params.get('grasp_yaw',self.cfg['pour']['grasp_yaw']));q=self.ik(self.grip+rz@np.array([-.10,0,.12]),rz@tilt_rotation(-np.pi/2)@np.diag([1.,-1.,-1.]));self.data.qpos[self.qids]=q;self.previous_target[:7]=q;self.data.ctrl[:]=self.previous_target
        for _ in range(round(.3/self.cfg['physics_dt'])):mujoco.mj_step(self.model,self.data)
        mujoco.mj_forward(self.model,self.data);fluid_cfg=dict(self.cfg['fluid'],fill_height=self.params['fill_height'],viscosity=self.params['viscosity']);self.fluid=ParticleFluid(fluid_cfg,self.origin)
        # Physical settling of the initial liquid; never discard or refill particles.
        for _ in range(round(1.0/self.cfg['physics_dt'])):self.fluid.step(self.origin,self.rotation,np.array(self.params['cup']),self.cfg['physics_dt'])
        self.data.time=0.;self.steps=0;self.done=False;self.reason='running';self.hold=0.;self.grasped=False;self.lifted=False;self.transported=False;self.released=False;self.initial_grip=self.grip;self.initial_body=self.origin
        self.spilled_ever=np.zeros(len(self.fluid.p),bool);self.pending_wrench=np.zeros(6);self.flow=0.;self.force_peak=0.;self.raw_force_peak=0.;self.max_tilt=0.;self.surface_dirty=True;self.update_amounts();self.initial_spill=self.spill
    def update_amounts(self):
        self.labels=classify(self.fluid.p,self.origin,self.rotation,np.array(self.params['cup']));self.spilled_ever|=self.labels==3;ml=self.fluid.volume*1e6
        self.remaining=float(np.sum(self.labels==0)*ml);self.received=float(np.sum(self.labels==1)*ml);self.airborne=float(np.sum(self.labels==2)*ml);self.current_spill=float(np.sum(self.labels==3)*ml);self.spill=float(self.spilled_ever.sum()*ml)
    def supported(self):
        pad=self.model.geom('home_pad').id
        return any((c.geom1==pad and self.model.geom_bodyid[c.geom2]==self.tip_id) or (c.geom2==pad and self.model.geom_bodyid[c.geom1]==self.tip_id) for c in self.data.contact)
    def success_condition(self):
        c=self.cfg['pour'];did=self.model.joint('pitcher_joint').dofadr[0];vel=self.data.qvel[did:did+6]
        water_speed=np.linalg.norm(self.fluid.v[self.labels==1],axis=1);settled=len(water_speed)>0 and np.quantile(water_speed,.95)<.08
        return bool(self.grasped and self.lifted and self.transported and self.released and self.supported() and abs(self.received-c['target_ml'])<=c['tolerance_ml'] and self.spill<=c['spill_limit_ml'] and self.airborne<.5 and self.flow<.5 and settled and np.linalg.norm(self.origin-self.initial_body)<.012 and self.rotation[2,2]>.99 and np.linalg.norm(vel[:3])<.015 and np.linalg.norm(vel[3:])<.1 and self.tcp[2]>self.initial_grip[2]+.08)
    def step(self,command):
        if self.done:raise RuntimeError('episode terminated')
        command=np.asarray(command,float)
        if command.shape!=(8,) or not np.isfinite(command).all():raise ValueError('expected 7 arm targets + jaw gap')
        low=np.r_[self.bounds[:,0],0.];high=np.r_[self.bounds[:,1],.08];limits=np.r_[np.full(7,self.cfg['joint_target_speed']*self.dt),.004]
        self.previous_target+=np.clip(np.clip(command,low,high)-self.previous_target,-limits,limits);self.data.ctrl[:]=self.previous_target;both=0;old_remaining=self.remaining
        dt=self.cfg['physics_dt']
        for _ in range(self.cfg['frame_skip']):
            clock=time.perf_counter()
            mujoco.mj_step(self.model,self.data);mujoco.mj_forward(self.model,self.data)
            self.timings['rigid']+=time.perf_counter()-clock;clock=time.perf_counter()
            self.fluid.step(self.origin,self.rotation,np.array(self.params['cup']),dt)
            self.timings['fluid']+=time.perf_counter()-clock;clock=time.perf_counter()
            # Conservative interface relaxation: defer, never discard, wall impulse.
            self.pending_wrench[:3]+=self.fluid.impulse;self.pending_wrench[3:]+=self.fluid.torque+np.cross(self.origin,self.fluid.impulse)
            alpha=1.-np.exp(-dt/self.cfg['fluid']['coupling_seconds']);transfer=self.pending_wrench*alpha;self.pending_wrench-=transfer
            force=transfer[:3]/dt;torque=(transfer[3:]-np.cross(self.data.xipos[self.tip_id],transfer[:3]))/dt
            self.raw_force_peak=max(self.raw_force_peak,float(np.linalg.norm(self.fluid.impulse/dt)))
            self.data.xfrc_applied[self.tip_id,:3]=force;self.data.xfrc_applied[self.tip_id,3:]=torque;self.force_peak=max(self.force_peak,float(np.linalg.norm(force)))
            touch=self.contacts();both+=int(all(touch));self.grasped|=all(touch);self.lifted|=bool(self.grasped and self.grip[2]>self.initial_grip[2]+.035)
            self.transported|=bool(self.lifted and np.linalg.norm(self.tip[:2]-np.array(self.params['cup'])[:2])<.04);self.released=bool(self.grasped and self.jaw>.072 and not any(touch));self.max_tilt=max(self.max_tilt,float(np.arccos(np.clip(self.rotation[2,2],-1,1))))
            self.timings['coupling_contacts']+=time.perf_counter()-clock
        self.update_amounts();self.flow=.7*self.flow+.3*max(0.,(old_remaining-self.remaining)/self.dt);self.steps+=1;self.surface_dirty=True;self.hold=self.hold+self.dt if self.success_condition() else 0.
        if self.hold+1e-12>=self.cfg['hold_seconds']:self.done=True;self.reason='success'
        elif self.lifted and self.previous_target[7]<.03 and np.linalg.norm(self.grip-self.tcp)>.055:self.done=True;self.reason='lost_grasp'
        elif self.origin[2]<.17:self.done=True;self.reason='dropped_bottle'
        elif self.spill>self.cfg['pour']['spill_limit_ml']:self.done=True;self.reason='spill_limit'
        elif self.received>self.cfg['pour']['target_ml']+self.cfg['pour']['tolerance_ml']:self.done=True;self.reason='overfill'
        elif self.data.time+1e-9>=self.cfg['max_seconds']:self.done=True;self.reason='timeout'
        if any(w.number for w in self.data.warning):self.done=True;self.reason='physics_warning'
        return dict(actual=self.previous_target.copy(),bilateral_contact_substeps=both)
    @property
    def camera_names(self):
        return tuple(self.cfg.get('record_cameras',['external']))
    def camera_calibration(self):
        size=self.cfg['image_size'];intrinsics=[];poses=[]
        for name in self.camera_names:
            cid=self.model.camera(name).id;focal=.5*size/np.tan(np.deg2rad(self.model.cam_fovy[cid])*.5)
            intrinsics.append([[focal,0,(size-1)/2],[0,focal,(size-1)/2],[0,0,1]])
            pose=np.eye(4);pose[:3,:3]=self.data.cam_xmat[cid].reshape(3,3)@np.diag([1.,-1.,-1.]);pose[:3,3]=self.data.cam_xpos[cid];poses.append(pose)
        return np.asarray(intrinsics),np.asarray(poses)
    def render_views(self,names=None):
        names=self.camera_names if names is None else tuple(names)
        if not names or len(set(names))!=len(names):raise ValueError('Camera names must be nonempty and unique')
        for name in names:self.model.camera(name)
        return dict(zip(names,self._render_cameras(names)))
    def _render_cameras(self,cameras):
        clock=time.perf_counter()
        if self.surface_dirty:self.surface.update(self.fluid.p);self.surface_dirty=False
        self.timings['surface']+=time.perf_counter()-clock;clock=time.perf_counter()
        if self.renderer is None:self.renderer=mujoco.Renderer(self.model,self.cfg['image_size'],self.cfg['image_size'])
        self.surface.upload(self.renderer);mujoco.mj_forward(self.model,self.data);frames=[]
        for camera in cameras:
            self.renderer.update_scene(self.data,camera=camera);frames.append(self.renderer.render().copy())
        self.timings['render']+=time.perf_counter()-clock;return frames
    def render(self,camera='external'):
        return self._render_cameras([camera])[0]
    def state_metrics(self):
        return dict(grasped=self.grasped,lifted=self.lifted,transported=self.transported,released=self.released,remaining_ml=self.remaining,received_ml=self.received,airborne_ml=self.airborne,spill_ml=self.spill,current_spill_ml=self.current_spill,flow_ml_s=self.flow,mass_error_ml=self.fluid.initial_ml-self.remaining-self.received-self.airborne-self.current_spill,particles=len(self.fluid.p),density_p95=float(np.quantile(self.fluid.density,.95)),fluid_speed_p95=float(np.quantile(np.linalg.norm(self.fluid.v,axis=1),.95)),force_peak_n=self.force_peak,raw_force_peak_n=self.raw_force_peak,pending_impulse_ns=float(np.linalg.norm(self.pending_wrench[:3])),max_tilt_rad=self.max_tilt,hold=self.hold,jaw=self.jaw)
    def metrics(self):return dict(task=self.task,seed=self.seed,success=self.reason=='success',reason=self.reason,steps=self.steps,elapsed_seconds=float(self.data.time),initial_ml=self.fluid.initial_ml,initial_spill_ml=self.initial_spill,**self.state_metrics())
    def snapshot(self):
        state=np.empty(mujoco.mj_stateSize(self.model,STATE_SPEC));mujoco.mj_getState(self.model,self.data,state,STATE_SPEC)
        names=['previous_target','steps','done','reason','hold','grasped','lifted','transported','released','initial_grip','initial_body','spilled_ever','flow','force_peak','raw_force_peak','pending_wrench','max_tilt','initial_spill']
        meta={k:getattr(self,k).tolist() if isinstance(getattr(self,k),np.ndarray) else copy.deepcopy(getattr(self,k)) for k in names}
        meta.update(fluid_p=self.fluid.p.copy(),fluid_v=self.fluid.v.copy(),fluid_density=self.fluid.density.copy());return state,meta
    def restore(self,state,meta):
        mujoco.mj_setState(self.model,self.data,state,STATE_SPEC)
        for k,v in meta.items():
            if k.startswith('fluid_'):continue
            setattr(self,k,np.asarray(v) if k in ['previous_target','initial_grip','initial_body','spilled_ever','pending_wrench'] else copy.deepcopy(v))
        self.fluid.p=np.array(meta['fluid_p'],dtype=float);self.fluid.v=np.array(meta['fluid_v'],dtype=float);self.fluid.density=np.array(meta['fluid_density'],dtype=float)
        mujoco.mj_forward(self.model,self.data);self.fluid.last_origin=self.origin.copy();self.fluid.last_rot=self.rotation.copy();self.update_amounts();self.surface_dirty=True

class FluidPourExpert:
    BUDGET_FEATURES = frozenset({'pour_entry_guard','exit_velocity_smoothing'})
    def __init__(self,e):self.e=e;self.phase='approach';self.phase_steps=0;self.reference=e.tcp;self.grasp_point=e.grip;self.angle=0.;self.corrections=0;self.exit_velocity=np.zeros(3);self.exit_velocity_smoothing=.3;self.yaw=e.params.get('grasp_yaw',e.cfg['pour']['grasp_yaw'])
    def switch(self,phase):self.phase=phase;self.phase_steps=0
    def snapshot(self):return {k:getattr(self,k).tolist() if isinstance(getattr(self,k),np.ndarray) else copy.deepcopy(getattr(self,k)) for k in ['phase','phase_steps','reference','grasp_point','angle','corrections','exit_velocity','exit_velocity_smoothing','yaw']}
    def restore(self,meta):
        for k,v in meta.items():setattr(self,k,np.array(v) if k in ['reference','grasp_point','exit_velocity'] else copy.deepcopy(v))
    def act(self):
        e=self.e;c=e.cfg['pour'];self.phase_steps+=1;goal=e.tcp.copy();jaw=.006;speed=e.cfg['ik_tcp_speed'];home=e.initial_grip;mouth_goal=np.array(e.params['cup'])+yaw_rotation(self.yaw)@np.array([-.025,0,.25])
        if self.phase=='approach':
            jaw=.08;goal=e.grip+yaw_rotation(self.yaw)@np.array([-.085,0,0])
            if np.linalg.norm(e.tcp-goal)<.004:self.switch('descend')
        elif self.phase=='descend':
            jaw=.08;goal=e.grip;speed=.03
            if np.linalg.norm(e.tcp-goal)<.003:self.grasp_point=e.tcp.copy();self.switch('close')
        elif self.phase=='close':
            goal=self.grasp_point
            if self.phase_steps*e.dt>.8 and all(e.contacts()):self.grasp_point=e.grip;self.switch('lift')
        elif self.phase=='lift':
            goal=e.tcp+(self.grasp_point+[0,0,.16]-e.grip);speed=.045
            if e.grip[2]>self.grasp_point[2]+.154:self.switch('transport')
        elif self.phase in ['transport','pour','upright','drain']:
            if self.phase=='pour':
                left=c['target_ml']-e.received-e.airborne;desired=np.clip(left*.55,1.5,12.)
                rate=np.clip((desired-e.flow)*.025,-.25,.28);self.angle=np.clip(self.angle+rate*e.dt,0.,2.05)
                # Predicted delivery = received + airborne + flow * braking horizon.
                if left<c.get('stop_margin_ml',3.5)+e.flow*c.get('braking_seconds',.3):self.switch('upright')
            elif self.phase=='upright':
                self.angle=max(0.,self.angle-.55*e.dt)
                if self.angle==0. and e.rotation[2,2]>.99:self.switch('drain')
            mouth_goal[2]-=.10*np.clip((self.angle-.8)/.7,0.,1.)
            local=(e.fluid.p-e.origin)@e.rotation;near=(local[:,2]>.125)&(local[:,2]<.165)&(np.linalg.norm(local[:,:2],axis=1)<.025)
            if np.any(near):
                beta=self.exit_velocity_smoothing
                self.exit_velocity=(1-beta)*self.exit_velocity+beta*np.mean(e.fluid.v[near],axis=0)
            if self.phase=='pour' and e.flow>1:
                vz=self.exit_velocity[2];fall=(vz+np.sqrt(vz*vz+2*9.81*max(.01,mouth_goal[2]-e.params['cup'][2]-.0796)))/9.81
                mouth_goal[:2]=np.array(e.params['cup'])[:2]-np.clip(self.exit_velocity[:2]*fall,[-.065,-.025],[.065,.025])
            rz=np.array([[np.cos(self.yaw),-np.sin(self.yaw),0],[np.sin(self.yaw),np.cos(self.yaw),0],[0,0,1.]])
            goal=e.tcp+mouth_goal-e.tip;speed=.08
            if self.phase=='transport':
                ready=np.linalg.norm(e.tip-mouth_goal)<.005
                if hasattr(self,'pour_entry_ready'):ready=self.pour_entry_ready(ready)
                if ready:self.switch('pour')
            if self.phase=='drain' and e.flow<.3 and e.airborne<.5:
                if e.received<c['target_ml']-c.get('precision_ml',c['tolerance_ml']) and self.corrections<c['max_corrections']:
                    self.corrections+=1;self.switch('pour')
                else:self.switch('return')
        elif self.phase=='return':
            goal=e.tcp+(home+[0,0,.16]-e.grip)
            if np.linalg.norm(home+[0,0,.16]-e.grip)<.005:self.switch('place')
        elif self.phase=='place':
            goal=e.tcp+(home-e.grip)-[0,0,.001];speed=.025
            if e.supported() and np.linalg.norm(e.origin-e.initial_body)<.012:
                self.grasp_point=e.tcp.copy();self.reference=e.tcp.copy();self.switch('set_down')
        elif self.phase=='set_down':
            goal=self.grasp_point;jaw=.060
            if self.phase_steps*e.dt>.5:self.switch('open')
        elif self.phase=='open':
            jaw=.08;goal=self.grasp_point
            if self.phase_steps*e.dt>1.0:self.switch('clear')
        elif self.phase in ['clear','settle']:
            jaw=.08;goal=self.grasp_point+yaw_rotation(self.yaw)@np.array([-.09,0,.14]);speed=.06
            if np.linalg.norm(e.tcp-goal)<.005:self.phase='settle'
        # Optional per-phase speed hook for retiming expert trajectories.
        if hasattr(self,'reference_speed'):speed=self.reference_speed(speed,goal)
        delta=goal-self.reference;self.reference+=delta*min(1,speed*e.dt/(np.linalg.norm(delta)+1e-12))
        rz=np.array([[np.cos(self.yaw),-np.sin(self.yaw),0],[np.sin(self.yaw),np.cos(self.yaw),0],[0,0,1.]])
        return np.r_[e.ik(self.reference,rz@tilt_rotation(self.angle-np.pi/2)@np.diag([1.,-1.,-1.])),jaw]
