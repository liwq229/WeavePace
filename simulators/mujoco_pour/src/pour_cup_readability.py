"""Fixed cup graduations and front target arc; all added geometry is cosmetic."""
import numpy as np
from pour_fluid_scene import cosmetic, vector
DIGITS={'0':'abcedf','4':'fgbc','5':'afgcd','6':'afgecd','7':'abc'}
SEG={'a':((0,1),(1,1)),'b':((1,1),(1,.5)),'c':((1,.5),(1,0)),'d':((0,0),(1,0)),'e':((0,0),(0,.5)),'f':((0,.5),(0,1)),'g':((0,.5),(1,.5))}

def apply_cup_readability(root,cfg):
 camera=cfg["additional_cameras"]["cup_close"]
 receiver=root.find(".//body[@name='receiver']");cup=np.fromstring(receiver.get('pos'),sep=' ')
 theta=np.arctan2(camera['position'][1]-cfg['pour']['cup'][1],camera['position'][0]-cfg['pour']['cup'][0])
 normal=np.array([np.cos(theta),np.sin(theta),0]);tangent=np.array([-np.sin(theta),np.cos(theta),0])
 def on_wall(x,z):return normal*np.sqrt(.0409**2-x*x)+tangent*x+np.array([0,0,z])
 band=[g for g in receiver.findall('geom') if g.get('rgba')=='.85 .035 .025 .85']
 assert len(band)==64
 for g in band:
  pos=np.fromstring(g.get('pos'),sep=' ')
  if np.dot(pos[:2],normal[:2])<.0405*np.cos(np.deg2rad(65)):receiver.remove(g)
  else:g.set('size','.00035 .002 .00035');g.set('rgba','.85 .025 .015 1')
 # Curved matte print strip, outside the collision wall, independent of fill.
 lo,hi=np.arcsin(-.027/.0407),np.arcsin(-.008/.0407)
 for si in range(20):
  angle=theta+lo+(si+.5)*(hi-lo)/20
  cosmetic(receiver,name=f'scale_backing_{si}',type='box',pos=vector([.0407*np.cos(angle),.0407*np.sin(angle),.022]),size=vector([.00010,.0407*(hi-lo)/40*1.03,.017]),euler=f'0 0 {angle}',rgba='.95 .95 .89 1')
 pad=root.find(".//geom[@name='cup_pad']");pad.attrib.pop('material',None);pad.set('rgba','.78 .80 .78 1')
 # Short fixed graduations on the front of the cup; no liquid-state annotations.
 for ml in [15,30,45,60,75,90,105,120]:
  z=.004164+ml*1e-6/(np.pi*.0347**2)
  p=on_wall(-.016,z)
  cosmetic(receiver,name=f'scale_tick_{ml}',type='capsule',fromto=vector(np.r_[p,on_wall(-.010,z)]),size='.0002',rgba='.10 .12 .12 1')
  if ml in [45,60,75]:
   for di,digit in enumerate(str(ml)):
    base_x=-.025+di*.0030
    for si,segment in enumerate(DIGITS[digit]):
     a,b=SEG[segment];pa=on_wall(base_x+a[0]*.0018,z-.0014+a[1]*.0028);pb=on_wall(base_x+b[0]*.0018,z-.0014+b[1]*.0028)
     cosmetic(receiver,name=f'scale_label_{ml}_{di}_{si}',type='capsule',fromto=vector(np.r_[pa,pb]),size='.00013',rgba='.08 .10 .10 1')

