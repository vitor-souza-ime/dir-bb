"""Shared deterministic geometry and commanded trajectories; no NumPy required by Webots."""
import math,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def rect(x0,y0,x1,y1):
    return [[x0,y0,x1,y0],[x1,y0,x1,y1],[x1,y1,x0,y1],[x0,y1,x0,y0]]

def layout(name):
    if name=='corridor': return rect(-8,-2.5,8,2.5)+[[ -4,2.5,-4,1.7],[3,-2.5,3,-1.7]]
    if name=='warehouse': return rect(-8,-6,8,6)+rect(-4,-2,-2,2)+rect(2,-2,4,2)
    if name=='room': return rect(-7,-5,7,5)+rect(-5,-1,-3,1)+[[2,3,4,4]]
    raise ValueError(name)
NAMES=['corridor','warehouse','room']

def commands(name,n):
    # Commanded poses, not estimates. Known starting pose, then noisy relative odometry in replay.
    out=[]
    for i in range(n):
        t=2*math.pi*i/(n-1)
        if name=='corridor': x=5.5*math.sin(t);y=.65*math.sin(2*t); dx=5.5*math.cos(t);dy=1.3*math.cos(2*t)
        elif name=='warehouse': x=5.7*math.cos(t);y=3.8*math.sin(t);dx=-5.7*math.sin(t);dy=3.8*math.cos(t)
        else: x=2.0+2.8*math.cos(t);y=2.5*math.sin(t);dx=-2.8*math.sin(t);dy=2.5*math.cos(t)
        out.append([x,y,math.atan2(dy,dx)])
    return out

def world(name):
    def box(x,y,z,dx,dy,dz,ang=0,color='0.60 0.65 0.71'):
        return f'''Solid {{ translation {x:.8f} {y:.8f} {z:.8f} rotation 0 0 1 {ang:.8f}
 children [ Shape {{ appearance PBRAppearance {{ baseColor {color} roughness 1 metalness 0 }} geometry Box {{ size {dx:.8f} {dy:.8f} {dz:.8f} }} }} ] }}'''
    walls=[]
    for x0,y0,x1,y1 in layout(name):
        walls.append(box((x0+x1)/2,(y0+y1)/2,.65,math.hypot(x1-x0,y1-y0)+.02,.02,1.3,math.atan2(y1-y0,x1-x0)))
    x,y,a=commands(name,100)[0]
    return f'''#VRML_SIM R2025a utf8
WorldInfo {{ basicTimeStep 32 coordinateSystem "ENU" }}
Viewpoint {{ orientation 1 0 0 0 position 0 0 24 }}
Background {{ skyColor [ 0.75 0.8 0.86 ] }}
DirectionalLight {{ direction 0.3 0.4 -1 intensity 1 }}
{box(0,0,-.05,20,16,.1,color='0.28 0.32 0.35')}
{chr(10).join(walls)}
DEF CARRIER Robot {{ translation {x} {y} .5 rotation 0 0 1 {a}
 name "DIRBB kinematic LiDAR carrier" supervisor TRUE controller "collect" controllerArgs [ "{name}" ]
 children [
  Pose {{ translation 0 0 -.32 children [ Shape {{ appearance PBRAppearance {{ baseColor 0.1 0.4 0.8 roughness 1 }} geometry Box {{ size .42 .32 .18 }} }} ] }}
  Lidar {{ name "lidar" horizontalResolution 360 fieldOfView 6.28318 verticalFieldOfView 0.04 numberOfLayers 1 minRange 0.08 maxRange 15 projection "cylindrical" }}
 ]
}}
'''
if __name__=='__main__':
    for name in NAMES:
        (ROOT/'worlds'/f'{name}.wbt').write_text(world(name),encoding='utf-8')
