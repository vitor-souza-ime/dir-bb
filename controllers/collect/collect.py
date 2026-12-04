"""Webots-only collector. Uses actual Lidar point cloud; standard library only."""
import os,sys,math,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scenes import commands
from controller import Supervisor

def main():
    bot=Supervisor(); name=sys.argv[1]; n=int(os.environ.get('DIRBB_FRAMES','80'))
    target=ROOT/'data'/f'webots_{name}.json'; target.unlink(missing_ok=True)
    lidar=bot.getDevice('lidar'); step=int(bot.getBasicTimeStep());lidar.enable(step);lidar.enablePointCloud()
    node=bot.getSelf(); tr=node.getField('translation'); rot=node.getField('rotation'); frames=[]
    for cmd in commands(name,n):
        tr.setSFVec3f([cmd[0],cmd[1],.5]);rot.setSFRotation([0,0,1,cmd[2]])
        # Allow the rendering sensor to refresh after relocating the carrier.
        for _ in range(3):
            if bot.step(step)==-1: raise RuntimeError('simulation stopped early')
        cloud=lidar.getPointCloud(); p=node.getPosition(); R=node.getOrientation(); yaw=math.atan2(R[3],R[0]);points=[]
        for q in cloud:
            if math.isfinite(q.x) and math.isfinite(q.y) and math.isfinite(q.z) and .08<math.hypot(q.x,q.y)<14.99:
                points.append([q.x,q.y])
        if len(points)<40: raise RuntimeError(f'Invalid LiDAR cloud: {len(points)} points')
        frames.append({'command':cmd,'truth':[p[0],p[1],yaw],'points':points})
    payload={'source':'webots','scene':name,'frames':frames,'model':'kinematic sensor carrier, 360 deg LiDAR'}
    tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(payload,allow_nan=False),encoding='utf-8');tmp.replace(target)
    print('DIRBB_COLLECTION_OK',target,flush=True);bot.simulationQuit(0)
if __name__=='__main__':main()
