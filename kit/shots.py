# Moving pictures for the ready formats: a photo or a phone clip that always moves, plus small drawing helpers.
from reelkit import *
from reelkit import _ar,_en
def rr(im,x0,y0,x1,y1,r,c):
    x0,y0,x1,y1,r=map(int,(x0,y0,x1,y1,r));cv2.rectangle(im,(x0+r,y0),(x1-r,y1),c,-1);cv2.rectangle(im,(x0,y0+r),(x1,y1-r),c,-1)
    for q in((x0+r,y0+r),(x1-r,y0+r),(x0+r,y1-r),(x1-r,y1-r)): cv2.circle(im,q,r,c,-1,cv2.LINE_AA)
def put(im,L,x,y,al=1.):
    c,o,b=L;h,w=o.shape[:2];x0,y0=int(x-w/2),int(y-b);a,bb=max(0,x0),max(0,y0);x1,y1=min(im.shape[1],x0+w),min(im.shape[0],y0+h)
    if x1<=a or y1<=bb:return
    r=im[bb:y1,a:x1];im[bb:y1,a:x1]=np.clip(r*(1-o[bb-y0:y1-y0,a-x0:x1-x0]*al)+c[bb-y0:y1-y0,a-x0:x1-x0]*al,0,255).astype(np.uint8)
class Cl:
    """a phone clip that can be played at any speed, with the missing frames made by motion"""
    def __init__(s,k,t0,t1):
        c=cv2.VideoCapture(k);s.f=c.get(5) or 30;c.set(0,t0*1000);s.t0=t0;s.L=[]
        for _ in range(int((t1-t0)*s.f)+2):
            o,x=c.read()
            if not o:break
            s.L.append(x)
        s.D=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST);s.c={}
    def at(s,t):
        q=float(np.clip((t-s.t0)*s.f,0,len(s.L)-1.001));i=int(q);u=q-i
        if u<.06:return s.L[i]
        if u>.94:return s.L[i+1]
        if i not in s.c:
            a,b=[cv2.cvtColor(cv2.resize(x,None,fx=.5,fy=.5),6) for x in(s.L[i],s.L[i+1])];h,w=s.L[i].shape[:2];s.c={i:(cv2.resize(s.D.calc(a,b,None),(w,h))*2,cv2.resize(s.D.calc(b,a,None),(w,h))*2)}
        F,G=s.c[i];h,w=F.shape[:2];x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32));A_=cv2.remap(s.L[i],x-F[...,0]*u,y-F[...,1]*u,1,borderMode=1);B_=cv2.remap(s.L[i+1],x-G[...,0]*(1-u),y-G[...,1]*(1-u),1,borderMode=1);return cv2.addWeighted(A_,1-u,B_,u,0)
class Shot:
    """{"clip":"a.mp4","at":3.5,"speed":0.8,"x":0.5}  or  {"photo":"b.jpg","x":0.5,"y":0.5,"zoom":1.0,"turn":1.5,"light":1.0}.  x,y = the point to look at, 0 to 1. "turn_clip":90 or -90 for a clip filmed sideways."""
    def __init__(s,d,dur=1.5):
        s.d=d;s.c=None
        if 'clip' in d: s.t0=d.get('at',0.);s.sp=d.get('speed',.8);s.c=Cl(d['clip'],s.t0,s.t0+dur*s.sp+.2)
        else: s.im=look(photo(d['photo'],up=1.7),1.18,1.04,.03,0,d.get('light',1.),.05)
    def at(s,u,v):
        """u: 0 to 1 through the shot, v: seconds"""
        d=s.d;z=d.get('zoom',1.03)
        if s.c is None: return cover(s.im,cx=d.get('x',.5),cy=d.get('y',.5),z=z*(1.04+.08*u),rot=d.get('turn',0.)*(1-u*.6))
        x=s.c.at(s.t0+v*s.sp);q=d.get('turn_clip');x=cv2.rotate(x,cv2.ROTATE_90_CLOCKWISE if q>0 else cv2.ROTATE_90_COUNTERCLOCKWISE) if q else x
        fr=cover(x,cx=d.get('x',.5),cy=d.get('y',.5),z=z+.05*v);fr=cv2.addWeighted(fr,1.6,cv2.GaussianBlur(fr,(0,0),3),-.6,0);return look(fr,1.15,.95,.02,0,d.get('light',1.),.04)
def width(k,sz,mx): w=AR(k)['a'].shape[1];return w*min(sz/100.,mx/w)
