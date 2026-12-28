# Camera engine: a flat photo is rebuilt as a floor, walls and a back wall, then filmed with a moving handheld camera
import cv2,numpy as np,json,pickle,subprocess,os,math
cv2.setNumThreads(1)
W,H,FPS=1080,1920,30
HERE=os.path.dirname(os.path.abspath(__file__))+'/'
ease=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1))
eo=lambda t,p=3:1-(1-np.clip(t,0,1))**p
ei=lambda t,p=3:np.clip(t,0,1)**p
_c={}
def grade(im,warm=0,con=.10,sat=1.06,lift=0,exp=1.0):
    f=im.astype(np.float32)/255*exp;f=np.clip(f,0,1.2);f=f+con*(f-.5)*(1-np.abs(2*np.clip(f,0,1)-1));L=(f@np.float32([.114,.587,.299]))[...,None];f=L+(f-L)*sat;f=f*np.float32([1-warm,1,1+warm])+lift;return (np.clip(f,0,1)*255).astype(np.uint8)
def photo(i,up=1.6,sharp=.55,**g):
    k=(i,up,sharp,tuple(sorted(g.items())))
    if k not in _c:
        im=cv2.imread(str(i))
        if im is None: raise FileNotFoundError(i)
        if up!=1: im=cv2.resize(im,None,fx=up,fy=up,interpolation=cv2.INTER_LANCZOS4)
        if sharp: im=cv2.addWeighted(im,1+sharp,cv2.GaussianBlur(im,(0,0),1.6),-sharp,0)
        if g: im=grade(im,**g)
        _c[k]=im
    return _c[k]
def hand(seed,amp=1.0):
    r=np.random.default_rng(seed);F=[(.23,1),(.41,.7),(.77,.42),(1.35,.2),(2.3,.08)];P=r.uniform(0,6.28,(6,5))
    def f(t): return np.array([sum(a*math.sin(6.283*q*t+P[j,n]) for n,(q,a) in enumerate(F)) for j in range(6)])*np.array([.010,.010,.012,.0042,.0036,.0030])*amp   # x y z yaw pitch roll
    return f
def rot(yaw,pitch,roll):
    cy,sy,cp,sp,cr,sr=math.cos(yaw),math.sin(yaw),math.cos(pitch),math.sin(pitch),math.cos(roll),math.sin(roll)
    return np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])@np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]])@np.array([[cr,-sr,0],[sr,cr,0],[0,0,1]])
class Scene:
    """photo i; vp=(x,y) vanishing point in photo px (0..1 fractions); planes in camera units (camera height = 1)
       floor/ceil/left/right distances, back = depth of the far wall"""
    def __init__(s,i,vp=(.5,.5),f=None,floor=1.,ceil=None,left=None,right=None,back=8.,roll=0.,img=None,**kw):
        s.im=photo(i,**kw) if img is None else img;h,w=s.im.shape[:2];s.w,s.h=w,h;s.f=(f or .72)*max(w,h);s.c=(w/2,h/2)
        dx,dy=(vp[0]-.5)*w/s.f,(vp[1]-.5)*h/s.f;s.p0=math.atan(dy);s.y0=-math.atan(dx/math.sqrt(1+dy*dy));s.r0=roll;s.R=rot(s.y0,s.p0,roll)   # photo cam -> world
        s.p=[(np.array([0,1.,0]),floor)] if floor else []
        if ceil: s.p.append((np.array([0,-1.,0]),ceil))
        if left: s.p.append((np.array([-1.,0,0]),left))
        if right: s.p.append((np.array([1.,0,0]),right))
        s.p.append((np.array([0,0,1.]),back))
    def shot(s,pos=(0,0,0),yaw=0,pitch=0,roll=0,zoom=1.,q=6,border=cv2.BORDER_REFLECT_101,size=(W,H)):
        """zoom 1 = photo height fills the frame height (for a level view)"""
        ow,oh=size;fo=s.f*oh/s.h*zoom;gw,gh=ow//q+2,oh//q+2;xs=(np.arange(gw)*q-ow/2)/fo;ys=(np.arange(gh)*q-oh/2)/fo
        X,Y=np.meshgrid(xs,ys);d=np.stack([X,Y,np.ones_like(X)],-1)@(rot(s.y0+yaw,s.p0+pitch,s.r0+roll)).T   # out cam -> world
        o=np.array(pos,float);T=np.full(X.shape,1e6)
        for n,D in s.p:
            dn=d@n;num=D-o@n
            with np.errstate(divide='ignore',invalid='ignore'): t=np.where(dn>1e-6,num/dn,1e6)
            T=np.where((t>0)&(t<T),t,T)
        P=o+d*T[...,None];p=P@s.R;z=np.maximum(p[...,2],1e-3);mx=(p[...,0]/z*s.f+s.c[0]).astype(np.float32);my=(p[...,1]/z*s.f+s.c[1]).astype(np.float32)
        M=np.float32([[q,0,0],[0,q,0]]);mx=cv2.warpAffine(mx,M,(ow,oh),flags=cv2.INTER_LINEAR);my=cv2.warpAffine(my,M,(ow,oh),flags=cv2.INTER_LINEAR)
        s.oob=float(((mx[::40,::40]<0)|(mx[::40,::40]>s.w-1)|(my[::40,::40]<0)|(my[::40,::40]>s.h-1)).mean())
        return cv2.remap(s.im,mx,my,cv2.INTER_LINEAR,borderMode=border)
def ground(i,yh,yb,xv=.5,**k):
    im=photo(i,**{a:b for a,b in k.items() if a in('up','sharp','warm','con','sat','lift','exp')});h,w=im.shape[:2];f=k.get('f',.72)*max(w,h);return Scene(i,vp=(xv,yh),back=f/((yb-yh)*h),**k)
_dis=None
def _between(a,b,r):
    global _dis
    if _dis is None: _dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    A_,B_=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in(a,b)];h,w=A_.shape;y,x=np.mgrid[0:h,0:w].astype(np.float32);f=cv2.GaussianBlur(_dis.calc(A_,B_,None),(0,0),2);g=cv2.GaussianBlur(_dis.calc(B_,A_,None),(0,0),2)
    p=cv2.remap(a,x-f[...,0]*r,y-f[...,1]*r,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);q=cv2.remap(b,x-g[...,0]*(1-r),y-g[...,1]*(1-r),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);return cv2.addWeighted(p,1-r,q,r,0)
# ---------- text ----------
YEL=(44,199,255);WHITE=(255,255,255);INK=(28,24,20)
def aim(sc,x,y,X=W/2,Y=H/2,zoom=1.06,pos=(0,0,0)):
    """yaw, pitch that put photo point (x,y) at screen (X,Y)"""
    ya=pi=0.;P=sc.world(x,y)
    for _ in range(40):
        s0=sc.scr(P,pos,ya,pi,0,zoom);sy=sc.scr(P,pos,ya+.01,pi,0,zoom);sp=sc.scr(P,pos,ya,pi+.01,0,zoom);J=np.stack([(sy-s0)/.01,(sp-s0)/.01],1);d=np.linalg.solve(J,np.array([X,Y])-s0);d=np.clip(d,-.15,.15);ya+=d[0]*.8;pi+=d[1]*.8
    return dict(yaw=float(ya),pitch=float(pi),zoom=zoom)
def lock(i,ref,src,dst,up=1.6,**g):
    """photo i pulled onto photo ref so the same building stays still"""
    a=photo(i,up=up,**g);h,w=photo(ref,up=up).shape[:2];M,_=cv2.findHomography(np.float32(src)*up,np.float32(dst)*up,cv2.RANSAC,14*up);return cv2.warpPerspective(a,M,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
_ny=None
def rise(a,b,k,soft=150,seed=0):
    """b replaces a from the ground up"""
    global _ny
    k=float(np.clip(k,0,1))
    if k<=0: return a
    if k>=1: return b
    if _ny is None: _ny=(cv2.resize(np.random.default_rng(5).random((13,8)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)-.5)*230+(cv2.resize(np.random.default_rng(6).random((96,54)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)-.5)*60
    y=np.arange(H,dtype=np.float32)[:,None];e=H+320-k*(H+640);m=np.clip((y-e+_ny)/soft+.5,0,1);m=(m*m*(3-2*m))[...,None];o=a*(1-m)+b*m;return o.astype(np.uint8)
# ---------- finish ----------
_v=None
def vig(fr,k=.16):
    global _v
    if _v is None:
        y,x=np.mgrid[0:H:8,0:W:8];r=((x/W-.5)**2*1.1+(y/H-.5)**2*1.0)*2;_v=cv2.resize(np.clip(r,0,1).astype(np.float32),(W,H))
    return cv2.multiply(fr,cv2.merge([1-_v*k]*3),dtype=cv2.CV_8U)
_g=[np.clip(cv2.resize(np.random.default_rng(k).normal(0,1,(H//2+40,W//2+40)).astype(np.float32),(W+80,H+80),interpolation=cv2.INTER_CUBIC)*2.6,-9,9) for k in range(4)]
_gp=[np.repeat(np.clip(g,0,20).astype(np.uint8)[...,None],3,2) for g in _g];_gm=[np.repeat(np.clip(-g,0,20).astype(np.uint8)[...,None],3,2) for g in _g]
def grain(fr,n,a=1.):
    r=np.random.default_rng(n);k=n%4;x,y=r.integers(0,80,2);return cv2.subtract(cv2.add(fr,_gp[k][y:y+H,x:x+W]),_gm[k][y:y+H,x:x+W])
def dark(fr,y0,y1,a):   # soft dark gradient behind text
    m=np.zeros(H,np.float32);yy=np.arange(H);m=np.clip((yy-y0)/(y1-y0),0,1) if y1>y0 else np.clip((y0-yy)/(y0-y1),0,1);m=1-a*(m*m*(3-2*m));return (fr*m[:,None,None]).astype(np.uint8)
def mix(a,b,k): k=float(np.clip(k,0,1));return a if k<=0 else (b if k>=1 else cv2.addWeighted(a,1-k,b,k,0))
class Out:
    def __init__(s,p,crf=20): s.p=p;s.x=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-vf','format=yuv420p','-c:v','libx264','-preset','faster','-crf',str(crf),'-maxrate','10M','-bufsize','16M','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',p+'.tmp.mp4'],stdin=subprocess.PIPE)
    def w(s,f): s.x.stdin.write(f.tobytes())
    def done(s): s.x.stdin.close();s.x.wait();os.replace(s.p+'.tmp.mp4',s.p)
def stroke(fr,pts,p,col=YEL,th=11,shadow=True):
    """hand drawn marker line that draws itself; pts Nx2"""
    pts=np.asarray(pts,float);n=len(pts);k=p*(n-1)
    if k<=0: return fr
    q=pts[:int(k)+1];fr_=k-int(k)
    if int(k)+1<n: q=np.vstack([q,pts[int(k)]*(1-fr_)+pts[int(k)+1]*fr_])
    q16=np.round(q*16).astype(np.int32).reshape(-1,1,2)
    if shadow: cv2.polylines(fr,[q16+np.int32([3*16,5*16])],False,(20,20,20),th+4,cv2.LINE_AA,4)
    cv2.polylines(fr,[q16],False,col,th,cv2.LINE_AA,4);return fr
def ring(cx,cy,rx,ry,seed=0,turns=1.12,n=70):
    r=np.random.default_rng(seed);a=np.linspace(-2.2,-2.2+6.283*turns,n);w=1+.035*np.sin(a*2+r.uniform(0,6))+.02*np.sin(a*3+r.uniform(0,6))+np.linspace(-.03,.06,n);return np.stack([cx+rx*w*np.cos(a),cy+ry*w*np.sin(a)],1)
def arrow(x0,y0,x1,y1,bend=.18,n=40):
    t=np.linspace(0,1,n)[:,None];a,b=np.array([x0,y0]),np.array([x1,y1]);m=(a+b)/2+np.array([-(b-a)[1],(b-a)[0]])*bend;c=(1-t)**2*a+2*t*(1-t)*m+t*t*b;d=c[-1]-c[-4];d/=np.linalg.norm(d);L=46
    def h(s): ca,sa=math.cos(s),math.sin(s);return c[-1]-L*np.array([d[0]*ca-d[1]*sa,d[0]*sa+d[1]*ca])
    return c,np.array([h(.6),c[-1],h(-.6)])
def draw_arrow(fr,A,p,**k):
    c,h=A;fr=stroke(fr,c,min(1,p/.75),**k)
    if p>.75: fr=stroke(fr,np.array([h[1],h[1]*.5+h[0]*.5,h[0]]),(p-.75)/.25,**k);fr=stroke(fr,np.array([h[1],h[1]*.5+h[2]*.5,h[2]]),(p-.75)/.25,**k)
    return fr
# ---------- shots, tracking, end card ----------
def _world(s,x,y):
    v=np.array([(x*s.w-s.c[0])/s.f,(y*s.h-s.c[1])/s.f,1.])@s.R.T;t=min([D/(v@n) for n,D in s.p if v@n>1e-6] or [30.]);return v*t
def _scr(s,P,pos=(0,0,0),yaw=0,pitch=0,roll=0,zoom=1.):
    c=(P-np.array(pos,float))@rot(s.y0+yaw,s.p0+pitch,s.r0+roll);fo=s.f*H/s.h*zoom;z=max(c[2],.05);return np.array([c[0]/z*fo+W/2,c[1]/z*fo+H/2])
Scene.world=_world;Scene.scr=_scr
K=('x','y','z','yaw','pitch','roll','zoom')
class Move:
    """camera move between two poses on one real photo, with handheld life"""
    def __init__(s,sc,a,b,seed=0,amp=1.,e=lambda u:u,walk=0.):
        s.s=sc;s.a={**dict(x=0,y=0,z=0,yaw=0,pitch=0,roll=0,zoom=1.06),**a};s.b={**s.a,**b};s.h=hand(seed,amp);s.e=e;s.walk=walk
    def pose(s,u,t):
        k=s.e(u);p={q:s.a[q]+(s.b[q]-s.a[q])*k for q in K};h=s.h(t);w=s.walk
        return dict(pos=(p['x']+h[0]+w*.018*math.sin(5.6*t),p['y']+h[1]-w*.016*abs(math.sin(5.6*t)),p['z']+h[2]),yaw=p['yaw']+h[3]+w*.004*math.sin(5.6*t+.6),pitch=p['pitch']+h[4]+w*.004*math.sin(11.2*t),roll=p['roll']+h[5]+w*.005*math.sin(5.6*t),zoom=p['zoom'])
    def __call__(s,u,t): s.q=s.pose(u,t);return s.s.shot(**s.q)
    def at(s,x,y): return s.s.scr(s.s.world(x,y),**s.q)
def _logo():
    im=cv2.imread(HERE+'logo.png').astype(np.uint8);im=cv2.resize(im,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC);im=cv2.bilateralFilter(im,9,40,9);im=cv2.addWeighted(im,1.7,cv2.GaussianBlur(im,(0,0),4),-.7,0);f=im.astype(np.float32);w=np.clip((f.min(-1,keepdims=True)-205)/40,0,1);f=f*(1-w)+255*w;return cv2.resize(np.clip(f,0,255).astype(np.uint8),(396,336),interpolation=cv2.INTER_AREA)
_lg=None
def logo(fr,cy,p,cx=W//2,sc=1.):
    global _lg
    if _lg is None:
        l=_logo();h,w=l.shape[:2];P=26;c=np.full((h+2*P,w+2*P,3),255,np.uint8);c[P:P+h,P:P+w]=l;hh,ww=c.shape[:2];m=np.zeros((hh*2,ww*2),np.uint8);r=76;cv2.rectangle(m,(r,0),(ww*2-r,hh*2),255,-1);cv2.rectangle(m,(0,r),(ww*2,hh*2-r),255,-1)
        for a,b in((r,r),(ww*2-r,r),(r,hh*2-r),(ww*2-r,hh*2-r)): cv2.circle(m,(a,b),r,255,-1)
        _lg=np.dstack([c,cv2.resize(m,(ww,hh),interpolation=cv2.INTER_AREA)])
    if p<=0: return fr
    e=eo(p,4);s=(.86+.14*e)*sc;h,w=_lg.shape[:2];l=cv2.resize(_lg,None,fx=s,fy=s,interpolation=cv2.INTER_AREA);h,w=l.shape[:2];y=int(cy-h/2+(1-e)*30);x=int(cx-w/2);a=l[...,3:].astype(np.float32)/255*np.clip(p*3,0,1);r=fr[y:y+h,x:x+w].astype(np.float32);fr[y:y+h,x:x+w]=(r*(1-a)+l[...,:3]*a).astype(np.uint8);return fr
