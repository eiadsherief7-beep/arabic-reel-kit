"""DOORS reel: walk to a closed door, open it onto the next stage of the work, again and again, until the last door is the finished home.
Copies the "door you should not open" reel (about 500K likes): slow walk 0-2.8 s, the hand moment, open at 3 s, push through.
Use:  REEL_DIR=/work python3 doors.py plan.json sheet     (stills, always look at them first)
      REEL_DIR=/work python3 doors.py plan.json all       (full video in /work/out)"""
import json,sys
from reelkit import *
C=json.load(open(sys.argv.pop(1)));name=C['name'];SG=C['stages'];NS=len(SG)   # stages: the site photos between the first room and the last picture
LEAF=cv2.imread(HERE+'door.jpg');LH,LW=LEAF.shape[:2]
LL,LR=LEAF,LEAF[:,::-1].copy()
def quad(fr,im,pts,al=None,sh=1.):
    h,w=im.shape[:2];M=cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]),np.float32(pts))
    x0,y0=np.maximum(np.floor(np.min(pts,0)).astype(int)-1,0);x1,y1=np.minimum(np.ceil(np.max(pts,0)).astype(int)+2,(W,H))
    if x1<=x0+1 or y1<=y0+1:return fr
    T=np.float32([[1,0,-x0],[0,1,-y0],[0,0,1]])@M;sz=(int(x1-x0),int(y1-y0));o=cv2.warpPerspective(im,T,sz,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    m=np.zeros(sz[::-1],np.uint8);cv2.fillConvexPoly(m,np.round((np.float32(pts)-[x0,y0])*16).astype(np.int32),255,cv2.LINE_AA,4)
    if sh!=1:o=cv2.convertScaleAbs(o,alpha=sh)
    a=(m.astype(np.float32)/255*(1 if al is None else al))[...,None];r=fr[y0:y1,x0:x1];fr[y0:y1,x0:x1]=(r*(1-a)+o*a).astype(np.uint8);return fr
def soft(fr,pts,col,a,s=14,add=False):
    m=np.zeros((H//4,W//4),np.uint8);cv2.fillPoly(m,[np.round(np.float32(pts)/4*16).astype(np.int32)],255,cv2.LINE_AA,4);m=cv2.resize(cv2.GaussianBlur(m,(0,0),s/4),(W,H))
    if add: return cv2.add(fr,cv2.merge([cv2.convertScaleAbs(m,alpha=a*c/255) for c in col]))
    return cv2.multiply(fr,cv2.merge([255-cv2.convertScaleAbs(m,alpha=a)]*3),scale=1/255)
AS=16/9.
class St:
    """a real site photo with a door standing on its ground; camera walks to the door"""
    def __init__(s,i,yh,yb,dx,dy,wd,xv=.5,z0=1.06,back=0,yaw0=0,pit0=0,img=None,**g):
        im=look(photo(i,up=1.5),**g) if img is None else img;h,w=im.shape[:2];f=.72*max(w,h);s.sc=Scene(i,vp=(xv,yh),back=f/((yb-yh)*h),img=im);s.wd=wd
        P=s.sc.world(dx,dy);P[1]=1.;P[2]-=back;s.P=P;s.f=s.sc.f*H/s.sc.h*z0;s.z=z0;s.D=s.f*wd/W*.985
        s.a=dict(p=np.zeros(3),y=yaw0,t=pit0);s.b=dict(p=np.array([P[0],1-wd*AS/2,P[2]-s.D]),y=-s.sc.y0,t=-s.sc.p0);s.h=hand(abs(hash(str(i)))%99,.8)
    def pose(s,k,t,life=1.):
        e=k;q=s.a['p']*(1-e)+s.b['p']*e;L=s.h(t)*life*(1-e);w=(1-e)*life
        # walk bob
        return dict(pos=(q[0]+L[0]+w*.012*math.sin(6*t),q[1]+L[1]-w*.012*abs(math.sin(6*t)),q[2]),yaw=s.a['y']*(1-ease(e))+s.b['y']*ease(e)+L[3],pitch=s.a['t']*(1-ease(e))+s.b['t']*ease(e)+L[4],roll=L[5],zoom=s.z)
    def draw(s,k,t,op,nxt,life=1.,spill=(200,225,255),dk=1.):
        q=s.pose(k,t,life);fr=s.sc.shot(**q);S=lambda x,y,z:s.sc.scr(s.P+np.array([x,y,z]),**q);wd=s.wd;ht=wd*AS;f_=.075*wd;th=.10*wd
        if S(0,0,0)[0]>1e5:return fr
        # shadow on the ground + contact
        if dk>0: fr=soft(fr,[S(-wd/2-f_,0,0),S(wd/2+f_,0,0),S(wd*1.9,0,wd*1.25),S(wd*.85,0,wd*1.25)],0,.55*dk,18)
        fr=soft(fr,[S(-wd/2-f_*1.6,0,-.12*wd),S(wd/2+f_*1.6,0,-.12*wd),S(wd/2+f_,0,th),S(-wd/2-f_,0,th)],0,.6,8)
        if op>0:
            sp=[S(-wd/2,0,0),S(wd/2,0,0),S(wd*(.5+.9*op),0,-1.7*wd),S(-wd*(.5+.9*op),0,-1.7*wd)]
            if min(p[1] for p in sp)>-9e3 and max(abs(p[0]) for p in sp)<9e3: fr=soft(fr,sp,spill,(.26 if dk<.9 else .05)*op,26,True)
        # frame (posts, head) with a little depth
        C=lambda b,g:np.full((8,8,3),b,np.uint8)
        A=[S(-wd/2-f_,-ht-f_,0),S(wd/2+f_,-ht-f_,0),S(wd/2+f_,0,0),S(-wd/2-f_,0,0)];fr=quad(fr,np.full((8,8,3),(52,64,88),np.uint8),A)
        I=[S(-wd/2,-ht,0),S(wd/2,-ht,0),S(wd/2,0,0),S(-wd/2,0,0)]
        # what is behind the door
        ws=abs(I[1][0]-I[0][0])/W;g=.60+.40*np.clip(ws,0,1)**.8
        cw,ch=int(W*g),int(H*g);c=nxt[(H-ch)//2:(H-ch)//2+ch,(W-cw)//2:(W-cw)//2+cw];fr=quad(fr,c,I)
        if ws<.97:  # reveals inside the frame
            for sx in(-1,1): fr=quad(fr,np.full((8,8,3),(34,42,60) if sx<0 else (44,54,76),np.uint8),[S(sx*wd/2,-ht,0),S(sx*(wd/2-.0),-ht,th),S(sx*(wd/2-.0),0,th),S(sx*wd/2,0,0)])
        if op<1.02:
            a=math.radians(100)*op
            for sx,L in((-1,LL),(1,LR)):
                x0=sx*wd/2;x1=x0-sx*wd/2*math.cos(a);z1=wd/2*math.sin(a);p=[S(x0,-ht,0),S(x1,-ht,z1),S(x1,0,z1),S(x0,0,0)] if sx<0 else [S(x1,-ht,z1),S(x0,-ht,0),S(x0,0,0),S(x1,0,z1)]
                if (p[1][0]-p[0][0])>1.5: fr=quad(fr,L,p,sh=1-.42*math.sin(a))
            if op<=0.01: c0,c1=S(0,-ht,0),S(0,0,0);cv2.line(fr,tuple(np.int32(c0)),tuple(np.int32(c1)),(10,12,18),max(1,int(5*ws)),cv2.LINE_AA)
        # frame outline
        cv2.polylines(fr,[np.int32(I)],True,(84,104,138),max(1,int(3*ws)),cv2.LINE_AA);return fr
def dim0(im):
    h,w=im.shape[:2];y,x=np.mgrid[0:h,0:w].astype(np.float32);m=np.exp(-(((x/w-.5)/.20)**2+((y/h-.56)/.34)**2)*.8);m=.20+.95*m;return np.clip(im*m[...,None]*np.float32([1.06,1.,.94]),0,255).astype(np.uint8)
G=dict(con=1.08,sat=1.06,warm=.03,teal=.03)
def st(d,**k): return St(d['photo'],d['horizon'],d['far'],d.get('x',.5),d['y'],d.get('width',.85),xv=.5,**k)
S=[st(C['start'],img=dim0(look(photo(C['start']['photo'],up=1.5),**{**G,'sat':.8})) if C['start'].get('dark',True) else None,**({} if C['start'].get('dark',True) else G))]+[st(d,**G) for d in SG]
LS=C['last'];_vs=ground(LS['photo'],LS['horizon'],LS['far'],.5);_vs.im=look(photo(LS['photo'],up=1.5),1.10,1.05,.02,0,.95,.03)
VM=Move(_vs,dict(zoom=1.10),dict(z=1.0,zoom=1.13),seed=4,amp=.6);NL=NS+1
T=[0,4.0]+[4.0+1.72*(q+1) for q in range(NS)];OP=[(2.75,3.45)]+[(T[q]+.80,T[q]+1.18) for q in range(1,NL)];TE=T[-1]+2.0;TT=TE+2.3
first=[None]*(NL+1)
def start(i):
    if first[i] is None: first[i]=VM(0,0) if i==NL else S[i].draw(0,0,0,start(i+1),life=0,dk=.35 if i==0 else 1.)
    return first[i]
[start(i) for i in range(NL,-1,-1)]
def zk(i,t):
    a,b=T[i],T[i+1];u=np.clip((t-a)/(b-a),0,1)
    return .30*u**1.15+.70*u**5.2 if i==0 else .22*u+.78*u**2.6
HIT=[o[0]+.02 for o in OP]
def frame(n):
    t=n/FPS;i=max(j for j in range(NL+1) if T[j]<=t)
    if i==NL: fr=VM(min(1.2,(t-T[NL])/(TT-T[NL])),t-T[NL])
    else:
        o=OP[i];op=eo((t-o[0])/(o[1]-o[0]),2.2)*1.03 if t>o[0] else 0;q=1-(1-min(1,(t-T[i])/.25)) if i else 1
        fr=S[i].draw(zk(i,t),t-T[i],op,start(i+1),life=min(1,(t-T[i])/.5),dk=.35 if i==0 else 1.)
    if i==0: fr=cv2.convertScaleAbs(fr,alpha=float(np.clip(.82+t/.6,0,1)))
    # light bloom as every threshold is crossed
    for a in T[1:]:
        if abs(t-a)<.2: fr=flash(fr,.34*(1-abs(t-a)/.2)**2)
    fr=glow(fr,215,.22);fr=jolt(fr,shake(t,HIT,12))
    if t>3.4: fr=dark(fr,820,60,.42*min(1,(t-3.4)*4))
    h=C['hook'];o=C.get('opened');l=C['last']
    fr=tt(fr,t,h[0],300,-.45,3.05,en=h[1],size=132,esz=40)
    if o: fr=tt(fr,t,o[0],300,3.35,4.28,en=o[1],size=112,esz=38)
    for j,d in enumerate(SG): fr=tt(fr,t,d['ar'],300,max(T[j+1]+.1,4.32),T[j+2]-.12,en=d['en'],size=112,esz=38,style='slam',fout=.1)
    fr=tt(fr,t,l['ar'],300,T[NL]+.15,TE-.05,en=l['en'],size=116,esz=38)
    if TE-.1>t>3.5 and C.get('tag'): fr=tag(fr,C['tag'])
    e=C.get('end');fr=end(fr,t,TE,*(e or []));return finish(fr,n,.26)
def score(out):
    import sound as A;from sound import strings,brass,drums,taiko,choir,subdrop,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz
    m.add(drone(Z('D1'),4.2),0,-10)
    for i in range(6): m.add(A.step(seed=i),.18+i*.46,-9+i*.4,(-1)**i*.12,'hall',-5)
    for t,db in((0,-9),(1.3,-8),(2.55,-6)): m.add(taiko(48,1.6),t,db,0,'hall',-6)
    m.add(revcym(1.5),HIT[0]-1.5,-9);m.add(A.riser(1.4),HIT[0]-1.4,-15)
    def creak(d=.6):
        k=A.T(d);f=180+120*np.sin(k*9)+90*k/d;ph=np.cumsum(f)/A.SR;return A.norm(A.bp(np.sign(np.sin(2*np.pi*ph))*(.6+.4*np.sin(2*np.pi*31*k))+.3*A.nz(k),500,2600)*np.minimum(1,k*20)*np.clip((d-k)*8,0,1))
    for i,h in enumerate(HIT):
        m.add(A.doorclose(),h-.06,-7,0,'hall',-6);m.add(creak(.55 if i==0 else .3),h,-19,.1,'hall',-6);drums(m,h+.03,-3 if i in(0,NL-1) else -6);m.add(A.whoosh(.8,700),T[i+1]-.45,-8)
    root=(['D2','Bb1','F2','C2']*3)[:NL-1]+['D2']
    for i,r in enumerate(root):
        a=T[i+1]-.55;b=(T[i+2]-.55) if i<NL-1 else TT-.2;d=b-a+.4;m.add(brass(Z(r),d),a,-9,0,'hall',-8);f=Z(r)*2
        for q,g in((f,-12),(f*1.5,-14),(f*2,-14)): m.add(strings(q,d,.25,.4,seed=i),a,g,0,'hall',-9)
    ost(m,HIT[0]+.05,T[NL],.2125,['D4','A4','F4','A4','D5','A4','F4','A4'],-15,4,True,-5)
    if C.get('site_sound'):      # the user's own clip, heard behind the doors
        for q in range(1,NL): m.add(A.real(C['site_sound'],3+3*q,T[q+1]-T[q]+.2)*3,T[q],-10)
    m.add(choir([Z('D4'),Z('F4'),Z('A4')],4.2,.5,1.6),T[NL]-.1,-10,0,'hall',-6);m.add(crash(),T[NL],-15);m.add(subdrop(),T[NL],-6)
    for i,q in enumerate(('D5','F5','A5','D6')): m.add(A.piano(Z(q),2.4,1,i),TE+i*.16,-12,0,'hall',-7)
    A.master(m,out)
if __name__=='__main__': run(name,TT,frame,score,[0,1.5,2.9,3.3,3.8]+[x for q in range(1,NL) for x in(T[q]+.4,T[q]+1.2,T[q]+1.6)]+[T[NL]+1,TE+1.8])
