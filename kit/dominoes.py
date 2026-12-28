"""DOMINO reel: seven real stages stand like dominoes, one falls and takes the rest, then a gold stop holds them.
Use:  REEL_DIR=/work python3 dominoes.py plan.json sheet   then   ... all
Exactly 7 stages, each with its own real photo ("x" = the point to look at, 0 to 1). Good words: a late day, a cheap price, a skipped check."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
SW,SH=2.05,3.5;TH=.34;GAP=1.72;NS=7                                          # width, height, thickness, step
PX=[(d['photo'],d.get('x',.5),d.get('light',1.)) for d in C['stages']];LB=[d['ar'] for d in C['stages']];EN=[d['en'] for d in C['stages']];assert len(PX)==7,'give exactly 7 stages'
TW_,TH_=620,int(620*SH/SW)
def card(i):
    n,cx,ex=PX[i];a=photo(n,up=1.);h,w=a.shape[:2];cw=h*TW_/TH_;x=int(np.clip(cx*w-cw/2,0,max(0,w-cw)));a=a[:,x:x+int(min(cw,w))];h2=int(a.shape[1]*TH_/TW_);a=a[:h2] if h2<h else a;a=look(cv2.resize(a,(TW_,TH_),interpolation=2),1.2,1.08,.02,0,ex,.08)
    g=np.clip((np.arange(TH_)-TH_*.62)/(TH_*.3),0,1)[:,None,None]*.84;a=(a*(1-g)+np.float32([16,13,12])*g).astype(np.uint8);b=np.zeros((H,W,3),np.uint8);b[:TH_,:TW_]=a;put(b,_ar(LB[i],150,520,WHITE,GOLD,1.),TW_//2,int(TH_*.855),1.);put(b,_en(EN[i],40,600,4.,GOLD,1.),TW_//2,int(TH_*.935),1.);a=b[:TH_,:TW_].copy();cv2.rectangle(a,(0,0),(TW_-1,TH_-1),(36,34,33),14);cv2.rectangle(a,(9,9),(TW_-10,TH_-10),GOLD if i==6 else (120,150,170),3);return a
CARD=[card(i) for i in range(NS)];r=np.random.default_rng(3)
def cc(h,w,b): n=cv2.GaussianBlur(r.normal(0,1,(h,w)).astype(np.float32),(0,0),1.)*20+cv2.resize(r.normal(0,1,(h//30+2,w//30+2)).astype(np.float32),(w,h),interpolation=2)*6;return np.clip(np.float32(b)+n[...,None],0,255).astype(np.uint8)
SIDE=cc(700,70,(112,122,130));TOP=cc(70,420,(150,160,168));BACK=cc(700,420,(84,92,98));GLD=cc(700,420,(40,150,240));GLDS=cc(700,70,(26,112,190))
def mk(e,tg,f):
    e,tg=np.array(e,float),np.array(tg,float);d=(tg-e)/np.linalg.norm(tg-e);x=np.cross(d,[0,0,1]);x/=np.linalg.norm(x);return e,x,np.cross(x,d),d,f
def pr(c,P): q=np.atleast_2d(np.float64(P))-c[0];z=np.maximum(q@c[3],.05);return np.stack([W/2+q@c[1]/z*c[4],H*.52-q@c[2]/z*c[4]],1).astype(np.float32)
def quad(fr,T,P,sh,al=1.):
    if (P[:,0].max()<0) or P[:,0].min()>W or P[:,1].max()<0 or P[:,1].min()>H: return
    x0,y0=np.maximum(np.floor(P.min(0)).astype(int)-2,0);x1,y1=np.minimum(np.ceil(P.max(0)).astype(int)+3,(W,H))
    if x1<=x0 or y1<=y0: return
    h,w=T.shape[:2];M=cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]),P-np.float32([x0,y0]));o=cv2.warpPerspective(T,M,(int(x1-x0),int(y1-y0)),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE);m=np.zeros(o.shape[:2],np.uint8);cv2.fillConvexPoly(m,np.int32((P-[x0,y0])*16),255,cv2.LINE_AA,4);m=m[...,None]/255.*al;q=fr[y0:y1,x0:x1];q[:]=(q*(1-m)+np.clip(o*sh,0,255)*m).astype(np.uint8)
LX=np.array([-.55,-.5,.67]);LX/=np.linalg.norm(LX)
def slab(fr,c,x,phi,i,mir=False,al=1.,gold=False):                             # falls towards +x, the picture looks at -x
    s,k=math.sin(phi),math.cos(phi);b=x+TH
    def P(u,y,z): dx,dz=u-TH,z;X=b+dx*k+dz*s;Z=-dx*s+dz*k;return (X,y,-Z if mir else Z)
    w=SW/2;F=[('f',[P(0,w,SH),P(0,-w,SH),P(0,-w,0),P(0,w,0)],GLD if gold else CARD[i],np.array([-k,0,s])),('b',[P(TH,-w,SH),P(TH,w,SH),P(TH,w,0),P(TH,-w,0)],BACK,np.array([k,0,-s])),('t',[P(0,w,SH),P(TH,w,SH),P(TH,-w,SH),P(0,-w,SH)],TOP,np.array([s,0,k])),('s',[P(0,-w,SH),P(TH,-w,SH),P(TH,-w,0),P(0,-w,0)],GLDS if gold else SIDE,np.array([0,-1.,0])),('s',[P(TH,w,SH),P(0,w,SH),P(0,w,0),P(TH,w,0)],SIDE,np.array([0,1.,0]))]
    for t,Q,T,n in F:
        n=n*np.array([1,1,-1]) if mir else n;ct=np.mean(Q,0)
        if np.dot(n,c[0]-ct)<=0: continue
        n0=n*np.array([1,1,-1]) if mir else n;sh=.42+.80*max(0,float(np.dot(n0,LX)));quad(fr,T,pr(c,Q),sh,al)
PC=math.asin((GAP-TH)/SH)
def back_(p): return p+math.asin(np.clip((GAP*math.cos(p)-TH)/SH,-1,1))        # how far the one behind leans on the next
def angles(q,n=NS):                                                            # q: 0..n, how far the wave got
    a=[0.]*n;j=min(n-1,int(q));u=q-j;p=PC*min(1,u) if j<n-1 else (math.pi/2)*min(1,u)**1.6;a[j]=p
    if j<n-1 and u>=1: a[j]=PC
    for i in range(j-1,-1,-1): a[i]=back_(a[i+1])
    return a
yy=np.linspace(0,1,H)[:,None];xx=np.linspace(-1,1,W)[None]
BG=np.zeros((H,W,3),np.float32)
def bg(c):
    hz=float(pr(c,[(c[0][0]+c[3][0]*400,c[0][1]+c[3][1]*400,0)])[0,1]);y=np.arange(H)[:,None];s=np.exp(-((y-hz)/300.)**2-(xx/.9)**2)[...,None]*np.float32([62,44,34])+np.float32([15,11,10]);g=np.clip((y-hz)/(H-hz+1),0,1)[...,None]*(y>hz)[...,None]*np.exp(-(xx/.85)**2)[...,None]*np.float32([26,30,34]);return np.clip(s+g,0,255).astype(np.uint8)
def shadow(fr,c,x,phi,i):
    ln=SH*math.sin(phi)+.9*math.cos(phi)+TH;P=[(x-.12,-SW/2-.1,0),(x+ln+.1,-SW/2-.1+.35,0),(x+ln+.1,SW/2+.5,0),(x-.12,SW/2+.1,0)];q=pr(c,P);o=np.zeros((H//8,W//8),np.uint8);cv2.fillConvexPoly(o,np.int32(np.clip(q,-3000,4000)/8*16),255,cv2.LINE_AA,4);m=cv2.resize(cv2.GaussianBlur(o,(0,0),3),(W,H));return (fr*(1-m[...,None]/255.*.62)).astype(np.uint8)
def scene(c,A,gold=-1,rise=1.):
    fr=bg(c);O=sorted(range(len(A)),key=lambda i:-np.linalg.norm(np.array([i*GAP,0,1])-c[0]))
    if c[0][0]<0: O=sorted(range(len(A)),reverse=True)
    for i in O: slab(fr,c,i*GAP,A[i],i,True,1.)
    k=cv2.GaussianBlur(cv2.resize(fr,(W//2,H//2)),(0,0),2.2);fr=cv2.addWeighted(bg(c),.80,cv2.resize(k,(W,H)),.20,0)
    for i in O: fr=shadow(fr,c,i*GAP,A[i],i)
    for i in O: slab(fr,c,i*GAP,A[i],i)
    return fr
T0,TA,TF,T2_,T3,T4,TK=0.,1.55,4.75,6.0,6.75,8.9,6.75;TE=11.2;TT=TE+2.3
def wave(t):                                                                    # the fall: starts slow, gets faster, the last one takes its time
    v=t-TA
    if v<0: return .16*max(0,math.sin(max(0,t-.15)*5.2))*float(np.clip(1.3-t*.4,0,1))
    a=v/.42
    if a<1: return a**1.7
    b=1+(v-.42)/.33
    return min(b,6) if b<6 else 6+min(1,(v-.42-5*.33)/.62)
def camA(t):
    q=wave(t) if t>=TA else 0;x=float(np.interp(t,[0,TA,TA+.6,TF-.9,TF+.4,T2_],[0,.0,.6,6.6,8.2,8.7]));k=float(ease(np.clip((t-TF+1.2)/1.2,0,1)))
    e=(x-4.5+1.0*k,-5.0-1.4*k,2.35+1.1*k);return mk(e,(x+1.9+.3*k,.1,1.55-.2*k),1330)
def frame(n):
    t=n/FPS;v=0;fl=0
    if t<T2_: A=angles(wave(t));fr=scene(camA(t),A)
    elif t<T3:
        u=float(ease((t-T2_)/(T3-T2_)));q=T2_-(T2_-TA+.1)*u;fr=scene(camA(q),angles(wave(q)));g=np.random.default_rng(n)
        for _ in range(4): y=int(g.integers(0,H-40));hh=int(g.integers(6,26));fr[y:y+hh]=np.roll(fr[y:y+hh],int(g.integers(-60,60)),1)
    else:                                                                       # with a plan: a gold stop between one and two
        v=t-T3;c=mk((-4.9+.55*v,-5.4+.10*v,2.5+.15*v),(1.5+.42*v,.1,1.5),1330);h=float(1-math.exp(-v*9)*math.cos(v*16)) if v>0 else 0;s=v-.95;st=GAP*.50
        stop=math.asin(min(1,(st)/SH))*1.0;p=0. if s<0 else stop*min(1,(s/.36)**1.8) if s<.36 else stop*(1-.30*abs(math.sin((s-.36)*9))*math.exp(-(s-.36)*4.5));A=[p]+[0.]*(NS-1);fr=scene(c,A)
        # the stop: a gold post right after the first one
        x=TH+st;zt=SH*1.0*h;o=fr
        def post(Q,sh): P=pr(c,Q);cv2.fillConvexPoly(o,np.int32(P*16),tuple(float(min(255,b*sh)) for b in(44,160,250)),cv2.LINE_AA,4)
        w=.24;ys=(-SW/2-.32,-SW/2-.32+w)
        for y0 in((SW/2+.08),(-SW/2-.32)): post([(x,y0,0),(x,y0+w,0),(x,y0+w,zt),(x,y0,zt)],.95);post([(x,y0,0),(x+w,y0,0),(x+w,y0,zt),(x,y0,zt)],.68)
        z0=zt-.42;post([(x-.02,-SW/2-.32,z0),(x-.02,SW/2+.32,z0),(x-.02,SW/2+.32,zt),(x-.02,-SW/2-.32,zt)],1.15);post([(x,-SW/2-.32,zt),(x+w,-SW/2-.32,zt),(x+w,SW/2+.32,zt),(x,SW/2+.32,zt)],1.3)
        slab(fr,c,0,A[0],0)
        if 0<s-.36<.5: fl=.22*math.exp(-(s-.36)*16)
    fr=glow(fr,200,.30);fr=dust(fr,t,.35)
    hits=[TA+.42+i*.33 for i in range(6)]+[TA+.42+5*.33+.62];fr=jolt(fr,tuple(a+b for a,b in zip(shake(t,hits[:-1]+[T3+1.31],7,12),shake(t,[hits[-1]],30,6))))
    if t>=hits[-1] and t<T2_: fl=.3*math.exp(-(t-hits[-1])*12)
    fr=flash(fr,fl+(.3*math.exp(-(t-T3)*9) if t>=T3 else 0))
    fr=tt(fr,t,C['hook'][0],290,-.45,TA+.55,en=C['hook'][1],size=185,esz=48,maxw=985,shade=1.4,fout=.08)
    fr=tt(fr,t,C['fall'][0],290,TA+.75,T2_-.03,en=C['fall'][1],size=165,esz=42,maxw=985,shade=1.4,fout=.08)
    fr=tt(fr,t,C['plan'][0],290,T3+.12,T4-.03,en=C['plan'][1],size=165,esz=46,maxw=985,shade=1.4,fout=.08)
    fr=tt(fr,t,C['ask'][0],290,T4+.05,TE+.02,en=C['ask'][1],size=130,esz=38,maxw=1000,shade=1.4)
    if .3<t<TE: fr=tag(fr,'مراحل حقيقية من مشاريعنا',1790,30,.7)
    fr=end(fr,t,TE);return finish(fr,n,.26)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,drone
    m=A.Mix(TT);Z=A.hz;SR=A.SR;m.add(drone(Z('D1'),TA+.4),0,-16);m.add(taiko(44,2.),0,-5,0,'hall',-5)
    for i in range(4): m.add(A.click(1900 if i%2 else 1500,130),.05+i*.4,-10,0,'hall',-8)                                    # a clock
    for i in range(3): k=A.T(.4);m.add(A.norm(A.bp(A.nz(k),160,700)*np.sin(np.pi*k/.4)),.2+i*.6,-22,0)
    def clack(t,d,f=1.): k=A.T(.6);m.add(A.norm(A.bp(A.nz(k),500*f,3600*f)*np.exp(-k*46)+.9*np.sin(2*np.pi*88*f*k)*np.exp(-k*13)),t,d,0,'hall',-6)
    H_=[TA+.42+i*.33 for i in range(6)]
    for i,h in enumerate(H_): clack(h,-3,1+.05*i);m.add(taiko(50+3*i,1.4),h,-4,0,'hall',-6);m.add(A.whoosh(.25,1100+90*i,.7),h-.16,-14);m.add(brass(Z(('D2','Eb2','F2','G2','A2','Bb2')[i]),.5,1100+120*i),h,-12,0,'hall',-7)
    e=H_[-1]+.62;m.add(revcym(.6),e-.6,-13);m.add(taiko(36,2.8),e,1,0,'hall',-4);m.add(A.boom(31,2.6),e,0);m.add(subdrop(1.4),e,-9);clack(e,-1,.6)
    for q in('D2','A2','D3'): m.add(strings(Z(q),T2_-e,.02,.3,1500),e,-11,0,'hall',-6)
    k=A.T(T3-T2_);m.add(A.norm(A.bp(A.nz(k),700,5600)*(.6+.4*np.sin(2*np.pi*(16*k+14*k*k)))),T2_,-11)
    m.add(crash(),T3,-21);m.add(taiko(46,2.),T3,-4,0,'hall',-5);clack(T3+1.31,-2,1.3);m.add(A.norm(np.sin(2*np.pi*640*A.T(1.4))*np.exp(-A.T(1.4)*5)+.5*np.sin(2*np.pi*1710*A.T(1.4))*np.exp(-A.T(1.4)*8)),T3+1.31,-13,0,'hall',-5)
    for a,b,ch in((T3,T4+.1,('Bb2','F3','D4','F4')),(T4,TE+.1,('C3','G3','E4','G4')),(TE,TT,('D2','D3','A3','Fs4','D5'))):
        for q in ch: m.add(strings(Z(q),b-a,.12,.6),a,-12,0,'hall',-5)
    for i,q in enumerate(('D5','F5','Bb5','F5','D6','C6','G5','E5','G5','C6','A5','D6')): m.add(A.piano(Z(q),2.4,1,i),T3+.1+i*.42,-10,(-1)**i*.25,'hall',-4)
    m.add(taiko(48,2.),T4,-5,0,'hall',-5);m.add(taiko(44,2.),TE,-5,0,'hall',-5);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.1,1.9,2.4,3.0,3.6,4.1,5.4,7.2,8.2,10])
