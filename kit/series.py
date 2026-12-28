"""SERIES reel: numbered episodes. Each one shows a stage with real shots, then a model house gets its next part, then the next episode is named.
Use:  REEL_DIR=/work python3 series.py plan.json sheet   then   ... all
"number" 1 to 6 chooses the part of the house: 1 pit, 2 foundations, 3 steel, 4 slabs and columns, 5 walls, 6 finished with lights on. Exactly 4 shots. Post the six on six days in a row."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
N=int(C['number'])
I8=lambda p:tuple(int(v) for v in np.round(np.float32(p)*8))
class L:
    def __init__(s): s.f=np.zeros((H,W,3),np.uint8);s.l=np.zeros((H,W,3),np.uint8)
    def ln(s,p,q,col,w=3,k=1.): cv2.line(s.l,I8(p),I8(q),tuple(int(v*k) for v in col),w,cv2.LINE_AA,3)
    def poly(s,P_,col,a):
        x0,y0=np.maximum(P_.min(0).astype(int)-2,0);x1,y1=np.minimum(P_.max(0).astype(int)+3,(W,H))
        if x1<=x0 or y1<=y0:return
        r=np.zeros((y1-y0,x1-x0,3),np.uint8);cv2.fillConvexPoly(r,np.int32(np.round((P_-[x0,y0])*8)),tuple(int(v*a) for v in col),cv2.LINE_AA,3);s.f[y0:y1,x0:x1]=cv2.add(s.f[y0:y1,x0:x1],r)
    def dot(s,p,r,col,k=1.): cv2.circle(s.l,tuple(np.int32(p)),r,tuple(int(v*k) for v in col),-1,cv2.LINE_AA)
    def put(s,fr): g=cv2.resize(cv2.GaussianBlur(cv2.resize(s.l,(W//4,H//4),interpolation=cv2.INTER_AREA),(0,0),4.5),(W,H));return cv2.add(cv2.add(cv2.add(fr,s.f),cv2.convertScaleAbs(g,alpha=1.35)),s.l)
S=[Shot(d,2.1 if i==0 else 1.4) for i,d in enumerate(C['shots'])];NX=Shot(C['next_shot'],3.) if C.get('next_shot') else None
CU=[0,2.0,3.3,4.6];TH=5.9;TE=8.6;TT=TE+2.5
def at(s,u,v): return s.at(u,v)
AM=(24,142,250);CY=(225,175,115);SD=(110,165,215);ST=(130,190,235);CN=(205,200,195)
yy=np.linspace(0,1,H)[:,None];xx=np.linspace(-1,1,W)[None];g_=np.exp(-((yy-.55)/.34)**2-(xx/.95)**2)[...,None];BK=np.clip(np.float32([48,29,16])*g_+np.float32([14,9,6]),0,255).astype(np.uint8)
def cam(v):
    az=math.radians(-135+27*(1-math.exp(-v/2.)));el=math.radians(21+5*(1-math.exp(-v/2.)));d=30.-2.*(1-math.exp(-v/2.));tg=np.array([5.,4.,(-.4,-.3,2.1,2.2,2.4,2.6)[N-1]]);e=tg+d*np.array([math.cos(el)*math.cos(az),math.cos(el)*math.sin(az),math.sin(el)]);f=(tg-e)/np.linalg.norm(tg-e);r=np.cross(f,[0,0,1]);r/=np.linalg.norm(r);return e,r,np.cross(r,f),f
def pr(p,c): q=np.atleast_2d(np.array(p,float))-c[0];x,y,z=q@c[1],q@c[2],q@c[3];return np.stack([W/2+x/z*2250,H*.50-y/z*2250],1)
def seg(l,a,b,c,col,w,k,g=1.):
    if k<=0 or g<=0:return
    a=np.array(a,float);b=np.array(b,float);P=pr([a,a+(b-a)*min(1,g)],c);l.ln(P[0],P[1],col,w,k)
def quad(l,Q_,c,col,a): l.poly(pr(Q_,c),col,a)
def box(l,x,y,z0,z1,s,c,col,k,g=1.,f=.10,w=3):
    z1=z0+(z1-z0)*g;p=[(x-s,y-s),(x+s,y-s),(x+s,y+s),(x-s,y+s)]
    for i in range(4):
        a,b=p[i],p[(i+1)%4];seg(l,(*a,z0),(*b,z0),c,col,w,k);seg(l,(*a,z1),(*b,z1),c,col,w,k);seg(l,(*a,z0),(*a,z1),c,col,w,k);quad(l,[(*a,z0),(*b,z0),(*b,z1),(*a,z1)],c,col,f*k)
GX,GY=(.4,5.,9.6),(.4,4.,7.6);RC=[(0,0),(10,0),(10,8),(0,8)]
WIN=[('y',0,1.2,3.,1.0,2.2),('y',0,6.8,8.8,1.0,2.2),('y',0,1.2,3.,4.1,5.3),('y',0,4.1,5.9,3.4,5.3),('y',0,6.8,8.8,4.1,5.3),('x',0,1.4,3.2,1.0,2.2),('x',0,4.8,6.6,1.0,2.2),('x',0,1.4,3.2,4.1,5.3),('x',0,4.8,6.6,4.1,5.3)]
if N>=5:
    if N==6:                                                                # travertine, like the real villa
        def stn(w,h,seed):
            r=np.random.default_rng(seed);g=np.zeros((int(h*64),int(w*64),3),np.float32);tw,th=77,38
            for j in range(g.shape[0]//th+1):
                for i in range(-1,g.shape[1]//tw+1): x=i*tw+(j%2)*tw//2;v_=r.uniform(.93,1.05);cv2.rectangle(g,(x,j*th),(x+tw,j*th+th),(142*v_,172*v_,192*v_),-1);cv2.rectangle(g,(x,j*th),(x+tw,j*th+th),(104,128,146),1)
            n=cv2.GaussianBlur(r.normal(0,1,g.shape[:2]),(0,0),sigmaX=9,sigmaY=.8)*34+r.normal(0,1,g.shape[:2])*3;g=np.clip(g+n[...,None],0,255);hh_=g.shape[0]
            for z in(3.0,6.0): y=hh_-int(z*64);g[max(0,y-9):y+9]=(66,78,88)
            return g.astype(np.uint8)
        TEX={'y':stn(10,6.2,1),'x':stn(8,6.2,2)}
    else:
        def blk(w,h,seed):
            r=np.random.default_rng(seed);g=np.zeros((int(h*64),int(w*64),3),np.float32);g[:]=(118,124,128);tw,th=52,26
            for j in range(g.shape[0]//th+1):
                for i in range(-1,g.shape[1]//tw+1): x=i*tw+(j%2)*tw//2;v_=r.uniform(.86,1.12);cv2.rectangle(g,(x+2,j*th+2),(x+tw-2,j*th+th-2),(134*v_,143*v_,150*v_),-1)
            n=r.normal(0,1,g.shape[:2]);n=cv2.GaussianBlur(n,(0,0),1)*22+cv2.resize(r.normal(0,1,(h_:=int(h*3),int(w*3))),(g.shape[1],g.shape[0]),interpolation=2)*7;return np.clip(g+n[...,None],0,255).astype(np.uint8)
        TEX={'y':blk(10,6.2,1),'x':blk(8,6.2,2)}
def house(v):
    c=cam(v);l=L()
    for i in range(-6,18,2): seg(l,(i,-5,0),(i,13,0),c,(60,42,28),1,1.);
    for i in range(-5,14,2): seg(l,(-6,i,0),(16,i,0),c,(60,42,28),1,1.)
    def part(n):                                                          # how far this part is built, how bright, which colour
        if n>N: return 0,0,None
        if n<N: return (0,0,None) if (n==3 and N>4) or (n==5 and N>5) else (1.,.62 if N<5 else .34,None)
        g=float(ease(np.clip((v-.25)/1.15,0,1)));return g,1.15+.15*math.sin(v*6),AM
    g,k,q=part(1)                                                         # the pit
    if g: 
        z=-1.5*g;col=q or SD
        for i in range(4): a,b=RC[i],RC[(i+1)%4];seg(l,(*a,0),(*b,0),c,col,3,k);seg(l,(*a,z),(*b,z),c,col,3,k);seg(l,(*a,0),(*a,z),c,col,3,k);quad(l,[(*a,0),(*b,0),(*b,z),(*a,z)],c,col,.10*k)
        quad(l,[(*a,z) for a in RC],c,col,.10*k)
    g,k,q=part(2)
    if g:
        for i,x in enumerate(GX):
            for j,y in enumerate(GY): box(l,x,y,-1.5,-.9,.62,c,q or CN,k,float(np.clip(g*2.2-(i+j)*.3,0,1)),.13)
    g,k,q=part(3)
    if g:
        for x in GX:
            for y in GY:
                for dx,dy in((-.16,-.16),(.16,-.16),(.16,.16),(-.16,.16)): seg(l,(x+dx,y+dy,-.9),(x+dx,y+dy,6.),c,q or ST,2,k,g)
                for z in np.arange(-.6,6*g,.6 if q else 1.2):
                    if z<-.9+6.9*g: pts=[(x-.16,y-.16),(x+.16,y-.16),(x+.16,y+.16),(x-.16,y+.16)];[seg(l,(*pts[i],z),(*pts[(i+1)%4],z),c,q or ST,1,k) for i in range(4)]
        for i in range(1,10): seg(l,(i,0,0),(i,8,0),c,q or ST,1,k*.8,g)
        for i in range(1,8): seg(l,(0,i,0),(10,i,0),c,q or ST,1,k*.8,g)
    g,k,q=part(4)
    if g:
        for i,z in enumerate((0,3.,6.)):
            u=float(np.clip(g*3-i,0,1));col=q or CN
            if u>0:
                R=[(x*1.,y*u) for x,y in RC]
                for h in(z,z+.25): [seg(l,(*R[a],h),(*R[(a+1)%4],h),c,col,3,k) for a in range(4)]
                quad(l,[(*a,z+.25) for a in R],c,col,.16*k)
            if i<2 and u>=1:
                for x in GX:
                    for y in GY: box(l,x,y,z+.25,z+3,.2,c,col,k*.9,float(np.clip(g*3-i-.4,0,1)),.12,2)
    fr=l.put(BK.copy())
    if N<5: return fr
    g5=float(ease(np.clip((v-.2)/1.4,0,1))) if N==5 else 1.;g6=float(ease(np.clip((v-.3)/1.4,0,1))) if N==6 else 0.;l=L();top=0.
    def face(T,P,sh):                                                      # real texture put on a wall
        P=np.float32(P);x0,y0=np.maximum(np.floor(P.min(0)).astype(int)-2,0);x1,y1=np.minimum(np.ceil(P.max(0)).astype(int)+3,(W,H));h_,w_=T.shape[:2];M=cv2.getPerspectiveTransform(np.float32([[0,h_],[w_,h_],[w_,0],[0,0]]),P-np.float32([x0,y0]));o=cv2.warpPerspective(T,M,(int(x1-x0),int(y1-y0)),flags=cv2.INTER_AREA);m=np.zeros(o.shape[:2],np.uint8);cv2.fillConvexPoly(m,np.int32((P-[x0,y0])*16),255,cv2.LINE_AA,4);m=m[...,None]/255.;r=fr[y0:y1,x0:x1];r[:]=(r*(1-m)+o*sh*m).clip(0,255).astype(np.uint8)
    for f0,TX in((.25,0),(3.25,1)):
        h=(3.0 if f0<1 else 2.75)*float(np.clip(g5*2-(f0>1),0,1))
        if h<=.02: continue
        top=f0+h
        if h>2.7 and f0>1 or N==6 or h>.05:
            q=pr([(0,0,top),(10,0,top),(10,8,top),(0,8,top)],c)
        for ax,wd,sh in(('x',8,.62),('y',10,1.0)):
            pt=(lambda u,z:(u,0,z)) if ax=='y' else (lambda u,z:(0,u,z));T=TEX[ax];hh_=int(h/6.2*T.shape[0]);yb=T.shape[0]-int((f0-.25)/6.2*T.shape[0]);face(T[max(0,yb-hh_):yb] if ax=='y' else T[max(0,yb-hh_):yb,::-1],pr([pt(0,f0),pt(wd,f0),pt(wd,top),pt(0,top)],c),sh*(.85+.25*(N==6)))
            k=1. if N==5 else .25;seg(l,pt(0,top),pt(wd,top),c,AM,4 if N==5 else 2,k);[seg(l,pt(u,.25),pt(u,top),c,AM if N==5 else CY,2,.5*k+.1) for u in(0,wd)]
    if top>5.9:
        a_=np.clip(g5*8-7,0,1);q=pr([(0,0,6.),(10,0,6.),(10,8,6.),(0,8,6.)],c).astype(np.float32);o=fr.copy();cv2.fillConvexPoly(o,np.int32(q*16),(96,104,110),cv2.LINE_AA,4);cv2.addWeighted(o,float(a_),fr,1-float(a_),0,fr)
        for p0,p1,sh in(((10,0),(10,8),.5),((10,8),(0,8),.42)): face(TEX['x'][:200],pr([(*p0,6.),(*p1,6.),(*p1,6.7*a_+6*(1-a_)),(*p0,6.7*a_+6*(1-a_))],c),sh)
        for p0,p1,sh,ax in(((0,0),(0,8),.62,'x'),((0,0),(10,0),1.,'y')): face(TEX[ax][:60],pr([(*p0,6.),(*p1,6.),(*p1,6.7*a_+6*(1-a_)),(*p0,6.7*a_+6*(1-a_))],c),sh)
    for i,(ax,fx,a,b,z0,z1) in enumerate(WIN+[('y',0,4.2,5.8,.25,2.8)]):
        if top<z1: continue
        pt=(lambda u,z:(u,0,z)) if ax=='y' else (lambda u,z:(0,u,z));Q=pr([pt(a,z0),pt(b,z0),pt(b,z1),pt(a,z1)],c);cv2.fillConvexPoly(fr,np.int32(Q*16),(26,20,16),cv2.LINE_AA,4)
        u=float(np.clip(g6*len(WIN)*1.15-i,0,1)) if N==6 else 0.
        for p in range(4): l.ln(Q[p],Q[(p+1)%4],AM if N==5 else (90,170,240),3,.7 if N==5 else .25+.75*u)
        if u: cv2.fillConvexPoly(fr,np.int32(Q*16),tuple(int(26*(1-u)+w_*u*(.62 if i==9 else 1)) for w_ in(72,152,238)),cv2.LINE_AA,4);l.poly(Q,(10,34,60),.5*u)
    if N==6:
        for i in range(-4,15,3): seg(l,(i,-3.2,0),(i,-3.2,.5),c,(120,205,255),5,g6)
        for i in range(4): p,q2=[(0,0),(10,0),(10,8),(0,8)][i],[(10,0),(10,8),(0,8),(0,0)][i];seg(l,(*p,6.7),(*q2,6.7),c,AM,4,.9,g6)
    return l.put(fr)
def bar(fr,t,a=1.):                                                         # six pieces, the finished ones are gold
    for i in range(6):
        x0=150+i*132;on=i<N;p=1. if i<N-1 else float(ease(np.clip((t-TH-.3)/1.1,0,1)));cv2.rectangle(fr,(W-x0-112,1560),(W-x0,1574),(70,62,56),-1)
        if on and p>0: cv2.rectangle(fr,(int(W-x0-112*p),1560),(W-x0,1574),GOLD,-1)
def frame(n):
    t=n/FPS
    if t<TH:
        j=max(i for i,c in enumerate(CU) if t>=c-1e-6);v=t-CU[j];d=(CU+[TH])[j+1]-CU[j];fr=S[j].at(v/d if j%2==0 or S[j].c is not None else 1-v/d,v)
        pz=.14*math.exp(-v*12)
        if pz>.004: fr=cv2.warpAffine(fr,cv2.getRotationMatrix2D((W/2,H/2),0,1+pz),(W,H))
        if j: fr=blurmove(fr,max(0,.10-v)*800,j%2)
        if j==0: fr=(fr*(1-.30*np.exp(-((np.arange(H)-560)/420.)**2))[:,None,None]).astype(np.uint8)
    elif t<TE: fr=house(t-TH)
    else:
        fr=house(t-TH) if NX is None else NX.at(.2+.2*(t-TE),(t-TE));p=float(ease(np.clip((t-TE)/.5,0,1)));fr=cv2.GaussianBlur(fr,(0,0),5) if NX is not None else fr
    fr=glow(fr,205,.30);fr=dust(fr,t,.32);fr=jolt(fr,shake(t,[.32]+CU[1:]+[TH],9,11));fr=flash(fr,.5*math.exp(-(t-TH)*9) if TH<=t<TE else .22*math.exp(-(t-.32)*12) if .32<=t<1 else 0)
    if t<CU[1]:
        a=float(np.clip((CU[1]-t)/.08,0,1));L_=_ar(C['episode'][0],120,960,WHITE,GOLD,1.4);put(fr,L_,W/2,330,a);put(fr,_en(C['episode'][1],33,600,1.6,WHITE,1.2),W/2,400,a)
        p=float(eo(np.clip((t+.05)/.30,0,1),4));z=1+.55*(1-p);w=AR(C['title'][0])['a'].shape[1];sz=min(330,930/w*100);X=_ar(C['title'][0],sz*z,1700,WHITE,WHITE,1.6);put(fr,X,W/2,700+C.get('title_down',0),a*min(1,p*1.6+.25));put(fr,_en(C['title'][1],60,800,10.,GOLD,1.3),W/2,815+C.get('title_down',0),a*float(np.clip((t-.12)/.2,0,1)))
    fr=tt(fr,t,C['fact'][0],360,CU[1]+.06,TH-.03,en=C['fact'][1],size=150,esz=38,maxw=1000,shade=1.6,fout=.08)
    if TH<=t<TE:
        fr=tt(fr,t,C['series'][0],330,TH+.05,TE-.02,en=C['series'][1],size=140,esz=42,maxw=960,fout=.12);bar(fr,t);put(fr,_en(f'{N} / 6',46,800,3.,GOLD,1.),W/2,1645)
    if CU[1]<t<TH: fr=tag(fr,C.get('small','شغل حقيقي من مواقعنا'),1745,31,.7)
    elif TH<=t<TE: fr=tag(fr,'رسم توضيحي',1745,31,.7)
    fr=end(fr,t,TE,lead=C['next'][0],en_=C['next'][1]);return finish(fr,n,.26)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz;0
    m.add(drone(Z('D1'),TE),0,-20)
    # signature: four notes, the same in every episode
    for i,(q,x) in enumerate((('D4',.32),('F4',.72),('A4',1.12),('D5',1.52))): m.add(A.piano(Z(q),2.6,1,i),x,-9,(-1)**i*.2,'hall',-4);(N>=3) and m.add(A.piano(Z(q)*2,2.2,1,i),x,-17,0,'hall',-4)
    m.add(taiko(44,2.2),.0,-3,0,'hall',-5);m.add(A.boom(38,2.2),.0,-7);m.add(revcym(.5),CU[1]-.5,-15)
    ost(m,CU[1],TH-.05,.325/1.,['D3','A3','F3','A3'] if N<4 else ['D3','A3','F3','A3','D4','A3','F3','A3'],-19+N,4)
    for i in range(int((TH-CU[1])/.325)):
        if i%4==0 or (N>1 and i%4==3) or (N>3 and i%2==0): m.add(taiko(50 if i%4==0 else 68,1.),CU[1]+i*.325,-6 if i%4==0 else -14,(-1)**i*.2,'hall',-7)
    ch=[('D2','D3','A3'),('Bb1','Bb2','F3'),('C2','C3','G3')];hi=[('F4','D5'),('D4','Bb4'),('E4','C5')]
    for i in range(3):
        for q in ch[i]+(hi[i] if N>=2 else ()): m.add(strings(Z(q),1.33,.08,.2,2400+200*N),CU[1+i],-13,0,'hall',-7)
        if N>=4: m.add(brass(Z(ch[i][1]),1.3,1100+100*N),CU[1+i],-15,0,'hall',-7)
        m.add(taiko(47,1.8),CU[1+i],-5,0,'hall',-6);m.add(A.whoosh(.25,1400,.6),CU[1+i]-.13,-14)
    m.add(revcym(.6),TH-.6,-12);m.add(taiko(44,2.4),TH,-2,0,'hall',-5);m.add(A.boom(38,2.4),TH,-5);m.add(crash(),TH,-19)
    for q in(('D2','D3','A3','Fs4') if N<6 else ('D2','D3','A3','Fs4','A4','D5')): m.add(strings(Z(q),TT-TH,.1,1.2),TH,-12,0,'hall',-6)
    if N>=5: m.add(choir([Z('D4'),Z('Fs4'),Z('A4')],TT-TH,.4,1.2),TH,-13,0,'hall',-5)
    for i in range(12): m.add(A.click(900+110*i,190),TH+.25+i*.095,-15,(-1)**i*.3,'hall',-7)
    for i,(q,x) in enumerate((('D4',.35),('Fs4',.75),('A4',1.15),('D5',1.55))): m.add(A.piano(Z(q),2.6,1,i),TH+x,-10,(-1)**i*.2,'hall',-4)
    m.add(taiko(48,1.8),TE,-7,0,'hall',-6)
    for i,(q,x) in enumerate((('A4',.4),('D5',.9))): m.add(A.piano(Z(q),2.4,1,i),TE+x,-11,0,'hall',-4)
    ss=C.get('site_sound')                                                # {"clip":"a.mp4","at":20}
    if ss: m.add(A.real(ss['clip'],ss.get('at',0.),TH-.2,fin=.1,fout=.2),.1,-14)
    A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.1,1.5,2.6,3.9,5.2,6.3,6.9,8.2,9.8])
