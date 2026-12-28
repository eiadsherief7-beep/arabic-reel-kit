"""HOUSE reel: a model house builds itself in 10 seconds against a stopwatch, then three real photos and an honest line.
Use:  REEL_DIR=/work python3 house.py plan.json sheet   then   ... all
Change the words and the three real photos. Good hooks: "a whole house in 10 seconds", "count the steps", "which step is the most important?"."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
r=np.random.default_rng(3);RL=[Shot(q,2.) for q in C['shots']];assert len(RL)==3
def mk(e,tg,f):
    e,tg=np.array(e,float),np.array(tg,float);d=(tg-e)/np.linalg.norm(tg-e);x=np.cross(d,[0,0,1]);x/=np.linalg.norm(x);return e,x,np.cross(x,d),d,f
def pr(c,P): q=np.atleast_2d(np.float64(P))-c[0];z=np.maximum(q@c[3],.05);return np.stack([W/2+q@c[1]/z*c[4],H*.52-q@c[2]/z*c[4]],1).astype(np.float32)
def quad(fr,T,P,sh,al=1.):
    if (P[:,0].max()<0) or P[:,0].min()>W or P[:,1].max()<0 or P[:,1].min()>H: return
    x0,y0=np.maximum(np.floor(P.min(0)).astype(int)-2,0);x1,y1=np.minimum(np.ceil(P.max(0)).astype(int)+3,(W,H))
    if x1<=x0 or y1<=y0: return
    h,w=T.shape[:2];M=cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]),P-np.float32([x0,y0]));o=cv2.warpPerspective(T,M,(int(x1-x0),int(y1-y0)),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE);m=np.zeros(o.shape[:2],np.uint8);cv2.fillConvexPoly(m,np.int32((P-[x0,y0])*16),255,cv2.LINE_AA,4);m=m[...,None]/255.*al;q=fr[y0:y1,x0:x1];q[:]=(q*(1-m)+np.clip(o*sh,0,255)*m).astype(np.uint8)
def boxf(fr,c,x0,x1,y0,y1,z0,z1,top,side,sh=(1.12,.92,.55)):
    e=c[0];quad(fr,side,pr(c,[(x0,y0,z1),(x1,y0,z1),(x1,y0,z0),(x0,y0,z0)]),sh[1]) if e[1]<y0 else None
    if e[0]<x0: quad(fr,side,pr(c,[(x0,y1,z1),(x0,y0,z1),(x0,y0,z0),(x0,y1,z0)]),sh[2])
    if e[0]>x1: quad(fr,side,pr(c,[(x1,y0,z1),(x1,y1,z1),(x1,y1,z0),(x1,y0,z0)]),sh[2])
    if e[2]>z1: quad(fr,top,pr(c,[(x0,y1,z1),(x1,y1,z1),(x1,y0,z1),(x0,y0,z1)]),sh[0])
def stn(w,h,seed):
    r=np.random.default_rng(seed);g=np.zeros((int(h*64),int(w*64),3),np.float32);tw,th=77,38
    for j in range(g.shape[0]//th+1):
        for i in range(-1,g.shape[1]//tw+1): x=i*tw+(j%2)*tw//2;v_=r.uniform(.93,1.05);cv2.rectangle(g,(x,j*th),(x+tw,j*th+th),(142*v_,172*v_,192*v_),-1);cv2.rectangle(g,(x,j*th),(x+tw,j*th+th),(104,128,146),1)
    n=cv2.GaussianBlur(r.normal(0,1,g.shape[:2]),(0,0),sigmaX=9,sigmaY=.8)*34+r.normal(0,1,g.shape[:2])*3;g=np.clip(g+n[...,None],0,255);hh_=g.shape[0]
    for z in(3.0,6.0): y=hh_-int(z*64);g[max(0,y-9):y+9]=(66,78,88)
    return g.astype(np.uint8)

def cc(h,w,b,a=16): n=cv2.GaussianBlur(r.normal(0,1,(h,w)).astype(np.float32),(0,0),1.)*a+cv2.resize(r.normal(0,1,(h//40+2,w//40+2)).astype(np.float32),(w,h),interpolation=2)*6;return np.clip(np.float32(b)+n[...,None],0,255).astype(np.uint8)
CN=cc(400,400,(150,158,164));CE=cc(60,400,(140,148,154));RF=cc(400,400,(128,138,146));SAND=cc(1000,1000,(104,142,172),13);GRS=cc(300,300,(66,112,86),20)
S=64
def bl(w,h,off=0):                                                              # block wall, half a block moved every second row
    g=np.zeros((int(h*S),int(w*S),3),np.float32);g[:]=(120,128,133)
    for j in range(int(h/.5)):
        for i in range(-1,int(w)+1): x=i*S+(j%2)*S//2;y=g.shape[0]-(j+1)*S//2;v=r.uniform(.86,1.1);cv2.rectangle(g,(x+2,y+2),(x+S-3,y+S//2-3),(136*v,146*v,153*v),-1)
    return np.clip(g+(cv2.GaussianBlur(r.normal(0,1,g.shape[:2]).astype(np.float32),(0,0),1)*18)[...,None],0,255).astype(np.uint8)
BF,BL_=bl(10,6),bl(8,6);SF=cv2.resize(stn(10,6.2,1),(640,384));SL=cv2.resize(stn(8,6.2,2),(512,384));BK_=cc(60,60,(136,146,153))
GX,GY=(.35,5.,9.65),(.35,4.,7.65);Z1,Z2=3.,6.
WN=[('y',1.2,3.,1.0,2.3),('y',7.,8.8,1.0,2.3),('y',1.2,3.,4.0,5.3),('y',4.1,5.9,3.7,5.4),('y',7.,8.8,4.0,5.3),('x',1.4,3.2,1.0,2.3),('x',4.8,6.6,1.0,2.3),('x',1.4,3.2,4.0,5.3),('x',4.8,6.6,4.0,5.3),('y',4.2,5.8,.05,2.6)]
def cam(t):
    k=float(ease(np.clip(t/10,0,1)));az=math.radians(-150+34*k+3*math.sin(t*.6));el=math.radians(30-6*k);d=float(np.interp(t,[0,1.2,4.7,10,11],[19.,22.,27.5,27.,26.]));tg=np.array([4.8,3.6,float(np.interp(t,[0,2,5,10],[.2,1.2,2.6,2.7]))]);return mk(tg+d*np.array([math.cos(el)*math.cos(az),math.cos(el)*math.sin(az),math.sin(el)]),tg,1900)
def back(c,nt):
    y=np.arange(H)[:,None].astype(np.float32)/H;d=np.float32([232,206,176])*(1-y[...,None])+np.float32([206,220,230])*y[...,None];n=np.float32([52,26,14])*(1-y[...,None])+np.float32([60,44,38])*y[...,None];b=np.repeat(d*(1-nt)+n*nt,W,1).clip(0,255).astype(np.uint8)
    quad(b,SAND,pr(c,[(-12.5,24,0),(26,24,0),(26,-13.5,0),(-12.5,-13.5,0)]),(1.02-.66*nt));return b
E3=lambda x:float(eo(np.clip(x,0,1),3))
def bounce(x): x=float(np.clip(x,0,1.6));return max(0,1-x)**2*5 if x<1 else .10*math.sin((x-1)*11)*math.exp(-(x-1)*7)
def house(t):
    c=cam(t);nt=float(ease(np.clip((t-8.5)/1.2,0,1)));fr=back(c,nt);L=1-.50*nt
    if t<2.3:                                                                   # the hole, open in front of us
        g=E3(t/.5);q=[(-.3,8.3,0),(10.3,8.3,0),(10.3,-.3,0),(-.3,-.3,0)];z=-1.3*g;quad(fr,SAND,pr(c,[(x,y,z) for x,y,_ in q]),.62);quad(fr,SAND,pr(c,[(-.3,8.3,0),(10.3,8.3,0),(10.3,8.3,z),(-.3,8.3,z)]),.78);quad(fr,SAND,pr(c,[(10.3,8.3,0),(10.3,-.3,0),(10.3,-.3,z),(10.3,8.3,z)]),.56)
        for i,x in sorted(enumerate(GX),reverse=True):
            for j,y in sorted(enumerate(GY),reverse=True):
                h=bounce((t-.35-(i*3+j)*.055)/.28)
                if t>.35+(i*3+j)*.055: boxf(fr,c,x-.7,x+.7,y-.7,y+.7,-1.25+h,-.75+h,CN,CE);boxf(fr,c,x-.22,x+.22,y-.22,y+.22,-.75+h,.0+h,CN,CE)
    if t>1.25:                                                                  # ground slab slides over it
        u=E3((t-1.25)/.6);boxf(fr,c,-.25,-.25+10.5*u,-.25,8.25,-.02,.22,CN,CE,(1.1*L,.92*L,.6*L))
    def cols(z0,z1,t0):
        for i,x in sorted(enumerate(GX),reverse=True):
            for j,y in sorted(enumerate(GY),reverse=True):
                u=E3((t-t0-(i+j)*.075)/.4)
                if u>0: boxf(fr,c,x-.22,x+.22,y-.22,y+.22,z0,z0+(z1-z0)*u,CN,CE,(1.05*L,.9*L,.6*L))
    def slab(z,t0):
        h=bounce((t-t0)/.42)
        if t>t0: boxf(fr,c,-.12,10.12,-.12,8.12,z-.22+h,z+h,RF,CE,(1.12*L,.95*L,.62*L))
    f1,f2=(4.9,6.2),(5.7,7.0)
    def walls(fl):
        z0=.22 if fl==0 else Z1;ta,tb=(4.75,5.95) if fl==0 else (5.75,6.95);u=(t-ta)/(tb-ta)*6
        if u<=0: return
        z1=z0+min(1,max(0,math.floor(u)-0)/6.)*(2.56 if fl==0 else 2.78);full=u>=6
        if full: z1=z0+(2.56 if fl==0 else 2.78)
        cl=float(ease(np.clip((t-7.05)/1.0,0,1)))*6.1                           # stone climbs up the walls
        for ax,wd,T,ST_,sh in(('x',8,BL_,SL,.66),('y',10,BF,SF,1.02)):
            P=(lambda a,z:(a,0,z)) if ax=='y' else (lambda a,z:(0,a,z));cut=lambda A,za,zb:A[max(0,384-int(zb*64)):max(1,384-int(za*64))]
            def face(A,za,zb,s):
                if zb-za<.03: return
                B=cut(A,za,zb);B=B if ax=='y' else B[:,::-1];quad(fr,B,pr(c,[P(0,zb),P(wd,zb),P(wd,za),P(0,za)] if ax=='y' else [P(wd,zb),P(0,zb),P(0,za),P(wd,za)]),s*L)
            face(T,z0,z1,sh);face(ST_,z0,min(z1,max(z0,cl)),sh*1.22)
            if not full:                                                        # the next row is still in the air
                j=int(u);w=u-j;h=(z1-z0)/max(1,j) if j else .45
                for i in range(int(wd)): 
                    q=E3((w*1.5-((i*7)%int(wd))/wd*.5));a=i+.04;zz=z1+(1-q)*3.2
                    if q>0: (boxf(fr,c,a,a+.92,-.02,.3,zz,zz+.42,BK_,BK_,(1.1*L,.95*L,.6*L)) if ax=='y' else boxf(fr,c,-.02,.3,a,a+.92,zz,zz+.42,BK_,BK_,(1.1*L,.95*L,.6*L)))
        for i,(ax,a,b,za,zb) in enumerate(WN):
            if (za<Z1)!=(fl==0) or z1<=za: continue
            P=(lambda a,z:(a,-.01,z)) if ax=='y' else (lambda a,z:(-.01,a,z));zb2=min(zb,z1);Q=pr(c,[P(a,za),P(b,za),P(b,zb2),P(a,zb2)]);k=float(np.clip((t-8.0-i*.07)/.18,0,1));on=float(np.clip((t-9.05-i*.075)/.12,0,1));bc=np.float32([26,22,20])*(1-k)+np.float32([120,86,58])*k*(1-on*1.);bc=bc*(1-on)+np.float32([110,196,255])*on
            if i==9: bc=np.float32([26,22,20])*(1-k)+np.float32([34,66,104])*k*(1+.6*on)
            cv2.fillConvexPoly(fr,np.int32(Q*16),tuple(float(v) for v in bc),cv2.LINE_AA,4)
            if k>0: 
                cv2.polylines(fr,[np.int32(Q*16)],True,tuple(int(v*L+20) for v in(200,206,210)),4,cv2.LINE_AA,4)
                if i!=9: m1,m2=(Q[0]+Q[1])/2,(Q[2]+Q[3])/2;cv2.line(fr,tuple(np.int32(m1*16)),tuple(np.int32(m2*16)),tuple(int(v*L+20) for v in(200,206,210)),3,cv2.LINE_AA,4)
    if t>1.95: cols(.22,Z1-.22,1.95)
    walls(0)
    slab(Z1,2.85) if t>2.85 else None
    if t>3.35: cols(Z1,Z2-.22,3.35)
    walls(1)
    if t>4.2: slab(Z2,4.2)
    if t>7.75:                                                                  # low wall on the roof
        u=E3((t-7.75)/.35);z=Z2+.7*u
        for P_,s in(([(10,8,z),(0,8,z),(0,8,Z2),(10,8,Z2)],.5),([(10,0,z),(10,8,z),(10,8,Z2),(10,0,Z2)],.5)): quad(fr,SL[:44],pr(c,P_),s*L)
        quad(fr,SL[:44],pr(c,[(0,8,z),(0,0,z),(0,0,Z2),(0,8,Z2)]),.8*L);quad(fr,SF[:44],pr(c,[(0,0,z),(10,0,z),(10,0,Z2),(0,0,Z2)]),1.24*L)
    if t>8.35:                                                                  # path, plants and garden lamps
        u=E3((t-8.35)/.4);quad(fr,CN,pr(c,[(4.1,-.2,.02),(5.9,-.2,.02),(5.9,-.2-6*u,.02),(4.1,-.2-6*u,.02)]),1.1*L)
        for s in(-1,1): x0=5+s*1.2;x1=5+s*(1.2+3.6*u);quad(fr,GRS,pr(c,[(min(x0,x1),-.7,.02),(max(x0,x1),-.7,.02),(max(x0,x1),-4.6,.02),(min(x0,x1),-4.6,.02)]),1.1*L)
        for i in range(6):
            q=float(np.clip((t-9.2-i*.07)/.15,0,1));x=3.9 if i%2 else 6.1;y=-1.6-1.9*(i//2);p0,p1=pr(c,[(x,y,0),(x,y,.9)]);cv2.line(fr,tuple(np.int32(p0)),tuple(np.int32(p1)),(50,52,54),6,cv2.LINE_AA)
            if q>0: cv2.circle(fr,tuple(np.int32(p1)),int(10*q),(170,225,255),-1,cv2.LINE_AA)
    if nt>0:                                                                    # light spills out
        l=np.zeros((H//4,W//4,3),np.uint8)
        for i,(ax,a,b,za,zb) in enumerate(WN):
            on=float(np.clip((t-9.05-i*.075)/.12,0,1))
            if on>0 and i!=9: P=(lambda a,z:(a,-.01,z)) if ax=='y' else (lambda a,z:(-.01,a,z));cv2.fillConvexPoly(l,np.int32(pr(c,[P(a,za),P(b,za),P(b,zb),P(a,zb)])/4),tuple(int(v*on) for v in(40,120,205)))
        for i in range(6):
            q=float(np.clip((t-9.2-i*.07)/.15,0,1));p=pr(c,[(3.9 if i%2 else 6.1,-1.6-1.9*(i//2),.9)])[0]/4;cv2.circle(l,(int(p[0]),int(p[1])),7,tuple(int(v*q) for v in(50,130,215)),-1)
        g=cv2.resize(cv2.add(cv2.convertScaleAbs(cv2.GaussianBlur(l,(0,0),5),alpha=.7),cv2.convertScaleAbs(cv2.GaussianBlur(l,(0,0),22),alpha=1.1)),(W,H));fr=cv2.add(fr,g)
    return fr
def watch(fr,t):
    c=(W//2,1625);k=min(1,t/10);o=fr.copy();cv2.circle(o,c,128,(16,13,12),-1,cv2.LINE_AA);fr=cv2.addWeighted(o,.72,fr,.28,0);cv2.circle(fr,c,128,(84,82,80),10,cv2.LINE_AA);cv2.ellipse(fr,c,(128,128),-90,0,360*k,GOLD,14,cv2.LINE_AA);put(fr,_en(f'{min(10,t):.1f}' if t<10 else '10',92,700,0.,WHITE,.6),c[0],c[1]+32,1.);return fr
T1,T2_=11.0,12.9;TE=14.8;TT=TE+2.2
HT=[.35+i*.055+.28 for i in range(9)]+[1.75,2.85+.42,4.2+.42]
def frame(n):
    t=n/FPS;fl=0
    if t<T1: fr=house(t) if t<10.05 else house(10.05+(t-10.05)*.6);fr=watch(fr,t);fl=.35*math.exp(-(t-10)*8) if t>=10 else 0
    else:
        v=t-T1;j=0 if v<.65 else 1 if v<1.3 else 2;a=(0,.65,1.3)[j];fr=RL[j].at((v-a)/(.65 if j<2 else TT-T1-1.3),v-a);fr=blurmove(fr,max(0,.09-(v-a))*900,j%2);fl=.25*math.exp(-(v-a)*12)
    fr=glow(fr,214,.24);fr=jolt(fr,shake(t,HT+[7.0,10,T1,T1+.65,T1+1.3],6,13));fr=flash(fr,fl)
    fr=tt(fr,t,C['hook'][0],250,-.45,10.95,en=C['hook'][1],size=150,esz=42,maxw=985,shade=1.6,fout=.06)
    fr=tt(fr,t,C['real'][0],310,T1+.05,T2_-.03,en=C['real'][1],size=160,esz=42,maxw=985,shade=1.9,fout=.06)
    fr=tt(fr,t,C['last'][0],310,T2_+.02,TE+.02,en=C['last'][1],size=160,esz=42,maxw=985,shade=1.9)
    if .3<t<TE: fr=tag(fr,'رسم توضيحي' if t<T1 else 'مراحل حقيقية من مشاريعنا',1822,28,.7)
    fr=end(fr,t,TE);return finish(fr,n,.2)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,ost
    m=A.Mix(TT);Z=A.hz;SR=A.SR
    def thud(t,d,f=1.): k=A.T(.5);m.add(A.norm(A.bp(A.nz(k),260*f,2600*f)*np.exp(-k*40)+.9*np.sin(2*np.pi*74*f*k)*np.exp(-k*14)),t,d,0,'hall',-7)
    for i in range(20): m.add(A.click(1900 if i%2==0 else 1500,140),i*.5,-13,(-1)**i*.2,'hall',-9)
    ost(m,0,9.98,.125*2,['D3','D4','A3','D4','F3','D4','A3','E4'],-14,4);k=A.T(.6);m.add(A.norm(A.bp(A.nz(k),120,900)*np.exp(-k*5)),0,-5,0,'hall',-7)
    for i in range(9): thud(.35+i*.055+.28,-7,1+.04*i)
    m.add(A.whoosh(.6,700,.6),1.25,-9);thud(1.8,-4,.7)
    for t0 in(1.95,3.35):
        for i in range(5): m.add(A.zap(.25),t0+i*.075,-17,(-1)**i*.4,'hall',-8);m.add(strings(Z(('D3','F3','A3','D4','F4')[i]),.4,.02,.2,3600),t0+i*.075,-14,0,'hall',-7)
    thud(3.27,-2,.6);thud(4.62,-2,.6);m.add(taiko(44,2.),3.27,-3,0,'hall',-6);m.add(taiko(44,2.),4.62,-3,0,'hall',-6)
    for i in range(44): thud(4.85+i*.05,-13-(i%3)*2,1.2+.02*(i%9))
    m.add(A.whoosh(1.,1400,.5),7.05,-10);k=A.T(1.);m.add(A.norm(A.bp(A.nz(k),900,5200)*np.sin(np.pi*k)**.7),7.05,-15)
    for i in range(10): m.add(A.click(2400+90*i,160),8.0+i*.07,-11,(-1)**i*.4,'hall',-7);m.add(A.piano(Z(('D5','F5','A5','C6','D6','F6','A5','D6','F6','A6')[i]),1.6,1,i),9.05+i*.075,-11,(-1)**i*.35,'hall',-4)
    for a,b,ch in((0,2.8,('D2','D3','A3')),(2.8,4.7,('Bb1','Bb2','F3','D4')),(4.7,7.05,('C2','G3','E4')),(7.05,10,('A2','E3','Cs4','A4')),(10,T1+.1,('D2','D3','A3','Fs4','D5')),(T1,TE+.1,('G2','D3','B3','G4')),(TE,TT,('D2','D3','A3','Fs4','D5'))):
        for q in ch: m.add(strings(Z(q),b-a+.03,.06,.3,3000),a,-12.5,0,'hall',-6)
    m.add(revcym(.9),9.1,-10);m.add(taiko(38,2.6),10,1,0,'hall',-4);m.add(crash(),10,-15);m.add(subdrop(1.3),10,-10);m.add(choir([Z('D4'),Z('Fs4'),Z('A4')],1.1,.05,.4),10,-12,0,'hall',-4)
    for a in(T1,T1+.65,T1+1.3): m.add(taiko(48,1.6),a,-3,0,'hall',-6)
    for i,q in enumerate(('B4','D5','G5','B5','A5','Fs5','D5','A5','D6')): m.add(A.piano(Z(q),2.4,1,i),T1+.2+i*.42,-10,(-1)**i*.25,'hall',-4)
    m.add(taiko(44,2.),TE,-5,0,'hall',-5);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.1,.6,1.1,1.6,2.3,3.0,3.8,4.5,5.2,6.0,6.6,7.4,8.0,8.8,9.6,10.4,11.3,13.5])
