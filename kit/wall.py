"""WALL reel: one hard question, silence, then your real work answers in fast cuts and the camera pulls back to a wall of photos.
Use:  REEL_DIR=/work python3 wall.py plan.json sheet   then   ... all
"cuts": 6 to 16 best photos, {"photo":"a.jpg","x":0.5}. "wall": 20 or more photos, 50 is better. Only real work: no computer pictures, no signs of others."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
def mk(e,tg,f):
    e,tg=np.array(e,float),np.array(tg,float);d=(tg-e)/np.linalg.norm(tg-e);x=np.cross(d,[0,0,1]);x/=np.linalg.norm(x);return e,x,np.cross(x,d),d,f
def pr(c,P): q=np.atleast_2d(np.float64(P))-c[0];z=np.maximum(q@c[3],.05);return np.stack([W/2+q@c[1]/z*c[4],H*.52-q@c[2]/z*c[4]],1).astype(np.float32)
def quad(fr,T,P,sh,al=1.):
    if (P[:,0].max()<0) or P[:,0].min()>W or P[:,1].max()<0 or P[:,1].min()>H: return
    x0,y0=np.maximum(np.floor(P.min(0)).astype(int)-2,0);x1,y1=np.minimum(np.ceil(P.max(0)).astype(int)+3,(W,H))
    if x1<=x0 or y1<=y0: return
    h,w=T.shape[:2];M=cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]),P-np.float32([x0,y0]));o=cv2.warpPerspective(T,M,(int(x1-x0),int(y1-y0)),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE);m=np.zeros(o.shape[:2],np.uint8);cv2.fillConvexPoly(m,np.int32((P-[x0,y0])*16),255,cv2.LINE_AA,4);m=m[...,None]/255.*al;q=fr[y0:y1,x0:x1];q[:]=(q*(1-m)+np.clip(o*sh,0,255)*m).astype(np.uint8)
CS=[(d['photo'],d.get('x',.5)) for d in C['cuts']];assert 6<=len(CS)<=16
def fit(i,cx,w,h,ex=1.02):
    a=photo(i,up=1);hh,ww=a.shape[:2];cw=min(ww,hh*w/h);x=int(np.clip(cx*ww-cw/2,0,ww-cw));y0=0 if cw<ww else int((hh-ww*h/w)/2);a=a[y0:y0+int(cw*h/w),x:x+int(cw)];return look(cv2.resize(a,(w,h),interpolation=2 if w>cw else 3),1.18,1.08,.02,0,ex,.09)
BIG=[fit(i,c,1188,2112) for i,c in CS]
ALL=C['wall'];assert len(ALL)>=20,'the wall needs 20 or more different photos'
NC,NR_=8,9;TWH=(300,390);C0=4*NC+4;_r=np.random.default_rng(7);_L=[]
while len(_L)<NC*NR_: q=list(ALL);_r.shuffle(q);_L+=q
POS=_L[:NC*NR_];POS[C0]=CS[-1][0]
TH_=[fit(i,dict(CS).get(i,.5),*TWH) for i in POS]
for t in TH_: cv2.rectangle(t,(0,0),(TWH[0]-1,TWH[1]-1),(18,17,16),5)
SHEET=np.vstack([np.hstack(TH_[j*NC:j*NC+NC]) for j in range(NR_)]);S2=cv2.resize(SHEET,None,fx=.5,fy=.5,interpolation=3);print(SHEET.shape) if 0 else None
BG0=[cv2.GaussianBlur(cv2.resize(b,(W//4,H//4)),(0,0),5) for b in BIG]
T1,T2_,T3,T4=1.55,3.1,4.75,5.45;CT=.31;TW=T4+len(CS)*CT;TE=TW+2.9;TT=TE+2.3
def wall(fr,v):
    u=float(ease(np.clip(v/2.1,0,1)))**.85;w,h=NC*1.,NR_*1.3;x0=(C0%NC+.5)-w/2;z0=h/2-(C0//NC+.5)*1.3;d=1.02+(9.6-1.02)*u;az=-.52*math.sin(math.pi*min(1,u*1.05))+.05*math.sin(v);e=np.array([x0*(1-u)+d*math.sin(az),-d*math.cos(az),z0*(1-u)+.10*u]);c=mk(e,(x0*(1-u)*(1-.2*u),0,z0*(1-u)),1500)
    T=SHEET if d<4.5 else S2;quad(fr,T,pr(c,[(-w/2,0,h/2),(w/2,0,h/2),(w/2,0,-h/2),(-w/2,0,-h/2)]),1.) if d>2.2 else None
    if d<=2.2:                                                                # very close: only the pieces near the middle
        for j in range(NR_):
            for i in range(NC):
                if abs(i-C0%NC)<3 and abs(j-C0//NC)<3: a,b=i-w/2,h/2-j*1.3;P=[(a,0,b),(a+1,0,b),(a+1,0,b-1.3),(a,0,b-1.3)];quad(fr,TH_[j*NC+i],pr(c,P),1.) if ((np.array(P)-c[0])@c[3]).min()>.1 else None
    return fr
def frame(n):
    t=n/FPS;fl=0
    if t<T4:
        i=int(t/.16)%len(BG0);a=cv2.resize(BG0[i],(W,H));k=.62 if t<T1 else .34 if t<T2_ else .13;fr=cv2.convertScaleAbs(a,alpha=k*(1 if t<T2_ else 1-.5*float(np.clip((t-T2_)/.5,0,1)))) if t<T2_ else (np.zeros((H,W,3),np.uint8)+np.uint8([14,11,10]))
        if t<T2_: z=1+.12*((t%.16)/.16);fr=cv2.warpAffine(fr,cv2.getRotationMatrix2D((W/2,H/2),0,z),(W,H))
        if T2_<=t<T3:                                                          # the answer that never comes
            v=t-T2_;x0,y0=W//2-230,840;o=np.zeros_like(fr);cv2.rectangle(o,(x0+90,y0),(x0+370,y0+180),(62,58,56),-1);[cv2.circle(o,(x,y0+90),90,(62,58,56),-1,cv2.LINE_AA) for x in(x0+90,x0+370)];k=float(eo(np.clip(v/.2,0,1)))*(1-float(np.clip((v-1.35)/.15,0,1)));fr=cv2.add(fr,cv2.convertScaleAbs(o,alpha=k))
            for j in range(3): q=.5+.5*math.sin(v*8-j*1.1);cv2.circle(fr,(x0+140+j*90,int(y0+90-14*q)),24,tuple(int((90+140*q)*k) for _ in range(3)),-1,cv2.LINE_AA)
    elif t<TW:
        j=min(len(CS)-1,int((t-T4)/CT));v=t-T4-j*CT;b=BIG[j];z=(.915+.05*(v/CT) if j%2==0 else .975-.05*(v/CT))+.10*math.exp(-v*16);M=cv2.getRotationMatrix2D((594,1056),(1.6 if j%3==0 else -1.2)*math.exp(-v*10),z);M[:,2]+=(W/2-594,H/2-1056);fr=cv2.warpAffine(b,M,(W,H),borderMode=cv2.BORDER_REFLECT_101);fr=blurmove(fr,max(0,.07-v)*1000,j%2);fl=.16*math.exp(-v*20)
    else: v=t-TW;fr=np.zeros((H,W,3),np.uint8)+np.uint8([12,10,9]);fr=wall(fr,v);k=.80 if v<1 else .80-.26*float(ease(np.clip((v-1.5)/.8,0,1)));fr=cv2.convertScaleAbs(fr,alpha=k+.2*math.exp(-v*3))
    fr=glow(fr,218,.2);fr=dust(fr,t,.3);fr=jolt(fr,shake(t,[T4]+[T4+j*CT for j in range(1,len(CS))]+[TW],7,13));fr=flash(fr,fl+(.45*math.exp(-(t-T4)*10) if t>=T4 else 0))
    fr=tt(fr,t,C['hook'][0],800,-.45,T1-.03,en=C['hook'][1],size=150,esz=40,maxw=1000,shade=1.2,fout=.05)
    fr=tt(fr,t,C['question'][0],800,T1+.02,T2_-.02,en=C['question'][1],size=165,esz=44,maxw=1000,shade=1.2,fout=.05,style='slam')
    fr=tt(fr,t,C['silence'][0],430,T2_+.55,T3-.02,en=C['silence'][1],size=170,esz=44,maxw=900,shade=.4,fout=.05)
    fr=tt(fr,t,C['answer'][0],880,T3+.02,T4-.02,en=C['answer'][1],size=175,esz=46,maxw=1000,shade=.4,fout=.02,style='slam')
    fr=tt(fr,t,C['answer'][0],860,TW+1.0,TE+.02,en=C['answer'][1],size=165,esz=46,maxw=985,shade=2.6)
    if T4+.1<t<TE: fr=tag(fr,'مراحل حقيقية من مشاريعنا',1790,31,.75)
    fr=end(fr,t,TE);return finish(fr,n,.24)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz;SR=A.SR;m.add(taiko(42,2.2),0,-2,0,'hall',-5);m.add(drone(Z('D1'),T2_),0,-15);m.add(brass(Z('D2'),1.4,1100),0,-11,0,'hall',-6)
    for i in range(int(T1/.16)): m.add(A.click(2400,300),i*.16,-20,(-1)**i*.4)
    m.add(taiko(38,2.4),T1,-1,0,'hall',-4);m.add(A.boom(36,1.8),T1,-4)
    for q in('D3','Eb3','A3'): m.add(strings(Z(q),T2_-T1,.03,.1,2200),T1,-13,0,'hall',-5)
    for i in range(6): m.add(A.click(1500 if i%2 else 1900,110),T2_+.05+i*.27,-8,.1,'hall',-7)                        # only a clock
    m.add(A.crickets(1.5),T2_+.1,-20,.2);m.add(taiko(48,1.2),T3,-3,0,'hall',-6);m.add(revcym(.7),T4-.7,-9)
    m.add(taiko(38,2.6),T4,1,0,'hall',-4);m.add(crash(),T4,-15);m.add(subdrop(1.4),T4,-9);ost(m,T4,TW,CT/2,['D3','D4','A3','D4','F3','D4','A3','E4'],-14,4)
    for j in range(len(CS)): a=T4+j*CT;m.add(taiko(50 if j%2==0 else 66,1.1),a,-3 if j%2==0 else -7,(-1)**j*.2,'hall',-7);m.add(A.whoosh(.14,1700,.6),max(0,a-.06),-15,(-1)**j*.4);m.add(A.norm(A.bp(A.nz(A.T(.06)),1800,7000)*np.exp(-A.T(.06)*70)),a+.0,-12,(-1)**j*.3)
    q4=len(CS)*CT/4
    for i,ch in enumerate((('D2','D3','A3','F4','D5'),('Bb1','Bb2','F3','D4','Bb4'),('F2','C3','A3','F4','C5'),('C2','C3','G3','E4','C5'))):
        for q in ch: m.add(strings(Z(q),q4+.05,.03,.12,3600),T4+i*q4,-12,0,'hall',-7)
        m.add(brass(Z(ch[1]),q4,1700),T4+i*q4,-13,0,'hall',-7)
    m.add(taiko(40,2.6),TW,0,0,'hall',-4);m.add(A.whoosh(1.4,700,.6),TW,-11);m.add(crash(),TW,-18)
    for a,b,ch in((TW,TE+.1,('Bb2','F3','D4','F4','Bb4')),(TE,TT,('D2','D3','A3','Fs4','D5'))):
        for q in ch: m.add(strings(Z(q),b-a,.05,.8),a,-11.5,0,'hall',-5)
    m.add(choir([Z('D4'),Z('F4'),Z('Bb4')],TE-TW,.3,.6),TW,-12,0,'hall',-4);m.add(taiko(44,2.2),TE,-3,0,'hall',-5)
    for i,q in enumerate(('F5','Bb5','D6','C6','Bb5','A5','D6')): m.add(A.piano(Z(q),2.4,1,i),TW+.6+i*.42,-11,(-1)**i*.25,'hall',-4)
    A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.1,1,1.9,3.5,4.4,5.0,5.6,TW-.4,TW+.1,TW+.6,TW+1.4,TW+2.4])
