"""COUNTER reel: a question about money, a counter that rolls and lands on question marks, three real reasons, then "send your plan".
Use:  REEL_DIR=/work python3 counter.py plan.json sheet   then   ... all
Never put a price in it unless the user gives one."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
C=json.load(open(sys.argv.pop(1)));name=C["name"]
UP=1.6
ph=lambda p,**k: look(photo(p,up=UP),1.12,1.06,.03,0,k.get('exp',1.),.03)
V19=ph(C['home']);RP=[ph(r['photo']) for r in C['reasons']]
TL=3.0;F0=3.95;FA=[5.0,6.75,8.5];F4=10.35;TE=12.35;TT=TE+2.3
CW,CH=132,190;AMB=(24,142,250)
fd=font(150,800);_cell={}
def cell(c):
    if c not in _cell:
        im=Image.new('RGB',(CW,CH),(236,238,240) if c not in('?','v') else ((250,190,60) if c=='?' else (250,190,60)));d=ImageDraw.Draw(im)
        if c=='v': d.line([(34,98),(58,126),(102,66)],fill=(24,22,20),width=17,joint='curve')
        else: d.text((CW/2,CH/2),c,font=fd,fill=(26,28,34),anchor='mm')
        _cell[c]=np.asarray(im)[...,::-1].copy()
    return _cell[c]
LAND=[TL-.55+.10*i for i in range(7)];TURN=[FA[0]+.95]*2+[FA[1]+.95]*2+[FA[2]+.95]*3;IDX=[46+3*i for i in range(7)]
def pos(i,t):
    l=LAND[i];L=IDX[i]
    if t<l: u=t/l;p=L*(1-(1-u)**1.7) if u<1 else L
    else: p=L+(.10*math.sin((t-l)*32)*math.exp(-(t-l)*11))
    k=np.clip((t-TURN[i]-.05*(i%3))/.32,0,1);return p+float(ease(k))+(0 if k<1 else .06*math.sin((t-TURN[i]-.37)*34)*math.exp(-(t-TURN[i]-.37)*12) if t>TURN[i]+.37 else 0)
RS=np.random.default_rng(8).integers(0,10,(7,200))
def content(i,j): L=IDX[i];return '?' if j==L else ('v' if j>L else str(RS[i,j%200]))
VH=232;y_=np.arange(VH);an=np.arcsin(np.clip((y_-VH/2+.5)/(VH/2)*.94,-1,1));SHD=(np.cos(an)**.9)[:,None,None]
OW=7*CW+6*12+60;OH=VH+64
def odo(t):
    im=np.zeros((OH,OW,3),np.uint8);cv2.rectangle(im,(0,0),(OW-1,OH-1),(40,34,31),-1);cv2.rectangle(im,(5,5),(OW-6,OH-6),(88,78,72),2,cv2.LINE_AA)
    for i in range(7):
        x=30+i*(CW+12);p=pos(i,t);v=abs(pos(i,t)-pos(i,t-1/60.))*2;rows=(p+an/ (2*math.asin(.94))*1.22)       # which part of the strip each row of the drum shows
        q=np.zeros((VH,CW,3),np.float32);S=9 if v>.12 else 1
        for s in range(S):
            r=rows+(s/S-.5)*v*(S>1)+.5;j=np.floor(r).astype(int);f=((r-j)*CH).astype(int).clip(0,CH-1)
            for J in np.unique(j): m=j==J;q[m]+=cell(content(i,J))[f[m]]
        q=q/S*SHD;im[32:32+VH,x:x+CW]=np.clip(q,0,255).astype(np.uint8)
        cv2.line(im,(x,32+VH//2),(x+CW,32+VH//2),(20,18,16),1)
    return im
def place(fr,im,cx,cy,s,al=1.):
    h,w=int(im.shape[0]*s),int(im.shape[1]*s);o=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA);m=np.zeros((h,w),np.uint8);r=int(26*s);cv2.rectangle(m,(r,0),(w-r-1,h),255,-1);cv2.rectangle(m,(0,r),(w,h-r-1),255,-1);[cv2.circle(m,c,r,255,-1,cv2.LINE_AA) for c in((r,r),(w-r-1,r),(r,h-r-1),(w-r-1,h-r-1))]
    x,y=int(cx-w/2),int(cy-h/2);sh=np.zeros((H//4,W//4),np.uint8);cv2.rectangle(sh,(x//4,y//4+4),((x+w)//4,(y+h)//4+6),255,-1);sh=cv2.resize(cv2.GaussianBlur(sh,(0,0),9),(W,H));fr=(fr*(1-sh[...,None]/255.*.55*al)).astype(np.uint8)
    a=m[...,None]/255.*al;r_=fr[y:y+h,x:x+w];fr[y:y+h,x:x+w]=np.clip(r_*(1-a)+o*a,0,255).astype(np.uint8);return fr
def bl(im,l,k=1.5): g=cv2.GaussianBlur(cv2.resize(l,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),(0,0),6);return cv2.add(cv2.add(im,cv2.convertScaleAbs(cv2.resize(g,(im.shape[1],im.shape[0])),alpha=k)),l)
hx=C.get('home_x',.5)
def frame(n):
    t=n/FPS
    if t<FA[0]: fr=cv2.convertScaleAbs(cover(V19,cx=hx,z=1.02+.10*float(ease(t/5.))),alpha=.62)
    elif t<F4: i=max(j for j in range(3) if t>=FA[j]);fr=cover(RP[i],cx=C['reasons'][i].get('x',.5),z=1.04+.07*(t-FA[i]));fr=blurmove(fr,max(0,.1-(t-FA[i]))*800,1)
    else: u=(t-F4)/(TT-F4);fr=glow(cover(V19,cx=hx,z=1.13-.10*float(ease(min(1,u*1.3)))),215,.25)
    s=float(ease(np.clip((t-F0+.1)/.5,0,1)));al=1-float(ease(np.clip((t-F4-.55)/.3,0,1)))
    if t<F4+.9: fr=place(fr,odo(t),W/2,900-590*s,(.985-.30*s)*(1+.03*math.exp(-abs(t-max(LAND))*9)),al)
    fr=jolt(fr,shake(t,[max(LAND)]+FA,16,8));fr=flash(fr,.35*math.exp(-(t-F4)*8) if t>=F4 else 0);h,q,a=C['hook'],C['depends'],C['answer']
    fr=tt(fr,t,h[0],440,-.4,F0-.1,en=h[1],size=134,esz=40,maxw=985,fout=.2);fr=en(fr,C.get('unit','QAR'),W/2,1150,52,700,10.,GOLD,float(np.clip((F0-.1-t)*5,0,1)))
    fr=tt(fr,t,q[0],1000,F0+.12,FA[0],en=q[1],size=134,esz=42,maxw=985,fout=.1)
    for r,x,y in zip(C['reasons'],FA,FA[1:]+[F4]): fr=tt(fr,t,r['ar'],1490,x+.1,y,en=r['en'],size=230,esz=50,style='slam',fout=.08,shade=1.5)
    fr=tt(fr,t,a[0],360,F4+.85,TE+.02,en=a[1],size=124,esz=37,maxw=985);fr=end(fr,t,TE);return finish(fr,n,.24)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz;m.add(drone(Z('D1'),TT),0,-18)
    # every digit that passes makes a tick
    for i in range(7):
        T_=np.arange(0,LAND[i],1/240.);P_=np.array([pos(i,x) for x in T_]);last=-9
        for c in range(1,IDX[i]+1):
            x=T_[min(len(T_)-1,np.searchsorted(P_,c-.5))]
            if x-last>.03: m.add(A.click(1500+90*i,320),x,-27 if x<1.6 else -20,(i-3)*.12);last=x
        m.add(A.switch(),LAND[i],-9,(i-3)*.12);m.add(A.tapsolid(),LAND[i],-9,(i-3)*.12);m.add(A.click(1900,200),TURN[i]+.05*(i%3)+.25,-10,(i-3)*.12);m.add(A.piano(Z(['D5','F5','A5'][i%3]),1.8,1,i),TURN[i]+.3+.05*(i%3),-13,0,'hall',-5)
    ost(m,0,2.8,.2,['D3','D3','A3','D3','F3','D3','A3','E3'],-15,4,False,0.);m.add(A.riser(2.4),.3,-17);h=max(LAND);m.add(taiko(46,2.2),h,-3,0,'hall',-5);m.add(A.boom(40,2.4),h,-5);m.add(crash(1.8),h,-23)
    m.add(strings(Z('A3'),FA[0]-h,.4,.3),h,-17,0,'hall',-6);m.add(strings(Z('D3'),FA[0]-h,.4,.3),h,-17,0,'hall',-6);m.add(A.whoosh(.6,900),F0-.15,-15)
    ost(m,FA[0],F4,.21875,['D3','D3','F3','D3','A3','D3','Bb3','A3'],-16,4,False,0.)
    for x,ch in zip(FA,(('D2','A3','D4','F4'),('Bb2','F3','D4','F4'),('G2','D4','G4','Bb4'))):
        m.add(taiko(50,1.8),x,-4,0,'hall',-5);m.add(A.boom(42,1.6),x,-8);m.add(A.whoosh(.6,800,.7),x-.32,-12)
        for q in ch: m.add(strings(Z(q),1.85,.2,.3),x,-15,0,'hall',-7)
    for i in range(3): m.add(taiko(60,1.),FA[2]+.10*i+.25,-9,(i-1)*.4)
    m.add(revcym(1.4),F4-1.4,-13);m.add(taiko(46,2.2),F4,-4,0,'hall',-5);m.add(crash(),F4,-21);m.add(A.boom(40,2.),F4,-7)
    for a,b,ch in((F4,TE+.1,('F2','C4','F4','A4','C5')),(TE-.05,TT,('Bb2','F3','D4','F4','Bb4'))):
        for q in ch: m.add(strings(Z(q),b-a,.25,.8),a,-14,0,'hall',-6)
    m.add(choir([Z('F4'),Z('A4'),Z('C5')],TT-F4,.6,1.),F4,-17,0,'hall',-5);m.add(taiko(48,2.),TE,-8,0,'hall',-5)
    for i,q in enumerate(('F5','A5','C6','A5','D5','F5','Bb5')): m.add(A.piano(Z(q),2.2,1,i),F4+.2+i*.42,-13,(-1)**i*.3,'hall',-4)
    A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.2,1.5,2.7,3.4,4.6]+[x+d for x in FA for d in(.4,1.3)]+[F4+.4,F4+1.4,TE+1.8])
