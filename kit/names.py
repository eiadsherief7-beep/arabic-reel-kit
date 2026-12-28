"""NAMES reel: "what is this called?" A circle of light finds one real thing, a ring counts down, the name lands. Three times.
Use:  REEL_DIR=/work python3 names.py plan.json sheet   then   ... all
"things": 3 real photos, each with "name": [Arabic, ENGLISH], x and y (0 to 1, where to look) and "spot": [x, y, radius] of the circle on the finished 1080 x 1920 picture. Easy one first, hard one last. Check every name with the engineer."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
assert len(C['things'])==3
Q=[(Shot(d,4.),'',d['name'][0],d['name'][1],d['spot'][:2],d['spot'][2]) for d in C['things']]
ST=[0,4.4,8.0];QN=[2.75,2.0,2.0];TQ=11.5;TE=13.7;TT=TE+2.3
yy,xx=np.mgrid[0:H//4,0:W//4].astype(np.float32)
def lens(fr,cx,cy,r,k):                                                       # outside the circle: dark and cold. inside: true colour
    if k<=.01: return fr
    d=np.sqrt((xx-cx/4)**2+(yy-cy/4)**2);m=cv2.resize(np.clip((r/4+3-d)/6,0,1),(W,H));g=cv2.cvtColor(cv2.cvtColor(fr,6),8);b=cv2.LUT(g,np.uint8(np.clip(np.arange(256)*.30,0,255)));b=cv2.add(b,(10,4,0,0));k_=k*(1-m);return cv2.blendLinear(fr,b,1-k_,k_)
def frame(n):
    t=n/FPS;fl=0
    if t<TQ:
        i=2 if t>=ST[2] else 1 if t>=ST[1] else 0;v=t-ST[i];dp,_,ak,en,(ox,oy),R=Q[i];q=QN[i];nx=(ST+[TQ])[i+1]-ST[i]
        fr=dp.at(v/nx*1.05,v)
        s=float(ease(np.clip(v/(1.05 if i==0 else .7),0,1)));a=(1-s)*(1.5 if i%2==0 else -1.5);sd=-1 if i%2 else 1;cx=ox+sd*(1-s)*560*math.cos(a*2.)*1.;cy=oy+(1-s)*620*math.sin(a*2.);op=float(eo(np.clip((v-q)/.4,0,1)));r=R*(.72+.28*s)+op*2000
        kd=float(np.clip((t-.22)/.10,0,1));fr=lens(fr,cx,cy,r,kd);cc=(int(cx),int(cy));p=float(np.clip((v-.75)/(q-.8),0,1))
        if op<.6 and kd>.5:
            cv2.circle(fr,cc,int(r),(255,255,255),5,cv2.LINE_AA)
            if v>.75: cv2.ellipse(fr,cc,(int(r)+16,int(r)+16),-90,0,360*(1-p),GOLD,16,cv2.LINE_AA)
        fl=.4*math.exp(-(v-q)*10) if v>=q else .2*math.exp(-v*12) if i else 0
        if i and v<.09: fr=blurmove(fr,(.09-v)*900,0)
        for j in range(3):                                                     # three dots: which question we are on
            c=(W//2+(1-j)*70,1700);cv2.circle(fr,c,20,(20,18,16),-1,cv2.LINE_AA);cv2.circle(fr,c,20 if j==i else 12,GOLD if j<=i else (150,150,150),-1 if j<=i else 3,cv2.LINE_AA)
    else:
        v=t-TQ;fr=np.zeros((H,W,3),np.uint8)
        for j in range(3):
            k=float(eo(np.clip((v-.1*j)/.4,0,1)));im=Q[j][0].at(1.05,3.4);yc=int(np.clip(Q[j][4][1],330,H-330));im=im[yc-320:yc+320]
            im=cv2.convertScaleAbs(im,alpha=.62);fr[j*640:(j+1)*640]=np.roll(im,int((1-k)*W)*(1 if j%2 else -1),1);cv2.line(fr,(0,j*640),(W,j*640),GOLD,6 if j else 1)
        fl=.25*math.exp(-v*12)
    fr=glow(fr,222,.18);fr=dust(fr,t,.25);fr=jolt(fr,shake(t,[a+b for a,b in zip(ST,QN)]+[TQ,.25],9,10));fr=flash(fr,fl)
    fr=tt(fr,t,C['hook'][0],260,-.45,1.55,en=C['hook'][1],size=150,esz=42,maxw=985,shade=1.6,fout=.08)
    for i in range(3):
        a=ST[i]+(1.62 if i==0 else .05);b=ST[i]+QN[i];c=(ST+[TQ])[i+1]
        fr=tt(fr,t,C['ask'][0],250,a,b-.02,en=C['ask'][1],size=165,esz=44,maxw=940,shade=1.6,fout=.05)
        fr=tt(fr,t,Q[i][2],1330,b+.02,c-.02,en=Q[i][3],size=235,esz=58,maxw=940,shade=2.6,fout=.05)
    fr=tt(fr,t,C['last'][0],985,TQ+.35,TE+.02,en=C['last'][1],size=170,esz=44,maxw=985,shade=3.)
    if .3<t<TE: fr=tag(fr,'مراحل حقيقية من مشاريعنا',1840,30,.8)
    fr=end(fr,t,TE);return finish(fr,n,.22)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz;m.add(taiko(46,2.),0,-2,0,'hall',-5);m.add(A.whoosh(1.,1200,.6),.25,-9,.3);m.add(taiko(38,1.6),.25,-3,0,'hall',-6);ost(m,0,TQ,.25,['A3','E4','A4','E4','C4','E4','B4','E4'],-17,4)
    for i in range(3):
        a,q=ST[i],QN[i];b=a+q
        if i: m.add(A.whoosh(.6,1300,.5),a-.1,-9,-.3);m.add(taiko(56,1.4),a,-6,0,'hall',-7)
        k=0;x=a+.75
        while x<b-.12: m.add(A.click(1500 if k%2 else 2100,160),x,-10,.15*(-1)**k,'room',-10);m.add(taiko(70,.5),x,-13,0,'room',-10);x+=.36 if x<b-.75 else .18;k+=1
        m.add(revcym(.6),b-.6,-13);m.add(taiko(40,2.4),b,0,0,'hall',-4);m.add(crash(),b,-19);m.add(subdrop(1.1),b,-11);[m.add(brass(Z(q_),1.1),b,-13,0,'hall',-5) for q_ in(('A2','E3','A3'),('F2','C3','A3'),('C3','G3','C4'))[i]];[m.add(A.piano(Z(q_),1.8,1,j),b+.04+j*.08,-9,(-1)**j*.3,'hall',-4) for j,q_ in enumerate((('A4','C5','E5','A5'),('A4','C5','F5','A5'),('G4','C5','E5','C6'))[i])]
    m.add(taiko(48,2.),TQ,-2,0,'hall',-5)
    for a,b,ch in((0,ST[1],('A2','E3','C4')),(ST[1],ST[2],('F2','C3','A3','C4')),(ST[2],TQ+.1,('C3','G3','E4')),(TQ,TE+.1,('E2','B3','Gs3','E4')),(TE,TT,('A2','E3','A3','Cs4','E4'))):
        for q in ch: m.add(strings(Z(q),b-a,.12,.4),a,-13,0,'hall',-5)
    m.add(taiko(44,2.),TE,-5,0,'hall',-5);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.05,.5,1.3,2.3,3.2,4.9,6.0,7.2,8.9,10.8,12.6])
