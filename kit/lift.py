"""LIFT reel: ride a building-site lift from under the ground to the front door. Each floor is one real stage of the work.
Use:  REEL_DIR=/work python3 lift.py plan.json sheet   then   REEL_DIR=/work python3 lift.py plan.json all"""
import json,sys
from reelkit import *
C=json.load(open(sys.argv.pop(1)));name=C['name'];F=2070;SL=150;WH=F-SL;FS=C['floors'];NF=len(FS)
SLAB=cv2.imread(HERE+'slab.jpg')
def pic(im,cx,cy=.5,z=1.,**g):
    im=look(im,**{**dict(con=1.10,sat=1.06,warm=.03,teal=.03),**g});o=cover(im,cx,cy,z*1.13,size=(int(W*1.13),int(WH*1.13)));return cv2.addWeighted(o,1.28,cv2.GaussianBlur(o,(0,0),1.8),-.28,0)
soil=cutout(C['soil']['file'],C['soil'].get('t'));_q=C['soil'].get('crop',[0,1]);soil=soil[int(soil.shape[0]*_q[0]):int(soil.shape[0]*_q[1])]
SO=pic(cv2.bilateralFilter(cv2.resize(soil,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),7,18,5),.5,.5,1.0,exp=.95,sat=1.0);yy=np.linspace(1,0,SO.shape[0]);SO=(SO*(.12+.88*(1-yy)[::-1]**1.6)[:,None,None]).astype(np.uint8)
FL=[(SO,None,None)]+[(pic(cutout(d['file'],d.get('t')),d.get('x',.5),exp=d.get('exp',1.)),d['ar'],d['en']) for d in FS]
# lift: arrival time at each floor
AT=[0]+[1.55+1.22*i for i in range(NF)];MV=.44;TE=AT[-1]+1.95;TT=TE+2.35
def pos(t):
    p=.0
    for i in range(1,NF+1):
        a=AT[i]-MV
        if t>=a:p=i-1+float(np.clip((t-a)/MV,0,1)**2*(3-2*np.clip((t-a)/MV,0,1)))
    i=int(p);return p
def drift(t):   # small rise inside a floor so nothing ever stands still
    j=max(i for i in range(NF+1) if AT[i]<=t+1e-6);fq=pos(t)%1.0;return (90 if j==0 else 34)*min(1,(t-AT[j])/1.2)*(1-fq if (j>0 or fq>0) else 1)
def cage():
    A=np.zeros((H,W,4),np.float32);r=np.random.default_rng(2)
    def bar(x0,y0,x1,y1,col,vert=True):
        w=x1-x0 if vert else y1-y0;s=np.sin(np.linspace(.12,math.pi-.25,w))**.8;s=np.tile(s[None],(y1-y0,1)) if vert else np.tile(s[:,None],(1,x1-x0));n=cv2.resize(r.normal(0,1,((y1-y0)//14+2,(x1-x0)//14+2)).astype(np.float32),(x1-x0,y1-y0),interpolation=cv2.INTER_CUBIC);wear=np.clip(n-1.0,0,1)[...,None]
        c=np.float32(col)*(.22+.78*s[...,None])*(1+.05*n[...,None]);c=c*(1-wear*.7)+np.float32([40,58,92])*wear*.7;A[y0:y1,x0:x1,:3]=c;A[y0:y1,x0:x1,3]=1
    Y=(18,150,214)
    # mesh at the sides
    for x in range(-H,W,54):
        for s_ in(1,-1):
            L=np.zeros((H,W),np.uint8);cv2.line(L,(x if s_>0 else W-x,0),((x+H) if s_>0 else W-x-H,H),255,2,cv2.LINE_AA);L[:,150:W-150]=0;m=L.astype(np.float32)/255*.55;A[...,:3]=A[...,:3]*(1-m[...,None])+np.float32([60,66,74])*m[...,None];A[...,3]=np.maximum(A[...,3],m)
    bar(0,0,64,H,Y);bar(W-64,0,W,H,Y);bar(140,0,158,H,(40,44,50));bar(W-158,0,W-140,H,(40,44,50))
    bar(0,1770,W,1830,Y,False);bar(0,0,W,46,(30,34,40),False);bar(0,1360,150,1392,(44,48,56),False);bar(W-150,1360,W,1392,(44,48,56),False);bar(0,700,150,726,(44,48,56),False);bar(W-150,700,W,726,(44,48,56),False)
    # floor plate
    p=np.full((90,W,3),(44,48,54),np.uint8)
    for y in range(6,90,22):
        for x in range(0,W,36): cv2.line(p,(x+(y//22%2)*18,y),(x+(y//22%2)*18+14,y+9 if (x//36+y//22)%2 else y-9),(96,104,112),4,cv2.LINE_AA)
    A[1830:,:,:3]=p*np.linspace(1,.35,90)[:,None,None];A[1830:,:,3]=1
    sh=cv2.GaussianBlur(A[...,3],(0,0),16);al=np.maximum(A[...,3],sh*.45);return (A[...,:3]*A[...,3:]).astype(np.float32),al[...,None]
CG,CA=cage();CGp=CG
def led(fr,j,t):
    x0,y0,x1,y1=W-330,64,W-176,206;fr[y0:y1,x0:x1]=(12,12,14);cv2.rectangle(fr,(x0,y0),(x1,y1),(70,76,84),4);s='0' if j==0 else str(j)
    fr=_put(fr,_en(s,96,700,0,(60,120,255),0),x0+52,y0+106);a=.5+.5*math.sin(t*9);p=np.int32([(x1-52,y0+92-int(a*8)),(x1-30,y0+92-int(a*8)),(x1-41,y0+58-int(a*8))]);cv2.fillPoly(fr,[p],(60,120,255),cv2.LINE_AA);return fr
def frame(n):
    t=n/FPS;p=pos(t);v=(pos(t+.017)-pos(t-.017))/.034;s=p*F+drift(t);fr=np.zeros((H,W,3),np.uint8);j=int(np.clip(round(p),0,NF))
    for i in range(NF+1):
        # floor i: its ceiling line is higher on screen; y grows down
        top=int(round((s-i*F)))-(WH-H)
        y0,y1=max(0,top),min(H,top+WH)
        if y1>y0:
            im=FL[i][0]
            rel=(s-i*F)/F;ih,iw=im.shape[:2];z=1+(.045*np.clip((t-AT[i])/1.6,0,1) if i<NF else .05*ease((t-AT[NF])/3.6));off=int((ih-WH)/2-rel*(ih-WH)*.5*.98);u=int((iw-W)/2+math.sin(t*1.1)*8)
            if z>1.001: M=np.float32([[z,0,iw/2*(1-z)],[0,z,ih/2*(1-z)]]);im=cv2.warpAffine(im,M,(iw,ih))
            a=y0-top+off;a=int(np.clip(a,0,ih-(y1-y0)));fr[y0:y1]=im[a:a+(y1-y0),u:u+W]
            # inner shade under the slab
            g=np.clip(1-(np.arange(y0,y1)-top)/320,0,1)**2*.55;fr[y0:y1]=(fr[y0:y1]*(1-g)[:,None,None]).astype(np.uint8)
        b=top-SL;y0,y1=max(0,b),min(H,b+SL)
        if y1>y0: fr[y0:y1]=SLAB[y0-b:y1-b]
    fr=blurmove(fr,min(260,abs(v)*F/30*.55),1)
    # cage, rattling
    a=.6+min(3.5,abs(v)*.9);dx,dy=a*math.sin(t*61),a*math.cos(t*53);M=np.float32([[1.012,0,-6+dx],[0,1.012,-10+dy]])
    gx=float(ease((t-AT[NF]-.45)/.9)) if t>AT[NF]+.45 else 0.
    if gx>0: M=np.float32([[1+1.25*gx,0,-W/2*1.25*gx],[0,1+1.25*gx,-H*.45*1.25*gx]])
    lum=.55+.45*float(np.clip(fr[600:1300:20,300:800:20].mean()/110,0,1));o=cv2.warpAffine(CA,M,(W,H),borderMode=cv2.BORDER_REPLICATE)[...,None];o=o*(1-gx);c=(1-gx)*cv2.warpAffine(CG,M,(W,H),borderMode=cv2.BORDER_REPLICATE);fr=np.clip(fr*(1-o)+c*lum,0,255).astype(np.uint8)
    fr=jolt(fr,shake(t,AT[1:],9,11))
    if t<AT[1]: fr=dust(fr,t,.7)
    fr=glow(fr,222,.15);fr=dark(fr,980,200,.42)
    if gx<=0: fr=led(fr,j,t)
    if t<AT[1]: fr=tt(fr,t,C['hook'][0],470,-.45,AT[1]-.12,en=C['hook'][1],size=108,esz=36,maxw=800,fout=.12)
    for i in range(1,NF+1):
        b=AT[i+1]-MV*.6 if i<NF else TE-.05
        fr=tt(fr,t,FL[i][1],470,AT[i]-.14,b,en=FL[i][2],size=122 if i<NF else 150,esz=36,maxw=780,style='slam',fout=.1)
    if AT[1]<t<TE-.1 and C.get('tag'): fr=tag(fr,C['tag'],1690,32)
    fr=end(fr,t,TE,*(C.get('end') or []));return finish(fr,n,.24)
from reelkit import _en,_put
def score(out):
    import sound as A;from sound import strings,brass,drums,taiko,choir,subdrop,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz
    m.add(drone(Z('D1'),2.4),0,-9);m.add(taiko(46,1.8),.02,-5,0,'hall',-6)
    # the lift: motor whine and rattle
    for i in range(1,NF+1):
        d=MV+.12;k=A.T(d);f=70+90*np.sin(np.pi*np.clip(k/d,0,1));w=A.norm(np.tanh(2*np.sin(2*np.pi*np.cumsum(f)/A.SR)+.6*np.sin(2*np.pi*np.cumsum(f*3.01)/A.SR))*np.sin(np.pi*k/d)**.6);m.add(A.bp(w,90,1800),AT[i]-MV,-13);m.add(A.whoosh(.5,600),AT[i]-MV,-11)
        cl=A.norm(sum(np.sin(2*np.pi*q*A.T(.5))*np.exp(-A.T(.5)*r) for q,r in((523,16),(1187,22),(1930,30),(2810,38)))+A.bp(A.nz(A.T(.5)),1500,7000)*np.exp(-A.T(.5)*70));m.add(cl,AT[i]-.02,-13,.1,'hall',-7);drums(m,AT[i],-7 if i<NF else -3,i in(1,NF//2,NF))
    B=1.22/4;ost(m,AT[1],AT[NF]-.1,B/2,['D4','A4','D5','A4','F4','A4','D5','A4'],-17,4,True,-8)
    A.khaleeji(m,AT[3],AT[NF]-.05,B,-15,2)
    R=['D2','D2','Bb1','Bb1','F2','F2','C2','C2']*3
    for i in range(1,NF): m.add(brass(Z(R[i-1]),1.3),AT[i],-12+i*.4,0,'hall',-9);m.add(strings(Z(R[i-1])*4,1.35,.2,.3,seed=i),AT[i],-19+i*.5,.2,'hall',-8)
    if C.get('site_sound'):
        for q in(1,min(3,NF-1)): m.add(A.real(C['site_sound'],4+6*q,AT[q+1]-AT[q]+.2)*3,AT[q],-11)
    m.add(revcym(1.4),AT[NF]-1.4,-9);m.add(crash(),AT[NF],-14);m.add(subdrop(),AT[NF],-5)
    d=TT-AT[NF];m.add(choir([Z('D4'),Z('Fs4'),Z('A4')],d,.3,1.4),AT[NF],-11,0,'hall',-6);m.add(brass(Z('D2'),d),AT[NF],-9,0,'hall',-8)
    for q in('D4','A4','Fs5'): m.add(strings(Z(q),d,.2,.9),AT[NF],-14,0,'hall',-7)
    for i,q in enumerate(('A5','D6','Fs6')): m.add(A.piano(Z(q),2.2,1,i),TE+.1+i*.16,-13,0,'hall',-7)
    A.master(m,out)
if __name__=='__main__': run(name,TT,frame,score,[0,.9]+[a+.3 for a in AT[1:]]+[TE-.3,TE+1.8])
