"""FLOORS reel: "read from the bottom up". Three real phone clips stacked like the floors of a building, they arrive one by one from the ground.
Use:  REEL_DIR=/work python3 floors.py plan.json sheet   then   ... all
"floors": 3 clips, the BOTTOM one first. Each: "clip", "at" (start second), "speed" (.5 to .75), "turn" (90, -90, 180 if filmed sideways), "y" and "y_end" (which height of the picture to show, 0 to 1, y_end lets the camera move to a head or a hand), "name": [Arabic, ENGLISH], "shift" (moves a long name left).
Filmed sideways clips are perfect here, they stay sharp. The clip must last (11 minus its start time) times speed seconds. All real, no drawing."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
SH_=640;T2_,T3,T4=2.3,4.3,6.3;TE=8.7;TT=TE+2.3
F=C['floors'];assert len(F)==3,'three clips, the bottom one first'
ST_=[0,T2_,T3];CLS=[]
for d,a in zip(F,ST_): v=d.get('speed',.6);CLS.append(Cl(d['clip'],d['at'],d['at']+(TT-a)*v+.1))
def strip(x,cy,z,ex=1.):
    h,w=x.shape[:2];k=1080./w*z;o=cv2.warpAffine(x,np.float32([[k,0,540-w/2*k],[0,k,320-cy*h*k]]),(1080,SH_),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101);o=cv2.addWeighted(o,1.5,cv2.GaussianBlur(o,(0,0),2.2),-.5,0);return look(o,1.16,1.03,.02,0,ex,.04)
def pic(i,t):
    d=F[i];q=t-ST_[i];x=CLS[i].at(d['at']+max(0,q)*d.get('speed',.6));r=d.get('turn',0)
    if r: x=cv2.rotate(x,{90:cv2.ROTATE_90_CLOCKWISE,-90:cv2.ROTATE_90_COUNTERCLOCKWISE,180:cv2.ROTATE_180}[r])
    y0,y1=d.get('y',.5),d.get('y_end',d.get('y',.5));z=d.get('zoom',1.08)+.012*q+(.55*(1-float(eo(np.clip(t/.75,0,1),2))) if i==0 else 0);return strip(x,y0+(y1-y0)*float(ease(np.clip((q-1.2)/1.8,0,1))),z,d.get('light',1.04))
s1=lambda t:pic(0,t);s2=lambda t:pic(1,t);s3=lambda t:pic(2,t)
def frame(n):
    t=n/FPS;fl=0;fr=np.zeros((H,W,3),np.uint8);fr[:]=(22,18,16)
    if t<T3:                                                                    # building paper behind the empty floors
        for y in range(0,1280,64): cv2.line(fr,(0,y),(W,y),(38,31,27),1)
        for x in range(0,W,64): cv2.line(fr,(x,0),(x,1280),(38,31,27),1)
    a=s1(t);k0=float(eo(np.clip((t+.12)/.45,0,1)));y=1280+int((1-k0)*300);fr[y:]=a[:H-y]
    for T_,s,y0 in((T2_,s2,640),(T3,s3,0)):
        if t>=T_:
            q=float(np.clip((t-T_)/.30,0,1));k=1-(1-q)**3;im=s(t);y=int(y0-(1-k)*639);b=max(0,-y);e=min(H,y+SH_);im=blurmove(im,(1-q)*260,1) if q<1 else im;fr[max(0,y):e]=im[b:b+e-max(0,y)]
            fl=max(fl,.28*math.exp(-(t-T_-.28)*10) if t>T_+.28 else 0)
    top=1280 if t<T2_+.28 else 640 if t<T3+.28 else 0
    for y in(1280,640): 
        if y>=top and y>0: cv2.rectangle(fr,(0,y-4),(W,y+4),GOLD,-1)
    if t<T2_+.05:                                                              # arrows that climb, showing where to read next
        for j in range(4):
            p=((t*1.5+j/4.)%1.);y=int(top-70-p*(top-760 if top>700 else 300));al=math.sin(p*math.pi)*.9;o=fr.copy();cv2.polylines(o,[np.int32([(W//2-62,y+34),(W//2,y-24),(W//2+62,y+34)])],False,GOLD,17,cv2.LINE_AA);fr=cv2.addWeighted(o,al,fr,1-al,0)
    lab=lambda k,y,T_,num,en:(put(fr,_ar(k,118,420,WHITE,GOLD,1.8),W-190-F[int(num)-1].get('shift',0),y,float(np.clip((t-T_)/.2,0,1))),put(fr,_en(num,150,800,0.,GOLD,1.8),110,y,float(np.clip((t-T_)/.2,0,1))),put(fr,_en(en,36,500,4.,WHITE,1.5),W-190-F[int(num)-1].get('shift',0),y+92,float(np.clip((t-T_-.15)/.2,0,1))))
    sh=1. if t<T4 else float(np.clip(1-(t-T4)/.2,0,1))
    if sh>0:
        lab(F[0]['name'][0],1700,.55,'1',F[0]['name'][1])
        if t>T2_+.25: lab(F[1]['name'][0],1080,T2_+.25,'2',F[1]['name'][1])
        if t>T3+.25: lab(F[2]['name'][0],440,T3+.25,'3',F[2]['name'][1])
    fr=glow(fr,222,.16);fr=dust(fr,t,.25);fr=jolt(fr,shake(t,[.12,T2_+.28,T3+.28],10,10));fr=flash(fr,fl)
    fr=tt(fr,t,C['hook'][0],330,-.45,T3-.02,en=C['hook'][1],size=185,esz=48,maxw=960,shade=1.2,fout=.06)
    fr=tt(fr,t,C['last'][0],900,T4+.1,TE+.02,en=C['last'][1],size=180,esz=46,maxw=980,shade=3.2)
    if .3<t<TE: fr=tag(fr,'مراحل حقيقية من مشاريعنا',1866,28,.85)
    fr=end(fr,t,TE);return finish(fr,n,.2)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz;ost(m,0,T4,.25,['D3','A3','D4','A3','F3','A3','D4','A3'],-15,4)
    for h,d,br in((.05,46,('D3','A3')),(T2_+.28,42,('F3','C4')),(T3+.28,38,('A3','D4','Fs4'))): m.add(taiko(d,2.2),h,0,0,'hall',-4);m.add(subdrop(1.),h,-11);[m.add(brass(Z(q),1.2),h,-13,0,'hall',-5) for q in br];m.add(crash(),h,-21)
    for a in(T2_,T3): m.add(A.whoosh(.6,1200,.6),a-.3,-8,(-1)**int(a)*.3);m.add(revcym(.7),a-.45,-14)
    for a,b,c in((0,T2_+.3,('D2','D3','A3')),(T2_+.28,T3+.3,('F2','C3','A3','F4')),(T3+.28,TT,('D2','D3','A3','Fs4','D5'))):
        for q in c: m.add(strings(Z(q),b-a,.1,.5),a,-12,0,'hall',-5)
    m.add(choir([Z('D4'),Z('Fs4'),Z('A4')],2.4,.05,.9),T3+.28,-12,0,'hall',-4)
    y=0;i=0
    while y<T4: m.add(taiko(54 if i%2==0 else 68,1.),y,-9 if i%2==0 else -13,(-1)**i*.2,'hall',-7);y+=.5;i+=1
    for j,q in enumerate(('A4','D5','Fs5','A5','D6')): m.add(A.piano(Z(q),2.2,1,j),T4+.1+j*.22,-9,(-1)**j*.3,'hall',-4)
    m.add(taiko(44,2.),TE,-6,0,'hall',-5);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.03,.3,.9,1.8,2.4,3.4,4.4,5.4,6.1,7.4])
