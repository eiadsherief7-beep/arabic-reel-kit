"""SLIDER reel: the same building before and after, lined up exactly, with a line you pull across. Two pairs, then "which change do you like?".
Use:  REEL_DIR=/work python3 slider.py plan.json sheet   then   ... all
Each pair: "before" and "after" photos of the SAME place, never two different buildings. "points_before" and "points_after": 6 or more spots you can see in both photos (window corners, roof corners), in photo pixels, same order. "view": [[x,y,height],[x,y,height]] camera at the start and at the end, in the after photo's pixels.
This is the most honest reel a builder can post. Ask for a photo from the same spot on every visit."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
U=1.7
def pair(b,a,src,dst,exb=1.,exa=1.):
    B=photo(b,up=1.);A_=look(photo(a,up=U),1.16,1.05,.03,0,exa,.06);h,w=A_.shape[:2];Hm,_=cv2.findHomography(np.float32(src),np.float32(dst)*U,cv2.RANSAC,14*U);X=cv2.warpPerspective(cv2.copyMakeBorder(B,500,0,0,0,cv2.BORDER_REFLECT_101),Hm@np.float64([[1,0,0],[0,1,-500],[0,0,1]]),(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE);sk=B[:40].mean((0,1));M=cv2.warpPerspective(np.full(B.shape[:2],255,np.uint8),Hm,(w,h));yy=np.arange(h)[:,None];top=np.argmax(M>0,0)[None];m=np.clip((yy-top-4)/(60*U),0,1)*(M.max(0)[None]>0);m=cv2.GaussianBlur(m.astype(np.float32),(0,0),6)[...,None];X=(X*m+sk*(1-m)).astype(np.uint8);return look(X,1.14,1.02,.02,0,exb,.05),A_
assert len(C['pairs'])==2,'two before and after pairs'
P1,P2=[pair(d['before'],d['after'],d['points_before'],d['points_after'],d.get('light_before',1.),d.get('light_after',1.)) for d in C['pairs']];VW1,VW2=[d['view'] for d in C['pairs']]
def crop(im,cx,cy,hh):
    k=H/(hh*U);hw=hh*9/32;cx=float(np.clip(cx,hw+1,im.shape[1]/U-1-hw));cy=float(np.clip(cy,hh/2+1,im.shape[0]/U-1-hh/2));return cv2.warpAffine(im,np.float32([[k,0,W/2-cx*U*k],[0,k,H/2-cy*U*k]]),(W,H),flags=1)
T1,T2_=4.3,8.5;TE=10.9;TT=TE+2.3
K1=[(0,.98),(.12,.96),(.62,.10),(1.25,.88),(1.9,.42),(2.5,.62),(3.05,-.03),(9,-.03)];K2=[(0,1.02),(.35,1.),(1.0,.45),(1.55,.72),(2.35,-.03),(9,-.03)]
def slide(b,a,s,vert,t,lab):
    o=b.copy()
    if vert: y=int(np.clip(s,-.02,1.02)*H);y0=max(0,y);o[y0:]=a[y0:]            # above the line still the old one, below already finished
    else: x=int(np.clip(s,-.02,1.02)*W);x0=max(0,x);o[:,x0:]=a[:,x0:]
    if -.01<s<1.01:
        l=np.zeros((H,W),np.uint8);(cv2.line(l,(0,y),(W,y),255,9) if vert else cv2.line(l,(x,0),(x,H),255,9));g=cv2.resize(cv2.GaussianBlur(cv2.resize(l,(W//4,H//4)),(0,0),7),(W,H));o=cv2.add(o,cv2.merge([cv2.convertScaleAbs(g,alpha=q) for q in(.5,1.3,1.9)]));o[l>0]=(255,255,255);c=(W//2,y) if vert else (x,1180);cv2.circle(o,c,66,(255,255,255),-1,cv2.LINE_AA);cv2.circle(o,c,66,GOLD,7,cv2.LINE_AA)
        for sg in(-1,1): d=np.float32([(18,-20),(38,0),(18,20)])*[sg,1];d=d[:,::-1] if vert else d;cv2.polylines(o,[np.int32(d+c)],False,(30,26,24),9,cv2.LINE_AA)
    al=lambda v:float(np.clip(v,0,1))*lab
    if vert: put(o,_ar('قبل',120,300,WHITE,GOLD,1.6),W-160,int(min(y-80,H*.60)),al((y-640)/150));put(o,_ar('بعد',120,300,GOLD,GOLD,1.6),W-160,int(max(560,min(H-330,y+190))),al((H-420-y)/150))
    else: put(o,_ar('قبل',120,300,WHITE,GOLD,1.6),160,1430,al((x-300)/140));put(o,_ar('بعد',120,300,GOLD,GOLD,1.6),W-160,1430,al((W-300-x)/140))
    return o
def frame(n):
    t=n/FPS;fl=0
    if t<T2_:
        j=0 if t<T1 else 1;v=t-(T1 if j else 0);d=(T2_-T1) if j else T1;u=float(ease(np.clip(v/d,0,1)));a,b=(VW2 if j else VW1);cx,cy,hh=[p+(q-p)*u for p,q in zip(a,b)];B,A_=(P2 if j else P1);kk=K2 if j else K1
        xs=[q[0] for q in kk];ys=[q[1] for q in kk];i=max(0,min(len(xs)-2,int(np.searchsorted(xs,v,side='right')-1)));s=ys[i]+(ys[i+1]-ys[i])*float(ease(np.clip((v-xs[i])/(xs[i+1]-xs[i]),0,1)));fr=slide(crop(B,cx,cy,hh),crop(A_,cx,cy,hh),s,j==1,t,1.)
        if j: fr=blurmove(fr,max(0,.09-v)*900,1);fl=.25*math.exp(-v*12)
        dn=(2.35 if j else 3.05);fl=max(fl,.35*math.exp(-(v-dn)*9) if v>=dn else 0)
    else:
        v=t-T2_;k=float(eo(np.clip(v/.4,0,1)));a=crop(P1[1],VW1[1][0],VW1[1][1],VW1[1][2]+30-20*v)[430:1390];b=crop(P2[1],VW2[1][0],VW2[1][1]-80,VW2[1][2]-40-20*v)[330:1290];fr=np.zeros((H,W,3),np.uint8);fr[:960]=np.roll(a,int(-(1-k)*W),1);fr[960:]=np.roll(b,int((1-k)*W),1);cv2.rectangle(fr,(0,955),(W,965),GOLD,-1);[put(fr,_en(str(i+1),190,800,0.,GOLD,1.6),150,y,k) for i,y in((0,230),(1,1700))];fl=.25*math.exp(-v*12)
    fr=glow(fr,222,.18);fr=dust(fr,t,.2);fr=jolt(fr,shake(t,[.62,3.05,T1,T1+2.35,T2_],8,11));fr=flash(fr,fl)
    fr=tt(fr,t,C['hook'][0],250,-.45,T1-.03,en=C['hook'][1],size=150,esz=42,maxw=985,shade=1.9,fout=.06)
    fr=tt(fr,t,C['second'][0],250,T1+.05,T2_-.03,en=C['second'][1],size=175,esz=46,maxw=940,shade=1.9,fout=.06)
    fr=tt(fr,t,C['ask'][0],985,T2_+.25,TE+.02,en=C['ask'][1],size=150,esz=40,maxw=985,shade=3.)
    if .3<t<TE: fr=tag(fr,'شغل حقيقي من مواقعنا',1840,30,.8)
    fr=end(fr,t,TE);return finish(fr,n,.22)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz;m.add(taiko(46,2.),0,-2,0,'hall',-5);ost(m,0,T2_-.02,.25,['D3','A3','D4','A3','F3','A3','E4','A3'],-15,4)
    for a,d in((.12,.5),(.62,.6),(1.25,.65),(1.9,.6),(2.5,.55),(T1+.35,.65),(T1+1.,.55),(T1+1.55,.8)): m.add(A.whoosh(d,1200,.6),a,-9,(-1)**int(a*7)*.4);k=A.T(d);m.add(A.norm(A.bp(A.nz(k),1800,6500)*np.sin(np.pi*k/d)),a,-19)
    for h in(3.05,T1+2.35): m.add(revcym(.7),h-.7,-12);m.add(taiko(40,2.6),h,0,0,'hall',-4);m.add(crash(),h,-18);m.add(subdrop(1.3),h,-10);m.add(choir([Z('D4'),Z('F4'),Z('A4')],1.4,.1,.6),h,-13,0,'hall',-4);[m.add(A.piano(Z(q),2.,1,i),h+.05+i*.1,-10,(-1)**i*.3,'hall',-4) for i,q in enumerate(('D5','F5','A5','D6'))]
    for a in(T1,T2_): m.add(taiko(50,1.8),a,-3,0,'hall',-6)
    for a,b,ch in((0,3.1,('D2','D3','A3')),(3.05,T1+.1,('Bb2','F3','D4','F4')),(T1,T1+2.4,('D2','D3','A3','F4')),(T1+2.35,T2_+.1,('C3','G3','E4','G4')),(T2_,TE+.1,('A2','E3','Cs4','A4')),(TE,TT,('D2','D3','A3','Fs4','D5'))):
        for q in ch: m.add(strings(Z(q),b-a,.1,.5),a,-12,0,'hall',-5)
    for i in range(int(T2_/.5)): m.add(taiko(54 if i%2==0 else 68,1.),i*.5,-9 if i%2==0 else -13,(-1)**i*.2,'hall',-7)
    for i,q in enumerate(('E5','A5','Cs6','B5','A5','D6')): m.add(A.piano(Z(q),2.4,1,i),T2_+.3+i*.42,-10,(-1)**i*.25,'hall',-4)
    m.add(taiko(44,2.),TE,-5,0,'hall',-5);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.05,.4,1.1,2.7,3.4,4.5,5.3,6.4,7.4,9.8])
