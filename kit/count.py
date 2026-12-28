"""COUNT reel: "how many are in this picture?", five seconds, then they light up one by one. The last one is the hard one.
Use:  REEL_DIR=/work python3 count.py plan.json sheet   then   ... all
"photo": one wide real photo. "points": [x, y, height] of each person in photo pixels, x,y = the middle of the body. Put the hidden one last.
"outline" (optional): one or more shapes [[x,y],...] around the parts of the hidden one that can be seen. Count twice, a wrong number kills the reel."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
_a=photo(C['photo'],up=1.,sharp=0);_s=1200/_a.shape[0];WN=int(_a.shape[1]*_s);U=2.4;PIC=look(cv2.resize(_a,None,fx=_s*U,fy=_s*U,interpolation=2),1.18,1.05,.02,0,1.06,.10);PIC=cv2.addWeighted(PIC,1.35,cv2.GaussianBlur(PIC,(0,0),2.2),-.35,0)
P_=[(x*_s,y*_s,z*_s) for x,y,z in C['points']];N1=len(P_)-1;XR=max(p[0] for p in P_);XL=min(p[0] for p in P_);XM=(XL+XR)/2;assert 3<=len(P_)<=10 and WN>=1300,'3 to 10 points on a wide photo'
def view(cx,cy,hh,rot=0.):
    hw=hh*9/32;hh=min(hh,1190);cx=float(np.clip(cx,hw+2,WN-2-hw));cy=float(np.clip(cy,hh/2+2,1198-hh/2));k=H/(hh*U);M=cv2.getRotationMatrix2D((cx*U,cy*U),rot,k);M[0,2]+=W/2-cx*U;M[1,2]+=H/2-cy*U;return cv2.warpAffine(PIC,M,(W,H),flags=1 if k>.6 else 3,borderMode=cv2.BORDER_REFLECT_101),lambda p:np.float32([(p[0]-cx)*U*k+W/2,(p[1]-cy)*U*k+H/2]),k*U
T1,T2_=1.55,6.55;ST=.46;TQ=T2_+N1*ST;TH=TQ+1.15;T5=TH+1.75;TE=T5+2.0;TT=TE+2.3
_c=cv2.GaussianBlur(np.interp(np.linspace(0,1,401),[0,.10,.30,.52,.66,.90,1],[XM,XR-120,XR-120,(XR+XM)/2,XM,XL+170,XL+170]).astype(np.float32)[None],(0,0),12)[0];_c[:3]=XM;CX=np.linspace(0,1,401);CY=_c
yy=np.arange(H)[:,None].astype(np.float32);xx=np.arange(W)[None].astype(np.float32)
def spot(fr,c,rx,ry,k):
    d=((xx[:,::4]-c[0])/rx)**2+((yy[::4]-c[1])/ry)**2;m=1/(1+np.exp(np.clip((d-1)*7,-60,60)));m=cv2.resize(m.astype(np.float32),(W,H))[...,None];g=cv2.cvtColor(cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR);return (fr*(1-k)+k*(fr*m*1.08+g*(1-m)*.26)).clip(0,255).astype(np.uint8)
HB=[np.float32(q)*_s for q in C.get('outline',[])]
def hidden(fr,p,k,t):
    m=np.zeros((H,W),np.uint8);Q=[np.int32(np.stack([p(a) for a in q])*16) for q in HB];cv2.fillPoly(m,Q,255,cv2.LINE_AA,4);m=cv2.GaussianBlur(m,(0,0),3)[...,None]/255.;g=cv2.cvtColor(cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR);o=(fr*(1-k)+k*(np.clip(fr*1.5+14,0,255)*m+g*(1-m)*.40)).clip(0,255).astype(np.uint8)
    l=np.zeros_like(fr);cv2.polylines(l,Q,True,GOLD,6,cv2.LINE_AA,4);b=cv2.GaussianBlur(cv2.resize(l,(W//4,H//4)),(0,0),5);return cv2.add(cv2.add(o,cv2.convertScaleAbs(l,alpha=k*(.8+.2*math.sin(t*9)))),cv2.convertScaleAbs(cv2.resize(b,(W,H)),alpha=1.3*k))
def frame(n):
    t=n/FPS;fl=0;ex=None
    if t<T1: k=float(ease(np.clip(t/T1,0,1)));fr,p,s=view(XM-130+130*k,610,620+470*k,2.2*(1-k))
    elif t<T2_:                                                                  # slow look along the whole site, to the left like reading
        v=(t-T1)/(T2_-T1);k=float(ease(np.clip(v*1.04,0,1)));fr,p,s=view(float(np.interp(v,CX,CY)),610,1090-150*float(np.clip(v*3,0,1)))
    elif t<TQ:
        j=int((t-T2_)/ST);v=t-T2_-j*ST;a=P_[j];b=P_[j-1] if j else (XL+170,610,460);u=float(eo(np.clip(v/.20,0,1)));fr,p,s=view(b[0]+(a[0]-b[0])*u,b[1]+(a[1]-b[1])*u+20,(b[2]+(a[2]-b[2])*u)*2.25*(1-.05*v))
        fr=blurmove(fr,max(0,.15-v)*760,0);fr=spot(fr,p((a[0],a[1])),a[2]*.36*s,a[2]*.62*s,float(np.clip((v-.10)/.08,0,1)));fl=.16*math.exp(-v*16);ex=(j+1,v)
    elif t<TH: v=t-TQ;fr,p,s=view(P_[-1][0],580,900-60*v);fr=cv2.convertScaleAbs(fr,alpha=.42+.05*math.sin(v*12))
    elif t<T5: v=t-TH;u=float(eo(np.clip(v/.28,0,1)));a=P_[-1];fr,p,s=view(a[0],580+(a[1]+92-580)*u,830-(830-385+14*v)*u);fr=hidden(fr,p,float(np.clip((v-.15)/.15,0,1)),t) if HB else spot(fr,p((a[0],a[1])),a[2]*.36*s,a[2]*.62*s,float(np.clip((v-.10)/.08,0,1)));fl=.4*math.exp(-v*10);ex=(N1+1,v)
    else: v=t-T5;k=float(ease(np.clip(v/(TT-T5),0,1)));fr,p,s=view(XM-80+160*k,600,560+560*float(eo(np.clip(v/1.4,0,1))));fl=.3*math.exp(-v*9)
    fr=glow(fr,218,.22);fr=dust(fr,t,.35);fr=jolt(fr,shake(t,[T2_+i*ST for i in range(N1)]+[TH,T5],14 if TH<=t<T5 else 7,9));fr=flash(fr,fl)
    if ex:
        i,v=ex;z=1+1.1*math.exp(-v*15);put(fr,_en(str(i),int(300*z) if i<=N1 else int(380*z),800,0.,GOLD,1.5),830 if i==N1+1 else 200,560 if i==N1+1 else 480,float(np.clip(v/.06,0,1)))
    if T1<=t<T2_:                                                                # five seconds, a ring that empties
        q=T2_-t;c=(W//2,1560);o=fr.copy();cv2.circle(o,c,112,(16,13,12),-1,cv2.LINE_AA);fr=cv2.addWeighted(o,.62,fr,.38,0);cv2.circle(fr,c,112,(90,88,86),8,cv2.LINE_AA);cv2.ellipse(fr,c,(112,112),-90,0,360*(q%1),(GOLD if q>2 else RED),12,cv2.LINE_AA);put(fr,_en(str(int(math.ceil(q))),int(120*(1+.25*math.exp(-(1-(q%1 or 1))*9))),800,0.,WHITE,1.),c[0],c[1]+43,1.)
    fr=tt(fr,t,C['hook'][0],290,-.45,T1-.03,en=C['hook'][1],size=165,esz=38,maxw=985,shade=1.9,fout=.06)
    fr=tt(fr,t,C['go'][0],290,T1+.02,T1+2.2,en=C['go'][1],size=140,esz=40,maxw=985,shade=1.9,fout=.15)
    fr=tt(fr,t,C['all'][0],860,TQ+.05,TH-.02,en=C['all'][1],size=190,esz=48,maxw=985,shade=1.2,fout=.05)
    fr=tt(fr,t,C['last'][0],300,T5+.1,TE+.02,en=C['last'][1],size=150,esz=42,maxw=985,shade=1.9)
    fr=tt(fr,t,C['ask'][0],1560,T5+.75,TE+.02,en=C['ask'][1],size=140,esz=40,maxw=800,shade=1.8)
    if .3<t<TE: fr=tag(fr,'شغل حقيقي من مواقعنا',1800,30,.7)
    fr=end(fr,t,TE);return finish(fr,n,.24)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz;SR=A.SR;m.add(taiko(44,2.),0,-3,0,'hall',-5)
    for q in('D3','A3','D4'): m.add(strings(Z(q),T1+.1,.05,.2,3000),0,-14,0,'hall',-5)
    ost(m,0,T2_-.02,.25,['D3','A3','F3','A3','D3','A3','E3','A3'],-15,4);m.add(drone(Z('D1'),T2_),0,-17)
    for i in range(5):
        a=T1+i;m.add(taiko(50+3*i,1.4),a,-6+.6*i,0,'hall',-6)
        for j in(0,.5): m.add(A.click(1700 if j==0 else 1300,150),a+j,-9,0,'hall',-8)
    m.add(strings(Z('A4'),2.4,1.8,.1,2600),T2_-2.4,-17,0,'hall',-5);m.add(revcym(.8),T2_-.8,-14)
    for i in range(N1): a=T2_+i*ST;m.add(taiko(52+3*i,1.2),a,-3,0,'hall',-6);m.add(A.whoosh(.2,1600,.6),max(0,a-.08),-12,(-1)**i*.3);m.add(brass(Z(('D3','F3','G3','A3','Bb3','C4','D4','F4','G4')[i]),.42,1500),a,-11,0,'hall',-7);m.add(A.piano(Z(('D5','F5','G5','A5','Bb5','C6','D6','F6','G6')[i]),1.2,1,i),a,-10,0,'hall',-5)
    m.add(taiko(38,2.),TQ,-6,0,'hall',-4);[m.add(taiko(46,.8),TQ+a,-10,0,'hall',-7) for a in(.45,.62)];m.add(revcym(.55),TH-.55,-12)
    m.add(taiko(37,2.6),TH,0,0,'hall',-4);m.add(A.boom(34,2.2),TH,-2);m.add(subdrop(1.3),TH,-10)
    for q in('D2','D3','A3','D4','Fs4'): m.add(brass(Z(q),1.4,1800),TH,-13,0,'hall',-6)
    for a,b,ch in((TH,T5+.1,('D3','A3','D4','Fs4')),(T5,TE+.1,('G2','D3','B3','G4')),(TE,TT,('D2','D3','A3','Fs4','D5'))):
        for q in ch: m.add(strings(Z(q),b-a,.08,.6),a,-12,0,'hall',-5)
    m.add(choir([Z('D4'),Z('G4'),Z('B4')],TE-T5+.2,.3,.6),T5,-14,0,'hall',-4);m.add(taiko(46,2.),T5,-4,0,'hall',-5);m.add(crash(),T5,-20);m.add(taiko(44,2.),TE,-5,0,'hall',-5)
    for i,q in enumerate(('B4','D5','G5','B5','A5','G5','A5','D6')): m.add(A.piano(Z(q),2.4,1,i),T5+.1+i*.42,-10,(-1)**i*.25,'hall',-4)
    A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.1,1.4,2.2,4,6.2,6.9,7.35,7.8]+[TQ+.5,TH+.6,T5+1.2])
