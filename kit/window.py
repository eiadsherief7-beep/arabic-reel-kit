"""WINDOW reel: empty land, a phone comes up, and through the phone a real finished building stands on that land.
Use:  REEL_DIR=/work python3 window.py plan.json sheet   then   ... all
"land": wide photo, "eye" = height of the horizon in pixels, "x" = where the building stands.
"building": wide photo with a clear BLUE sky (the sky is cut out by colour). "left","right" = the sides to keep, "ground_left","ground_right" = where the wall meets the ground at those sides, "eye" = its horizon, "size" = 0.6 to 0.9.
Both photos taken standing up fit best. Always keep the small label that the picture is edited."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
U=1.75;B_=C['building'];G_=C['land']
def norm_(f): a=photo(f,up=1.,sharp=0);k=1200/a.shape[0];return cv2.resize(a,None,fx=k*U,fy=k*U,interpolation=2),k
LD,_kg=norm_(G_['photo']);LD=look(LD,1.14,1.0,.03,0,1.03,.06)
A9,_kb=norm_(B_['photo']);A9=cv2.resize(A9,None,fx=1/U,fy=1/U,interpolation=3);h9,w9=A9.shape[:2];L_,R_=B_['left']*_kb,B_['right']*_kb;GL,GR=B_['ground_left']*_kb,B_['ground_right']*_kb;EB=B_['eye']*_kb;EG=G_['eye']*_kg;MX=G_['x']*_kg;hs=cv2.cvtColor(A9,cv2.COLOR_BGR2HSV);sk=((hs[...,0]>95)&(hs[...,0]<125)&(hs[...,1]>60)&(hs[...,2]>120)).astype(np.uint8);n_,l_=cv2.connectedComponents(sk);top=np.unique(l_[0]);sk=np.isin(l_,top[top>0])
yy=np.arange(h9)[:,None];xx=np.arange(w9)[None];M9=np.where(sk,0,255).astype(np.uint8);M9[(xx<L_)|(xx>R_)|(yy>max(GL,GR)+60)]=0;M9=cv2.erode(M9,np.ones((3,3),np.uint8));M9=cv2.GaussianBlur(M9,(0,0),.9)
bl=GL+(xx-L_)*(GR-GL)/(R_-L_);M9=(M9*np.clip(1-(yy-bl-6)/44.,0,1)*np.clip((xx-L_)/6.,0,1)).astype(np.uint8)
VL=cv2.convertScaleAbs(look(A9,1.10,1.0,.02,0,.97,.05),alpha=1.);VL=np.clip(VL.astype(np.float32)*np.float32([1.03,1.,.96]),0,255).astype(np.uint8)
S=B_['size'];X0,Y0=MX-S*(L_+R_)/2,EG-S*EB                                              # both pictures share one eye level
hh,ww=LD.shape[:2];MM=np.float32([[S*U,0,X0*U],[0,S*U,Y0*U]]);V=cv2.warpAffine(VL,MM,(ww,hh),flags=2);VM=cv2.warpAffine(M9,MM,(ww,hh),flags=1)
sh=np.zeros((hh,ww),np.uint8);P9=lambda x,y:((X0+S*x)*U,(Y0+S*y)*U);cv2.fillPoly(sh,[np.int32([P9(L_-8,GL-14),P9(R_+8,GR-10),P9(R_+(R_-L_)*.24,GR+32),P9(R_+(R_-L_)*.12,GR+80),P9(L_+7,GL+32)])],255);sh=cv2.GaussianBlur(sh,(0,0),16)
LV=(LD*(1-sh[...,None]/255.*.55)).astype(np.uint8);a_=VM[...,None]/255.;HV=(LV*(1-a_)+V*a_).astype(np.uint8)
E=cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(V,6),(0,0),1.4),40,110);E=cv2.dilate(cv2.bitwise_and(E,cv2.erode((VM>200).astype(np.uint8)*255,np.ones((3,3)))),np.ones((2,2)));ol=cv2.morphologyEx((VM>128).astype(np.uint8)*255,cv2.MORPH_GRADIENT,np.ones((5,5)));E=cv2.max(E,ol)
EC=cv2.merge([cv2.convertScaleAbs(E,alpha=a) for a in(.16,.50,.85)]);EC=cv2.add(EC,cv2.convertScaleAbs(cv2.GaussianBlur(EC,(0,0),7),alpha=1.1));yb,yt=int((Y0+S*(max(GL,GR)+6))*U),int((Y0+S*(np.nonzero((M9>128).any(1))[0][0]-15))*U)
def cam(im,cx,cy,hv): k=H/(hv*U);return cv2.warpAffine(im,np.float32([[k,0,W/2-cx*U*k],[0,k,H/2-cy*U*k]]),(W,H),flags=1,borderMode=cv2.BORDER_REFLECT_101),k
RP=Shot(C['real'],3.5)
T1,T2_,T3,T4,T5=1.15,2.3,4.9,7.0,7.0;TE=9.2;TT=TE+2.3
def ar(cx,cy,hv,w,f):                                                         # land with lines (w) then the real wall and roof (f), both rise from the ground
    o,k=cam(LD,cx,cy,hv);yl=lambda u:(yb-(yb-yt)*u-cy*U)*k+H/2
    ys=np.arange(H)[:,None].astype(np.float32)
    if f>0: b,_=cam(HV,cx,cy,hv);m=np.clip((ys-yl(f*1.06))/26.,0,1)[...,None];o=(o*(1-m)+b*m).astype(np.uint8)
    if w>0:
        o=cv2.convertScaleAbs(o,alpha=1-.52*min(1,w*2)*(1-f));e,_=cam(EC,cx,cy,hv);m=np.clip((ys-yl(w*1.06))/20.,0,1)*(1-.92*np.clip((ys-yl(f*1.06)-60)/120.,0,1)*(f>0));o=cv2.add(o,(e*m[...,None]).astype(np.uint8))
    for u,c in((w,GOLD),(f,(255,240,215))):
        if .01<u<.99: y=int(yl(u*1.06));l=np.zeros((H,W),np.uint8);cv2.line(l,(0,y),(W,y),255,5);g=cv2.resize(cv2.GaussianBlur(cv2.resize(l,(W//4,H//4)),(0,0),6),(W,H));o=cv2.add(o,cv2.merge([cv2.convertScaleAbs(cv2.max(l,cv2.convertScaleAbs(g,alpha=2.4)),alpha=q/255.) for q in c]))
    return o
def rrect(m,x0,y0,x1,y1,r,v): cv2.rectangle(m,(x0+r,y0),(x1-r,y1),v,-1);cv2.rectangle(m,(x0,y0+r),(x1,y1-r),v,-1);[cv2.circle(m,p,r,v,-1,cv2.LINE_AA) for p in((x0+r,y0+r),(x1-r,y0+r),(x0+r,y1-r),(x1-r,y1-r))]
def frame(n):
    t=n/FPS;fl=0
    cx=MX+16*math.sin(t*.8);hv=1186-10*t if t<T4 else 1186
    if t<T1: hv=690+496*float(eo(np.clip(t/1.1,0,1),2));cx=MX+127-127*float(ease(np.clip(t/1.1,0,1)))
    cy=min(max(596,hv/2),1200-hv/2)
    if t<T5:
        bgd,_=cam(LD,cx,cy,hv);w=float(ease(np.clip((t-T2_+.25)/.9,0,1)));f=float(ease(np.clip((t-T2_-.55)/1.1,0,1)))
        if t<T1: fr=bgd
        else:
            v=t-T1;up=float(eo(np.clip(v/.75,0,1)));big=float(ease(np.clip((t-T3)/.62,0,1)));ph=1.-big
            pw,pl=int(372+(700)*big),int(790+760*big);px=W/2+(118*math.sin((t-T2_)*1.75) if t>T2_ else 0)*ph;py=1090+(1-up)*1500-(130*big);rot=(-9*(1-up)+2.2*math.sin(t*1.7))*ph
            inn=ar(cx,cy,hv,w,f);m=np.zeros((H,W),np.uint8);x0,y0,x1,y1=int(px-pw),int(py-pl),int(px+pw),int(py+pl);bd=int(24*ph+1)
            fr2=cv2.convertScaleAbs(cv2.GaussianBlur(bgd,(0,0),5),alpha=1-.42*min(1,v/.6)) if ph>0 else bgd
            B=np.zeros((H,W),np.uint8);rrect(B,x0-bd,y0-bd,x1+bd,y1+bd,96,255);rrect(m,x0,y0,x1,y1,76,255);R=cv2.getRotationMatrix2D((px,py),rot,1);B=cv2.warpAffine(B,R,(W,H));m=cv2.warpAffine(m,R,(W,H));shd=cv2.resize(cv2.GaussianBlur(cv2.resize(np.roll(B,40,0),(W//8,H//8)),(0,0),7),(W,H))[...,None]/255.
            fr=(fr2*(1-.55*shd*ph)).astype(np.float32);b=B[...,None]/255.;fr=fr*(1-b)+np.float32([30,27,26])*b;e=cv2.morphologyEx(B,cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))[...,None]/255.;fr=fr+e*np.float32([150,155,160])*.8*ph;a=m[...,None]/255.;fr=(fr*(1-a)+inn*a).clip(0,255).astype(np.uint8)
            if ph>.02:                                                       # camera corners and a round button
                o=fr.copy();q=[(x0+60,y0+110,1,1),(x1-60,y0+110,-1,1),(x0+60,y1-230,1,-1),(x1-60,y1-230,-1,-1)];pt=lambda x,y:tuple(int(k) for k in R@np.float32([x,y,1]))
                for x,y,sx,sy in q: cv2.line(o,pt(x,y),pt(x+70*sx,y),(245,245,245),6,cv2.LINE_AA);cv2.line(o,pt(x,y),pt(x,y+70*sy),(245,245,245),6,cv2.LINE_AA)
                c=pt(px,y1-108);cv2.circle(o,c,58,(245,245,245),7,cv2.LINE_AA);cv2.circle(o,c,44,(245,245,245),-1,cv2.LINE_AA);fr=cv2.addWeighted(o,.9*ph,fr,1-.9*ph,0)
        if t>=T3+.62 and t<T4: v=t-T3-.62;z=1+.05*v;fr=cv2.warpAffine(fr,cv2.getRotationMatrix2D((W/2,H*.52),0,z),(W,H))
        if T3+.55<=t: fl=.35*math.exp(-(t-T3-.55)*9)
    else: v=t-T5;fr=RP.at(v/(TT-T5),v);fl=.35*math.exp(-v*9)
    fr=glow(fr,215,.24);fr=dust(fr,t,.25);fr=jolt(fr,shake(t,[T1+.5,T2_+1.6,T3+.6,T5],9,9));fr=flash(fr,fl)
    fr=tt(fr,t,C['hook'][0],290,-.45,T1-.03,en=C['hook'][1],size=200,esz=48,maxw=940,shade=1.6,fout=.06)
    fr=tt(fr,t,C['lift'][0],150,T1+.05,T2_+.45,en=C['lift'][1],size=135,esz=36,maxw=800,shade=1.6,fout=.08)
    fr=tt(fr,t,C['home'][0],150,T2_+.6,T3-.02,en=C['home'][1],size=135,esz=36,maxw=800,shade=1.6,fout=.08)
    fr=tt(fr,t,C['before'][0],250,T3+.62,T4-.03,en=C['before'][1],size=150,esz=44,maxw=985,shade=1.6,fout=.06)
    fr=tt(fr,t,C['last'][0],300,T5+.12,TE+.02,en=C['last'][1],size=190,esz=48,maxw=940,shade=1.6)
    if .3<t<TE: fr=tag(fr,'شغل حقيقي من مواقعنا' if t<T2_ or t>=T5 else 'الصورة معدّلة',1800 if t>T3+.4 else 1888,30,.75)
    fr=end(fr,t,TE);return finish(fr,n,.24)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,drone
    m=A.Mix(TT);Z=A.hz;SR=A.SR;m.add(taiko(44,2.),0,-4,0,'hall',-5);k=A.T(T1);m.add(A.norm(A.lp(A.nz(k),500)*(.6+.4*np.sin(2*np.pi*.7*k))),0,-24)
    for q in('D3','A3'): m.add(strings(Z(q),T2_,.3,.4,1600),0,-14,0,'hall',-5)
    m.add(A.whoosh(.6,900,.6),T1,-8);m.add(taiko(50,1.6),T1+.5,-5,0,'hall',-6);m.add(A.click(1800,120),T1+.72,-9);m.add(A.zap(.9),T2_-.25,-10,0,'hall',-6)
    k=A.T(1.);m.add(A.norm(np.sin(2*np.pi*np.cumsum(300+700*(k)**2)/SR)*np.sin(np.pi*k)**.6),T2_-.25,-19,0,'hall',-6)
    for i in range(18): m.add(A.click(1400+90*i,260),T2_-.2+i*.05,-19,(-1)**i*.4,'hall',-7)
    k=A.T(1.2);m.add(A.norm(A.bp(A.nz(k),160,900)*np.sin(np.pi*k/1.2)**.7),T2_+.55,-9);m.add(taiko(42,2.2),T2_+1.6,-3,0,'hall',-5)
    for i,q in enumerate(('D4','F4','A4','D5','F5','A5','D6')): m.add(A.piano(Z(q),2.2,1,i),T2_+.5+i*.17,-11,(-1)**i*.3,'hall',-4)
    for a,b,ch in((T2_,T3+.1,('Bb2','F3','D4','F4')),(T3,T5+.1,('C3','G3','E4','G4','C5')),(T5,TE+.1,('A2','E3','Cs4','A4')),(TE,TT,('D2','D3','A3','Fs4','D5'))):
        for q in ch: m.add(strings(Z(q),b-a,.2,.5),a,-11.5,0,'hall',-5)
    m.add(revcym(.8),T3-.2,-12);m.add(A.whoosh(.6,1300,.6),T3,-9);m.add(taiko(40,2.6),T3+.6,0,0,'hall',-4);m.add(crash(),T3+.6,-18);m.add(subdrop(1.4),T3+.6,-11);m.add(choir([Z('C4'),Z('E4'),Z('G4')],T5-T3,.4,.6),T3+.4,-13,0,'hall',-4);m.add(brass(Z('C3'),1.6,1400),T3+.6,-12,0,'hall',-6)
    for i,q in enumerate(('G5','E5','C6','G5','A5','Cs6','E5','A5','D6')): m.add(A.piano(Z(q),2.4,1,i),T3+.8+i*.42,-10,(-1)**i*.25,'hall',-4)
    m.add(taiko(46,2.),T5,-3,0,'hall',-5);m.add(taiko(44,2.),TE,-5,0,'hall',-5);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.1,1,1.4,2.0,2.6,3.2,3.9,4.6,5.2,6.2,8])
