"""VISITS reel: one building photographed on four different days, lined up exactly, so it grows block by block. All real. The strongest format in the kit.
Use:  REEL_DIR=/work python3 visits.py plan.json sheet   then   ... all
"visits": 4 photos of the SAME building, oldest first. The first three need "points" (8 or more spots, best are window corners of the front walls) and "same_points_in_last" (the same spots in the last photo), in photo pixels. It prints the fit: "worst" should stay under 12.
"front": [x,y,height] the straight view in the last photo. "path": four such views, one per visit, moving slowly along the building. Keep signs of other companies and car plates outside.
Check first that it really is one building: same windows, same neighbours, same sign."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
U=1.7;V=C['visits'];assert len(V)==4,'four photos of the same building'
A_=look(photo(V[3]['photo'],up=U),1.16,1.05,.03,0,V[3].get('light',1.02),.06);h,w=A_.shape[:2]
def lay(i,src,dst,ex):
    B=photo(i,up=1.);Hm,q=cv2.findHomography(np.float32(src),np.float32(dst)*U,cv2.RANSAC,16*U);e=np.abs(cv2.perspectiveTransform(np.float32(src)[None],Hm)[0]-np.float32(dst)*U).max(1)/U;print(i,'fit',int(q.sum()),'/',len(src),'worst',round(float(e.max()),1))
    P=700;X=cv2.warpPerspective(cv2.copyMakeBorder(B,P,0,P,P,cv2.BORDER_REFLECT_101),Hm@np.float64([[1,0,-P],[0,1,-P],[0,0,1]]),(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE);sk=B[:40].mean((0,1));M=cv2.warpPerspective(cv2.copyMakeBorder(np.full(B.shape[:2],255,np.uint8),0,P,P,P,cv2.BORDER_REPLICATE),Hm@np.float64([[1,0,-P],[0,1,0],[0,0,1]]),(w,h));yy=np.arange(h)[:,None];top=np.argmax(M>0,0)[None];m=np.clip((yy-top-4)/(60*U),0,1)*(M.max(0)[None]>0);m=cv2.GaussianBlur(m.astype(np.float32),(0,0),6)[...,None];X=(X*m+sk*(1-m)).astype(np.uint8);return look(X,1.16,1.03,.02,0,ex,.05)
ST=[lay(d['photo'],d['points'],d['same_points_in_last'],d.get('light',1.03)) for d in V[:3]]+[A_]
r=np.random.default_rng(4);CW,CH=38,19;gy,gx=np.mgrid[0:int(h/U)+1,0:int(w/U)+1];ry=gy//CH;cxx=(gx+(ry%2)*CW//2)//CW;J=r.random((int(h/U)//CH+3,int(w/U)//CW+4)).astype(np.float32);UPT=(1-gy/(h/U)).astype(np.float32)*.80+J[ry,cxx]*.20;DNT=(gy/(h/U)).astype(np.float32)*.80+J[ry,cxx]*.20
T=[1.35,3.5,5.75,8.0];TRp=10.5;TF=12.0;TE=14.1;TT=TE+2.3;GD=1.0
_f=C['front'];_p=C['path'];VK=[(0,_f),(1.2,[_f[0],_f[1]-25,_f[2]*.9]),(1.36,_p[0]),(3.6,_p[1]),(5.8,_p[2]),(8.,_p[3]),(10.4,[_p[3][0]+90,_p[3][1]+15,_p[3][2]+25]),(10.9,_f),(17,[_f[0],_f[1]-25,_f[2]*.92])]
def view(t):
    i=max(0,min(len(VK)-2,int(np.searchsorted([k[0] for k in VK],t,side='right')-1)));a,b=VK[i],VK[i+1];u=float(np.clip((t-a[0])/(b[0]-a[0]),0,1));u=float(ease(u)) if b[0]-a[0]<.6 and a[0]>0 else u;return [p+(q-p)*u for p,q in zip(a[1],b[1])]
def crop(im,v,u=U,fl=1):
    cx,cy,hh=v;k=H/(hh*u);return cv2.warpAffine(im,np.float32([[k,0,W/2-cx*u*k],[0,k,H/2-cy*u*k]]),(W,H),flags=fl,borderMode=cv2.BORDER_REFLECT_101)
def grow(a,b,v,f,down):
    q=(cv2.warpAffine if 0 else crop)(DNT if down else UPT,v,1.,0);d=f*1.12-q;m=(d>0);o=a.copy();o[m]=b[m];e=np.clip(1-d/.10,0,1)*m;e=cv2.resize(cv2.GaussianBlur(cv2.resize(e.astype(np.float32),(W//4,H//4)),(0,0),2),(W,H));return cv2.add(o,cv2.merge([cv2.convertScaleAbs(e,alpha=c) for c in(40,120,190)]))
def frame(n):
    t=n/FPS;fl=0;v=view(t)
    if t<T[0]:
        j=min(3,int(t/.30));fr=crop(ST[j],v);k=(t-j*.3)/.12
        if j and k<1: fr=grow(crop(ST[j-1],v),fr,v,float(ease(np.clip(k,0,1))),False)
        if t>1.2: fr=blurmove(fr,(t-1.2)*2600,0)
    elif t<TRp:
        j=max(i for i in range(4) if t>=T[i]);q=t-T[j];fr=crop(ST[j],v)
        if j and q<GD: fr=grow(crop(ST[j-1],v),fr,v,float(ease(np.clip(q/GD,0,1))),j==3)
        if j==0 and q<.12: fr=blurmove(fr,(.12-q)*2600,0)
        fl=.22*math.exp(-abs(q-GD)*12) if j and q>GD else 0
        c0=(W//2,1675)                                                         # four dots: which visit this is
        for i in range(4):
            c=(W//2+int((1.5-i)*78),1675);cv2.circle(fr,c,21,(20,18,16),-1,cv2.LINE_AA);cv2.circle(fr,c,20 if i==j else 12,GOLD if i<=j else (160,160,160),-1 if i<=j else 3,cv2.LINE_AA)
    else:
        q=(t-TRp-.25)/.34;j=int(np.clip(math.floor(q),0,2));k=float(np.clip(q-j,0,1)) if q>0 else 0.
        a=crop(ST[j],v);fr=grow(a,crop(ST[j+1],v),v,float(ease(np.clip(k/.75,0,1))),j==2) if k>0 else a
        if t>TRp+.25+1.02: fl=.35*math.exp(-(t-TRp-1.27)*7)
        if t<TRp+.1: fr=cv2.addWeighted(crop(ST[3],v),1-(t-TRp)/.1,fr,(t-TRp)/.1,0)
    fr=glow(fr,222,.18);fr=dust(fr,t,.3);fr=jolt(fr,shake(t,[T[1]+GD,T[2]+GD,T[3]+GD,TRp+1.27],8,11));fr=flash(fr,fl)
    fr=tt(fr,t,C['hook'][0],250,-.45,T[0]-.02,en=C['hook'][1],size=180,esz=48,maxw=960,shade=1.8,fout=.06)
    for i in range(4): fr=tt(fr,t,V[i]['name'][0],250,T[i]+(.10 if not i else .05),(T+[TRp])[i+1]-.02,en=V[i]['name'][1],size=170,esz=46,maxw=940,shade=1.8,fout=.05)
    fr=tt(fr,t,C['grow'][0],250,TRp+.03,TF-.02,en=C['grow'][1],size=200,esz=50,maxw=940,shade=1.8,fout=.06)
    fr=tt(fr,t,C['last'][0],250,TF+.05,TE+.02,en=C['last'][1],size=200,esz=50,maxw=940,shade=1.8)
    if .3<t<TE: fr=tag(fr,'شغل حقيقي من مواقعنا',1830,30,.85)
    fr=end(fr,t,TE);return finish(fr,n,.22)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz;R=np.random.default_rng(2)
    for i in range(4): m.add(taiko(46+6*i,1.4),i*.3,-3,0,'hall',-6)
    m.add(A.whoosh(.6,1300,.6),T[0]-.35,-7,.2);ost(m,T[0],TF-.05,.25,['D3','A3','D4','A3','F3','A3','E4','A3'],-15,4)
    for j in(1,2,3):
        for i in range(22): m.add(A.click(500+260*R.random(),60),T[j]+GD*(i/22.),-15+3*(i/22.),float(R.uniform(-.6,.6)),'room',-12)   # blocks landing
        b=T[j]+GD;m.add(revcym(.7),b-.7,-13);m.add(taiko(40,2.4),b,0,0,'hall',-4);m.add(crash(),b,-19);m.add(subdrop(1.2),b,-11);[m.add(brass(Z(q),1.2),b,-15+j,0,'hall',-5) for q in(('D3','A3','D4'),('Bb2','F3','D4'),('C3','G3','E4'))[j-1]];[m.add(A.piano(Z(q),1.8,1,i),b+.05+i*.09,-10,(-1)**i*.3,'hall',-4) for i,q in enumerate((('D5','F5','A5'),('D5','F5','Bb5'),('E5','G5','C6'))[j-1])]
    m.add(taiko(50,1.8),T[0],-2,0,'hall',-6)
    for i in range(3): m.add(taiko(48+5*i,1.2),TRp+.25+.34*i,-2,0,'hall',-7);m.add(A.whoosh(.35,1600,.5),TRp+.2+.34*i,-10,(-1)**i*.4)
    x=TRp+1.27;m.add(taiko(38,2.8),x,1,0,'hall',-3);m.add(crash(),x,-16);m.add(subdrop(1.5),x,-9);m.add(choir([Z('D4'),Z('Fs4'),Z('A4')],2.4,.05,.9),x,-10,0,'hall',-4);[m.add(brass(Z(q),1.8),x,-12,0,'hall',-5) for q in('D3','A3','D4','Fs4')]
    for a,b,ch in((T[0],T[1]+GD,('D2','D3','A3')),(T[1]+GD,T[2]+GD,('Bb2','F3','D4')),(T[2]+GD,T[3]+GD,('F2','C3','A3','F4')),(T[3]+GD,TRp+.1,('C3','G3','E4','G4')),(TRp,x,('A2','E3','Cs4')),(x,TT,('D2','D3','A3','Fs4','D5'))):
        for q in ch: m.add(strings(Z(q),b-a,.1,.5),a,-12,0,'hall',-5)
    y=T[0];i=0
    while y<TRp: m.add(taiko(54 if i%2==0 else 68,1.),y,-9 if i%2==0 else -13,(-1)**i*.2,'hall',-7);y+=.5;i+=1
    m.add(taiko(44,2.),TE,-6,0,'hall',-5);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.1,.65,1.15,2.2,3.9,5.2,6.3,7.2,8.5,9.6,11.2,13])
