"""COMMENT reel: what people say about contractors, then the comment is smashed by the real work.
Use:  REEL_DIR=/work python3 comment.py plan.json sheet   then   ... all
Use a thing people really say in general. Never make up a comment from a named person. 3 or 4 groups, 2 shots each."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
cv2.setRNGSeed(5);rg=np.random.default_rng(5);HIT=2.0;SH=[(HIT,Shot(C['smash']['shot'],1.1))];TX=[(C['smash']['ar'],HIT+.12,2.97,C['smash']['en'])];x=3.0
for g in C['groups']:
    TX.append((g['ar'],x+.03,x+1.47,g['en']))
    for q in g['shots']: SH.append((x,Shot(q,1.6/len(g['shots']))));x+=1.5/len(g['shots'])
TL_=x;SH.append((x,Shot(C['last']['shot'],3.2)));TE=x+2.3;TT=TE+2.3;TX.append((C['last']['ar'],x+.15,TE+.02,C['last']['en']));CU=[a for a,_ in SH]
def shot(s,v,d): return s.at(v/d,v)
# the comment, as one flat picture
CW,CH=1000,430;CX,CY=W/2,980
def card(t):
    im=np.zeros((CH,CW,3),np.uint8);rr(im,0,0,CW-1,CH-1,54,(66,58,54));a=im[...,0]>0
    cv2.circle(im,(CW-104,112),58,(92,84,80),-1,cv2.LINE_AA);cv2.circle(im,(CW-104,96),21,(160,152,148),-1,cv2.LINE_AA);cv2.ellipse(im,(CW-104,152),(38,28),0,180,360,(160,152,148),-1,cv2.LINE_AA)
    rr(im,CW-430,84,CW-186,112,14,(118,110,106));rr(im,CW-300,128,CW-186,148,10,(84,78,75))
    L=_ar(C['comment'],80,880,(248,248,248),(248,248,248),0.);wv=width(C['comment'],80,880);put(im,L,CW-58-wv/2,274)
    put(im,_en('Reply',36,600,.6,(170,164,160),0.),CW-104,372);h=np.array([[70,352],[52,334],[52,322],[62,314],[70,322],[78,314],[88,322],[88,334]],np.int32);cv2.polylines(im,[h],True,(170,164,160),4,cv2.LINE_AA)
    return im,a.astype(np.uint8)*255
CI,CA=card(0)
P0=[(0,0),(CW-1,0),(0,CH-1),(CW-1,CH-1)]+[(int(x),int(y)) for x in np.linspace(0,CW-1,9)[1:-1] for y in(0,CH-1)]+[(int(rg.uniform(20,CW-20)),int(rg.uniform(20,CH-20))) for _ in range(46)]+[(int(CW*.55+r*math.cos(a)),int(CH*.5+r*.6*math.sin(a))) for r in(30,75,140) for a in np.linspace(0,6.28,9)[:-1]]
sd=cv2.Subdiv2D((0,0,CW,CH));[sd.insert((float(x),float(y))) for x,y in P0]
TR=[np.float32(q).reshape(3,2) for q in sd.getTriangleList()];TR=[q for q in TR if q.min()>=0 and q[:,0].max()<CW and q[:,1].max()<CH]
FR_=[]
for q in TR:
    c=q.mean(0);d=c-np.float32([CW*.55,CH*.5]);r=np.hypot(*d)+30;FR_.append((q,c,d/r*rg.uniform(500,1500)*(260/(r+160))+np.float32([rg.normal(0,120),rg.normal(-120,160)]),rg.uniform(-9,9),rg.uniform(.6,2.6)))
FR_.sort(key=lambda f:f[4])
def shards(fr,v):
    for q,c,vel,w,zv in FR_:
        z=1+zv*v*1.5;p=c+vel*v*1.15+np.float32([0,900*v*v]);a=w*v;R=np.float32([[math.cos(a),-math.sin(a)],[math.sin(a)*math.cos(a*1.7),math.cos(a)]])*z;Q=(q-c)@R.T+(p-np.float32([CW/2,CH/2]))*(1+.5*zv*v)+np.float32([CX,CY])
        x0,y0=np.floor(Q.min(0)).astype(int)-2;x1,y1=np.ceil(Q.max(0)).astype(int)+3
        if x1<=0 or y1<=0 or x0>=W or y0>=H or x1-x0>1400: continue
        X0,Y0,X1,Y1=max(x0,0),max(y0,0),min(x1,W),min(y1,H);M=cv2.getAffineTransform(q,np.float32(Q-[X0,Y0]));sz=(X1-X0,Y1-Y0);im=cv2.warpAffine(CI,M,sz,flags=1,borderMode=cv2.BORDER_REPLICATE);m=np.zeros(sz[::-1],np.uint8);cv2.fillConvexPoly(m,np.int32((Q-[X0,Y0])*16),255,cv2.LINE_AA,4);m=(m.astype(np.float32)/255*max(0,1-v/1.0))[...,None];lt=1.+.8*abs(math.sin(a*2+c[0]));r=fr[Y0:Y1,X0:X1];r[:]=(r*(1-m)+np.clip(im*lt+18,0,255)*m).astype(np.uint8)
    return fr
BG0=cv2.GaussianBlur(cv2.resize(shot(SH[0][1],0,1.),(270,480)),(0,0),7);BG0=cv2.resize(BG0,(W,H),interpolation=2)
def frame(n):
    t=n/FPS;fl=0
    if t<HIT:
        fr=cv2.convertScaleAbs(BG0,alpha=.20+.03*math.sin(t*2));k=max(0,(t-HIT+.32)/.32);sh_=k*k*10;x0=int(CX-CW/2+sh_*math.sin(t*90));y0=int(CY-CH/2+6*math.sin(t*1.6)-22*k)
        z=1+.03*t/HIT-.04*k;im=cv2.resize(CI,None,fx=z,fy=z);a=cv2.resize(CA,(im.shape[1],im.shape[0]))[...,None]/255.;h_,w_=im.shape[:2];x0-=int((w_-CW)/2);y0-=int((h_-CH)/2);x1=max(x0,0);r=fr[y0:y0+h_,x1:min(x0+w_,W)];s_=slice(x1-x0,x1-x0+r.shape[1]);r[:]=(r*(1-a[:,s_])+im[:,s_]*a[:,s_]).astype(np.uint8)
        fr=cv2.convertScaleAbs(fr,alpha=1.12)
    else:
        j=max(i for i,c in enumerate(CU) if t>=c-1e-6);v=t-CU[j];d=(CU+[TE+.8])[j+1]-CU[j];fr=shot(SH[j][1],v,d);pz=.20*math.exp(-v*13)
        if pz>.004: M=cv2.getRotationMatrix2D((W/2,H/2),0,1+pz);fr=cv2.warpAffine(fr,M,(W,H))
        fr=blurmove(fr,max(0,.09-v)*900,j%2);fl=(.9 if j==0 else .28)*math.exp(-v*(9 if j==0 else 16))
        if t<HIT+1.: fr=shards(fr,(t-HIT)*.9)
    fr=glow(fr,205,.34);fr=dust(fr,t,.35);fr=jolt(fr,shake(t,[c for c in CU if c<TE],13,10));fr=flash(fr,fl)
    fr=tt(fr,t,C['hook'][0],470,-.45,HIT-.03,en=C['hook'][1],size=130,esz=40,maxw=1000,fout=.03,shade=1.4)
    for k,a,b,e in TX: fr=tt(fr,t,k,360,a,b,en=e,size=184,esz=46,maxw=960,shade=1.6,fout=.05)
    if HIT+.3<t<TE: fr=tag(fr,C.get('small','شغل حقيقي من مواقعنا'),1745,31,.7)
    fr=end(fr,t,TE);return finish(fr,n,.24)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz;SR=A.SR;m.add(drone(Z('D1'),HIT-.05),0,-19);m.add(A.notif(),.03,-10);m.add(A.pop(420),.02,-10)
    for i,x in enumerate((.5,.9,1.3)): m.add(taiko(44,1.),x,-15+2*i,0,'hall',-6)
    m.add(revcym(.7),HIT-.72,-10);k=A.T(.5);g=A.norm(sum(np.sin(2*np.pi*f*k+i)*np.exp(-k*q) for i,(f,q) in enumerate(((2150,14),(3270,18),(4710,22),(6200,26))))+A.hp(A.nz(k),3000)*np.exp(-k*16)*.9)
    m.add(g,HIT,-7,.1,'room',-9);m.add(np.roll(g,900)*.8,HIT+.05,-12,-.3,'room',-9);m.add(taiko(44,2.4),HIT,-1,0,'hall',-5);m.add(A.boom(38,2.6),HIT,-4);m.add(crash(),HIT,-16);m.add(subdrop(1.5),HIT,-12)
    ost(m,3.0,TL_-.02,.25,['D3','F3','A3','D4','C4','A3','F3','A3'],-14,4)
    for i in range(int((TL_-3)/.25)):
        x=3.0+i*.25
        if x<TL_-.02: m.add(taiko(50 if i%3==0 else 68,1.),x,-6 if i%3==0 else -13,(-1)**i*.2,'hall',-7)
    for i,c in enumerate(CU[1:]):
        m.add(taiko(46,1.8),c,-3,0,'hall',-6);m.add(A.whoosh(.22,1500,.6),c-.12,-13,(-1)**i*.3)
        if i in(0,1): k=A.T(.6);m.add(A.norm(sum(np.sin(2*np.pi*f*k)*np.exp(-k*q) for f,q in((880,7),(1510,9),(3300,15)))),c,-15,.2,'hall',-6)
    CH=(('D2','D3','F3','A3','D4'),('Bb1','Bb2','F3','D4'),('F2','C3','A3','F4'),('C2','C3','G3','E4','C5'));G=[(3.0+1.5*i,4.5+1.5*i,CH[i%4]) for i in range(len(C['groups']))]
    for a,b,ch in [(HIT,3.0,('D2','D3','A3'))]+G+[(TL_,TE,('D2','A2','F3','D4','A4')),(TE,TT,('D2','D3','A3','Fs4','D5'))]:
        for q in ch: m.add(strings(Z(q),b-a+(.03 if a<TE else 0),.05,.15 if a<TE else .9,3400),a,-12,0,'hall',-7)
        if 3<=a<TE: m.add(brass(Z(ch[1]),b-a,1500),a,-13,0,'hall',-7)
    m.add(choir([Z('D4'),Z('F4'),Z('A4')],TE-TL_,.2,.4),TL_,-13,0,'hall',-5);m.add(crash(),TL_,-19);m.add(A.boom(39,2.),TL_,-6);m.add(taiko(46,2.),TE,-5,0,'hall',-5)
    A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[0,1.5,2.05,2.2,2.6]+[a+.3 for a in CU[1:]]+[TE+1.8])
