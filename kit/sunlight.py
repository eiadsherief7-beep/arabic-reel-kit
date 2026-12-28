"""SUNLIGHT reel: four quiet pictures of the site. In each one the sun comes in and draws its lines on the wall. Soft piano, few words.
Use:  REEL_DIR=/work python3 sunlight.py plan.json sheet   then   ... all
Pick photos with clear sun and shadow: stripes through a roof, light on a floor, a doorway. "sun": [low, high] brightness where the sunny part starts (0 to 255). Indoor white walls 165 to 215, darker halls 95 to 165.
Good between two loud reels. People save it. Keep each line under five words."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
import copy
def two(d,am=(.66,.58,.52)):                                 # the real picture, and the same picture before the sun reaches it
    a=Shot(d,4.);im=a.im;lo,hi=d.get('sun',[165,215]);L=cv2.cvtColor(im,6).astype(np.float32);bl=im[...,0].astype(np.float32)-im[...,2]
    m=np.clip((L-lo)/(hi-lo),0,1);m=m*m*(3-2*m)*np.clip((26-bl)/20,0,1);m=cv2.GaussianBlur(m,(0,0),1.6);s=copy.copy(a);k=1-m[...,None]*(1-np.float32(am));s.im=np.clip(im*k*np.float32([.80,.74,.70]),0,255).astype(np.uint8)
    g=copy.copy(a);g.im=np.clip(im*np.float32([.95,1.0,1.03]),0,255).astype(np.uint8);return g,s
assert len(C['shots'])==4 and len(C['lines'])==4
PP=[two(d) for d in C['shots']]
yy,xx=np.mgrid[0:H//4,0:W//4].astype(np.float32)
T=[0,3.2,6.4,9.3];TR=11.0;TE=13.2;TT=TE+2.3
def frame(n):
    t=n/FPS;i=max(k for k in range(4) if t>=T[k]);v=t-T[i];nx=(T+[TE+2.3])[i+1]-T[i];g,s=PP[i];u=v/nx*1.1
    a,b=g.at(u,v),s.at(u,v);d=[(-1.,.55),(1.,.4),(-.5,-1.),(-1.,.5)][i];q=(xx/(W/4)-.5)*d[0]+(yy/(H/4)-.5)*d[1];q=(q-q.min())/(q.max()-q.min());f=float(ease(np.clip((v+(.5 if i==0 else .25))/1.7,0,1)))*1.45
    cl=1-.30*max(0,math.sin((v-1.5)*1.5)) if v>1.5 else 1.          # a thin cloud passes
    m=cv2.resize(np.clip((f-q)/.42,0,1),(W,H))*cl;fr=cv2.blendLinear(a,b,m,1-m)
    fr=glow(fr,212,.24);fr=dust(fr,t,.3)
    k=min(1,v/.28) if i else 1
    if k<1: p=PP[i-1][0].at((T[i]-T[i-1]+v)/(T[i]-T[i-1])*1.1,T[i]-T[i-1]+v);fr=cv2.addWeighted(fr,k,glow(p,212,.24),1-k,0)
    for j,l in enumerate(C['lines']): fr=tt(fr,t,l[0],300,T[j]+.2 if j else -.45,(T+[TE+.05])[j+1]-.03,en=l[1],size=175 if len(l[0])<20 else 150,esz=44,maxw=985,shade=1.6,fout=.15)
    if .3<t<TE: fr=tag(fr,'مراحل حقيقية من مشاريعنا',1810,30,.8)
    fr=end(fr,t,TE);return finish(fr,n,.22)
def score(out):
    import sound as A;from sound import strings,taiko,choir,subdrop
    m=A.Mix(TT);Z=A.hz;ch=[('D3','A3','D4','Fs4'),('B2','Fs3','B3','D4'),('G2','D3','B3','D4'),('A2','E3','A3','Cs4'),('D3','A3','D4','Fs4')];ch[4]=('G2','D3','G3','B3');tm=[0,3.2,6.4,9.3,TR,TE,TT];ch.append(('D3','A3','D4','Fs4'))
    for a,b,c in zip(tm,tm[1:],ch):
        for q in c: m.add(strings(Z(q),b-a+.5,.5,.35),a,-13,0,'hall',-3)
        for j,q in enumerate((c[0],c[1],c[2],c[3],c[2],c[1],c[2],c[3])):
            if a+j*.4<b-.05: m.add(A.piano(Z(q)*2,2.2,.8,j),a+j*.4,-9,(-1)**j*.25,'hall',-3)
        m.add(taiko(44,2.6),a,-10,0,'hall',-5)
    for x,q in((.2,'Fs5'),(1.4,'A5'),(2.4,'D6'),(3.5,'Cs6'),(4.8,'B5'),(6.6,'D6'),(7.6,'B5'),(8.5,'G5'),(9.5,'A5'),(10.3,'E5'),(TR+.3,'G5'),(TR+1.1,'B5'),(TE+.1,'D6'),(TE+.8,'Fs6')): m.add(A.piano(Z(q),3.,1,3),x,-5,.1,'hall',-2)
    m.add(choir([Z('D4'),Z('G4'),Z('B4')],2.,.4,.8),TR,-15,0,'hall',-3);m.add(subdrop(1.2),TR+1.1,-14)
    k=A.T(TT);m.add(A.norm(A.bp(A.nz(k),250,900)*(1+.5*np.sin(k*.9))),0,-36);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.05,.4,1,3.6,5,6.9,8.3,10.4,12.6,14.6])
