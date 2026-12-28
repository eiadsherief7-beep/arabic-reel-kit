"""DIFFERENCES reel: one real photo twice, three things changed in the lower one, seven seconds to find them.
Use:  REEL_DIR=/work python3 differences.py plan.json sheet   then   ... all
"view": [left, top, width] of the part to show, in photo pixels. Its height is width * 0.73.
"changes": three boxes [x0,y0,x1,y1] in photo pixels. Without "copy_from" the thing is painted away (good on a plain wall). With "copy_from":[dx,dy] a clean piece next to it is copied over it.
Look at the still at full size: nobody may see a smudge. Never remove something about safety."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
U=2.;A0=photo(C['photo'],up=U);LK=look(A0,1.12,1.02,.02,0,1.02,.05);B0=LK.copy()
def wipe(b,x0,y0,x1,y1,pad=5,poly=None):
    m=np.zeros(b.shape[:2],np.uint8)
    if poly is not None: cv2.fillPoly(m,[np.int32(np.float32(poly)*U)],255)
    else: cv2.rectangle(m,(int(x0*U),int(y0*U)),(int(x1*U),int(y1*U)),255,-1)
    X0,Y0,X1,Y1=[int(v*U) for v in(x0-60,y0-60,x1+60,y1+60)];s=.5;c=cv2.resize(b[Y0:Y1,X0:X1],None,fx=s,fy=s,interpolation=3);mm=cv2.resize(m[Y0:Y1,X0:X1],(c.shape[1],c.shape[0]),interpolation=0);c=cv2.inpaint(c,cv2.dilate(mm,np.ones((5,5),np.uint8)),7,cv2.INPAINT_TELEA);c=cv2.resize(c,(X1-X0,Y1-Y0),interpolation=2);g=np.random.default_rng(1).normal(0,2.2,c.shape[:2])[...,None];a=cv2.GaussianBlur(cv2.dilate(m[Y0:Y1,X0:X1],np.ones((9,9),np.uint8)),(0,0),2.5)[...,None]/255.;b[Y0:Y1,X0:X1]=np.clip(b[Y0:Y1,X0:X1]*(1-a)+(c+g)*a,0,255).astype(np.uint8);return b
def cp(b,x0,y0,x1,y1,dx,dy,f=3.):
    X0,Y0,X1,Y1=[int(v*U) for v in(x0,y0,x1,y1)];p=b[Y0+int(dy*U):Y1+int(dy*U),X0+int(dx*U):X1+int(dx*U)].copy().astype(np.float32);m=np.zeros(p.shape[:2],np.float32);q=int(f*1.5);m[q:-q,q:-q]=1;m=cv2.GaussianBlur(m,(0,0),f)[...,None];b[Y0:Y1,X0:X1]=(b[Y0:Y1,X0:X1]*(1-m)+p*m).astype(np.uint8);return b
DF=[]
for d in C['changes']:
    x0,y0,x1,y1=d['box'];B0=cp(B0,x0,y0,x1,y1,*d['copy_from'],2.2) if 'copy_from' in d else wipe(B0,x0,y0,x1,y1);DF.append(((x0+x1)/2,(y0+y1)/2,max(x1-x0,y1-y0)*.62))
assert len(DF)==3,'exactly 3 changes'
X0,Y0,VW=C['view'];HH=790;VH=VW*HH/1080
def view(im,z=1.,dx=0,dy=0):
    k=1080/(VW/z*U);cx,cy=X0+VW/2+dx,Y0+VH/2+dy;return cv2.warpAffine(im,np.float32([[k,0,540-cx*U*k],[0,k,HH/2-cy*U*k]]),(1080,HH),flags=1),lambda p:((p[0]-cx)*U*k+540,(p[1]-cy)*U*k+HH/2)
RP=Shot(C['real'],3.5)
T1,T2_=1.4,8.4;TR=[8.4,9.25,10.1];T4=11.1;TE=13.0;TT=TE+2.3;YT,YB=232,1052
def frame(n):
    t=n/FPS;fl=0
    if t<T4:
        fr=np.full((H,W,3),(18,15,14),np.uint8);z=1.+.0*t;a,p=view(LK,z);b,_=view(B0,z)
        if t<.5: k=1-float(eo(np.clip(t/.42,0,1)));a=np.roll(a,int(-900*k),1);b=np.roll(b,int(900*k),1)
        for im,y in((a,YT),(b,YB)): fr[y:y+HH]=im
        if t>=T2_:
            for i,q in enumerate(DF):
                v=t-TR[i]
                if v<0: continue
                c=p(q);R=q[2]*1080/VW*1.25;s=1+1.2*math.exp(-v*12)
                for y in(YT,YB): o=(int(c[0]),int(c[1]+y));cv2.ellipse(fr,o,(int(R*s),int(R*s)),-90,0,360*min(1,v/.25),(20,18,18),16,cv2.LINE_AA);cv2.ellipse(fr,o,(int(R*s),int(R*s)),-90,0,360*min(1,v/.25),GOLD,9,cv2.LINE_AA)
                put(fr,_en(str(i+1),int(84*s),800,0.,GOLD,1.4),int(c[0]+R*1.45),int(c[1]+YB-R*.45),min(1,v/.1));fl=max(fl,.18*math.exp(-v*14))
        cv2.rectangle(fr,(0,YT+HH),(W,YB),(18,15,14),-1);cv2.rectangle(fr,(0,YT+HH+12),(W,YT+HH+18),(70,66,62),-1)
        if T1<=t<T2_:                                                          # the time, along the line in the middle
            q=(T2_-t)/7.;col=GOLD if q>.3 else RED;cv2.rectangle(fr,(int(W-W*q),YT+HH+8),(W,YT+HH+22),col,-1);c=(104,YT+HH+15);cv2.circle(fr,c,74,(18,15,14),-1,cv2.LINE_AA);cv2.circle(fr,c,74,col,7,cv2.LINE_AA);k=T2_-t;put(fr,_en(str(int(math.ceil(k))),int(88*(1+.22*math.exp(-(1-(k%1 or 1))*9))),700,0.,WHITE,.8),c[0],c[1]+31,1.)
        cv2.rectangle(fr,(0,YB+HH),(W,H),(18,15,14),-1);cv2.rectangle(fr,(0,0),(W,YT),(18,15,14),-1)
    else: v=t-T4;fr=RP.at(v/(TT-T4),v);fl=.3*math.exp(-v*9)
    fr=glow(fr,235,.14);fr=jolt(fr,shake(t,[.4]+TR+[T4],7,12));fr=flash(fr,fl)
    fr=tt(fr,t,C['hook'][0],128,-.45,T1+1.2,en=C['hook'][1],size=128,esz=36,maxw=985,shade=.5,fout=.1)
    fr=tt(fr,t,C['go'][0],128,T1+1.25,T2_-.03,en=C['go'][1],size=128,esz=36,maxw=985,shade=.5,fout=.06)
    fr=tt(fr,t,C['all'][0],128,T2_+.03,T4-.03,en=C['all'][1],size=128,esz=36,maxw=985,shade=.5,fout=.06)
    fr=tt(fr,t,C['last'][0],310,T4+.1,TE+.02,en=C['last'][1],size=150,esz=42,maxw=1000,shade=1.9)
    if .3<t<TE: fr=tag(fr,'الصورة معدّلة' if t<T4 else 'شغل حقيقي من مواقعنا',1888 if t<T4 else 1790,26,.75)
    fr=end(fr,t,TE);return finish(fr,n,.12)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz;m.add(A.whoosh(.4,1200,.6),0,-8);m.add(taiko(46,2.),.4,-1,0,'hall',-5)
    for q in('D3','F3','A3'): m.add(strings(Z(q),1.2,.02,.2,3000),.4,-13,0,'hall',-5)
    ost(m,.4,T2_-.02,.25,['D3','A3','F3','A3','E3','A3','F3','A3'],-15,4)
    for i in range(7):
        a=T1+i;m.add(taiko(50+2*i,1.4),a,-6+.5*i,0,'hall',-6)
        for j in((0,.5) if i<5 else (0,.25,.5,.75)): m.add(A.click(1700 if j==0 else 1300,150),a+j,-9,0,'hall',-8)
    m.add(strings(Z('A4'),2.4,1.8,.1,2600),T2_-2.4,-17,0,'hall',-5);m.add(revcym(.8),T2_-.8,-13)
    for i,a in enumerate(TR): m.add(taiko(48+3*i,1.8),a,-1,0,'hall',-5);m.add(A.piano(Z(('D5','Fs5','A5')[i]),2.4,1,i),a,-6,0,'hall',-4);m.add(A.piano(Z(('A5','D6','Fs6')[i]),2.4,1,i),a+.09,-9,0,'hall',-4);m.add(brass(Z(('D3','Fs3','A3')[i]),.7,1700),a,-11,0,'hall',-6);[m.add(strings(Z(q),.85,.02,.2,3000),a,-13,0,'hall',-6) for q in(('D3','A3','D4'),('D3','A3','Fs4'),('G3','B3','D4'))[i]]
    m.add(taiko(44,2.2),T4,-2,0,'hall',-5);m.add(crash(),T4,-20)
    for a,b,ch in((T4,TE+.1,('A2','E3','Cs4','A4')),(TE,TT,('D2','D3','A3','Fs4','D5'))):
        for q in ch: m.add(strings(Z(q),b-a,.12,.7),a,-11.5,0,'hall',-5)
    for i,q in enumerate(('E5','A5','Cs6','B5','A5','Fs5','A5','D6')): m.add(A.piano(Z(q),2.4,1,i),T4+.15+i*.42,-10,(-1)**i*.25,'hall',-4)
    m.add(taiko(44,2.),TE,-5,0,'hall',-5);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.1,.8,4,8.7,9.5,10.9,12])
