"""LIST reel: a whole checklist on one fast loop, every line shown with its own real shot. Made to be saved and watched twice.
Use:  REEL_DIR=/work python3 checklist.py plan.json sheet   then   ... all
6 to 10 items, 5 words each at most. The end melts into the start, so there is no closing card: say "link in bio" in the caption."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
KS=[d['ar'] for d in C['items']];NI=len(KS);B=C.get('seconds_each',.76);TT=B*NI+1.0;DY=min(132,1080//NI);Y0=468
S=[Shot(d,B+.1) for d in C['items']]
def back(i,v): return S[i].at(v/B,v)
yy=np.arange(H)[:,None,None]/H;SH_=np.clip(np.minimum(yy/.03,1),0,1)*(.60-.10*np.clip((yy-.80)/.1,0,1));SH_=(1-np.where(yy<.80,.53,.53-.30*np.clip((yy-.80)/.08,0,1))).astype(np.float32)
def rt(fr,key,sz,mx,x1,y,col,al=1.):                                         # right aligned Arabic
    R=_ar(key,sz,mx,col,col,1. if col[0]>99 else 0.);wv=width(key,sz,mx);put(fr,R,x1-wv/2,y,al)
def frame(n):
    t=n/FPS;i=min(NI-1,int(t/B));v=t-i*B
    fr=back(i,v) if t<B*NI else back(NI-1,v)
    if t>TT-.30: q=float(ease((t-TT+.30)/.30));fr=cv2.addWeighted(fr,1-q,back(0,0.),q,0)       # the end melts into the start
    fr=blurmove(fr,max(0,.09-v)*800);fr=(fr*SH_).astype(np.uint8);fr=flash(fr,.16*math.exp(-v*16) if t<B*NI else 0)
    out=float(ease((t-TT+.30)/.30)) if t>TT-.30 else 0.
    for j,k in enumerate(KS):
        y=Y0+j*DY;act=1. if (j==i and t<B*NI) else 0.;p=(1. if j==0 else float(eo(np.clip(v/.16,0,1),3))) if act else 0.;done=t>=j*B+.10
        if act: rr(fr_:=np.zeros((DY,W,3),np.uint8),40+(1-p)*200,5,W-40,DY-6,26,(255,255,255));m=fr_[...,:1]/255.*.92*p;r=fr[y-72:y-72+DY];r[:]=(r*(1-m)+np.float32(GOLD)*m).clip(0,255).astype(np.uint8)
        col=(22,20,18) if p>.5 else (250,250,250);sz=70+6*p
        rt(fr,k,sz,770,W-168,y+4,col,1. if (done or act) else .62)
        bx,by=W-104,y-19;c_=(22,20,18) if p>.5 else (235,235,235);cv2.rectangle(fr,(bx-26,by-26),(bx+26,by+26),c_,5,cv2.LINE_AA)
        u=np.clip((t-j*B-.12)/.14,0,1)*(1-out)
        if u>0:
            P=np.float32([(bx-22,by-4),(bx-4,by+18),(bx+36,by-38)]);g_=(40,150,20) if p>.5 else (90,225,110);a=min(1,u*2.2);cv2.line(fr,tuple(map(int,P[0])),tuple(map(int,P[0]+(P[1]-P[0])*a)),g_,12,cv2.LINE_AA)
            if u>.45: a=(u-.45)/.55;cv2.line(fr,tuple(map(int,P[1])),tuple(map(int,P[1]+(P[2]-P[1])*a)),g_,12,cv2.LINE_AA)
        put(fr,_en(str(j+1),40,800,0.,c_,0.),92,y,.85)
    ks=_ar(C['hook'][0],90,1000,WHITE,GOLD,1.4);put(fr,ks,W/2,258);put(fr,_en(C['hook'][1],36,600,2.,WHITE,1.2),W/2,330)
    z=1+.05*max(0,math.sin(t*2*math.pi/TT*5));L=_ar(C['save'][0],84*z,900,WHITE,GOLD,1.4);put(fr,L,W/2,1610);put(fr,_en(C['save'][1],34,600,2.,WHITE,1.2),W/2,1676)
    return finish(fr,n,.10)
def score(out):
    import sound as A;from sound import strings,taiko
    m=A.Mix(TT);Z=A.hz;b=B/2
    A.khaleeji(m,0,TT-.02,b,-12,2)
    seq=['D3','A3','F3','A3','G3','Bb3','F3','A3','E3','G3','D3','A3','Bb2','F3','C3','E3','D3','A3','F3','A3','D4','A3','F3']
    for i in range(int(TT/b)):
        if i<len(seq): m.add(A.oud(Z(seq[i]),1.2,1,i),i*b,-9,(-1)**i*.15,'room',-8);m.add(A.bass(Z(['D2','D2','Bb1','C2'][i//4%4]),b*.9),i*b,-15)
    for i in range(NI): m.add(A.marker(.16),i*B+.12,-17,.2,'room',-12);m.add(A.pop(520+30*i),i*B,-13);m.add(A.whoosh(.2,1500,.4),max(0,i*B-.06),-20)
    A.master(m,out,-14.,tail=.02)
if __name__=='__main__': run(name,TT,frame,score,[0,.3]+[B*i+.4 for i in range(1,NI)]+[TT-.5,TT-.1])
