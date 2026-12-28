"""ZOOM reel: one endless zoom, through a door or window of each picture into the next one, and back to the first.
Use:  REEL_DIR=/work python3 zoom.py plan.json sheet   then   ... all
Each scene: photo, start = where the camera looks first (x,y in the photo's pixels), hole = the 4 corners of the door, window or bare wall the next picture sits in.
Pick upright holes at least 45 pixels wide and near the middle. Any wall, dark doorway, gate or window works."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
C=json.load(open(sys.argv.pop(1)));name=C["name"]
S=[]
for d in C['scenes']:
    im=photo(d['photo'],up=1.6);h,w=im.shape[0]/1.6,im.shape[1]/1.6;p=np.float32(d['hole']);bw=np.sort(p[:,0])[2]-np.sort(p[:,0])[1];bh=np.sort(p[:,1])[2]-np.sort(p[:,1])[1];h1=.97*min(bh,bw*16/9.)
    x0=(h-4)*9/32.+1;S.append(((look(im,1.13,1.07,.03,0,d.get('light',1.),.03),1.6),(float(np.clip(d['start'][0],x0,w-x0)),h/2),[tuple(map(float,q)) for q in p],h1,h-4,tuple(map(float,p.mean(0)))))
FH=[x[4] for x in S];N_=len(S);LG=[math.log(FH[i]/S[i][3]) for i in range(N_)];RATE=C.get('speed',1.06);TS=np.concatenate([[0],np.cumsum(LG)/RATE]);TE=float(TS[-1])+.25;TT=TE+2.5
def view(i,q):
    """view rectangle (cx,cy,h) of scene i, q = how many e-folds in"""
    c0,P_,h1=S[i][1],np.float32(S[i][2]),S[i][3];c1=np.float32(S[i][5]);h0=FH[i];h=h0*math.exp(-q);k=(h-h1)/(h0-h1);return c1[0]+(c0[0]-c1[0])*k,c1[1]+(c0[1]-c1[1])*k,h
def wp(i,v):
    (im,up)=S[i][0];cx,cy,h=v;s=H/h;M=np.float32([[s/up,0,W/2-cx*s],[0,s/up,H/2-cy*s]]);return cv2.warpAffine(im,M,(W,H),flags=cv2.INTER_LINEAR if s/up>.6 else cv2.INTER_AREA,borderMode=cv2.BORDER_REFLECT_101),s
def one(t):
    if t>=TS[-1]: q=min(.5,(t-TS[-1])*RATE*(1-min(.8,(t-TS[-1])*.35)));return wp(0,view(0,q))[0]
    i=int(np.searchsorted(TS,t,'right')-1);q=(t-TS[i])*RATE;v=view(i,q);A_,s=wp(i,v);j=(i+1)%N_
    # next picture: its first view sits exactly where this one's last view will be
    c1=view(i,LG[i]);n0=view(j,0);r=c1[2]/n0[2]                                # photo units of i per unit of j
    # current view expressed in j units
    vj=(n0[0]+(v[0]-c1[0])/r,n0[1]+(v[1]-c1[1])/r,v[2]/r);B_,_=wp(j,vj);p=(np.float32(S[i][2])-np.float32(v[:2]))*s+[W/2,H/2]
    m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.int32(np.clip(p,-9000,9000)*8)],255,cv2.LINE_AA,3);f=min(26,.8*s)
    x0,y0=np.maximum(p.min(0).astype(int)-60,0);x1,y1=np.minimum(p.max(0).astype(int)+60,(W,H))
    a=np.zeros((H,W),np.float32)
    if x1>x0 and y1>y0: a[y0:y1,x0:x1]=cv2.GaussianBlur(m[y0:y1,x0:x1],(0,0),max(.8,f*.5)).astype(np.float32)/255
    if p[:,0].min()<-40 and p[:,1].min()<-40 and p[:,0].max()>W+40 and p[:,1].max()>H+40: a[:]=1
    g=float(ease(np.clip((q/LG[i]-.10)/.28,0,1)));sh=.55+.45*float(ease(np.clip((q/LG[i]-.35)/.5,0,1)))   # it wakes up as we come closer
    e=cv2.GaussianBlur(cv2.resize(a,(W//8,H//8)),(0,0),7);lit=cv2.resize(e,(W,H))*(1-a)*.32*g
    out=A_.astype(np.float32)*(1-a[...,None]*g)+B_.astype(np.float32)*(sh*a*g)[...,None]+lit[...,None]*np.float32([150,190,215]);return np.clip(out,0,255).astype(np.uint8)
def frame(n):
    t=n/FPS;k=[one(max(0,t+d)) for d in(-.0045,0,.0045)];fr=np.uint8((k[0].astype(np.uint16)+k[1]+k[2])//3);fr=glow(fr,205,.25);h=C['hook'];o=C.get('second')
    fr=tt(fr,t,h[0],340,-.4,2.05,en=h[1],size=150,esz=44,maxw=985,fout=.2)
    if o: fr=tt(fr,t,o[0],340,2.2,4.3,en=o[1],size=140,esz=42,maxw=985,fout=.3)
    if 4.4<t<TE-.05: fr=tag(fr,C.get('tag','شغل حقيقي من مواقعنا'),1745,32,.75)
    e=C.get('end') or [];fr=end(fr,t,TE,*e);return finish(fr,n,.24)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,subdrop,revcym,crash,drone,ost
    m=A.Mix(TT);Z=A.hz;m.add(drone(Z('D1'),TT),0,-17);B=.25
    # endless rising tone
    k=A.T(TS[-1]+.3);o=0
    for j in range(6): f=55*2**(((k/6.+j)%6));w=np.exp(-((np.log2(f/55)-3)/1.25)**2);o=o+np.sin(2*np.pi*np.cumsum(f)/A.SR)*w
    m.add(A.norm(np.stack([o,o],1))*np.minimum(1,k/2)[:,None]*np.clip((k[-1]-k)*3,0,1)[:,None],0,-23,0,'hall',-9)
    CH=2*[('D2','A3','D4','F4'),('Bb2','F3','D4','F4'),('F2','C4','F4','A4'),('C3','G3','E4','G4'),('Bb2','F3','D4','Bb4'),('G2','D4','G4','Bb4')]
    for i in range(N_):
        a,b=TS[i],TS[i+1]
        for q in CH[i]: m.add(strings(Z(q),b-a+.2,.25,.35),a,-17+i*.7,0,'hall',-7)
        n_=int((b-a)/B);ost(m,a,a+n_*B,B,[CH[i][1],CH[i][1],CH[i][2],CH[i][1],CH[i][3],CH[i][1],CH[i][2],CH[i][3]],-17+i*.8,4,False,0.)
        if i: m.add(A.whoosh(.8,700,.7),a-.5,-9,(-1)**i*.3);m.add(taiko(50+2*i,1.5),a,-7,0,'hall',-6);m.add(A.boom(42,1.4),a,-10)
    e=TS[-1];m.add(revcym(1.5),e-1.5,-12);m.add(taiko(46,2.3),e,-3,0,'hall',-5);m.add(A.boom(38,2.5),e,-6);m.add(crash(),e,-19);m.add(A.whoosh(.8,700,.7),e-.5,-8)
    for q,g in(('D2',-12),('D3',-13),('A3',-13),('Fs4',-13),('D5',-14)): m.add(strings(Z(q),TT-e,.3,1.4),e,g,0,'hall',-6)
    m.add(choir([Z('D4'),Z('Fs4'),Z('A4')],TT-e,.6,1.),e,-15,0,'hall',-5);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,sum([[float(TS[i]),float(TS[i]+.55*(TS[i+1]-TS[i])),float(TS[i+1]-.12)] for i in range(N_)],[])+[TE+1.8])
