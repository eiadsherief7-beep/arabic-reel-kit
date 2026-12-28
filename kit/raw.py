"""RAW reel: "don't believe us, believe the camera". Untouched phone clips, hard cuts, real sound, a record sign, few words.
Use:  REEL_DIR=/work python3 raw.py plan.json sheet   then   ... all
"clips": 5 to 9, each "clip", "at" (start second), "len" (1.1 to 2.1 seconds on screen), "y" (0 to 1), "turn" if filmed sideways. The last one is the finished work, 3 to 4 seconds.
"lines": what is written and "from" which clip number it starts (0 is the first).
Never add a filter, sharpening or a drawing here, because the words promise there is none. Every clip must be a real one, never an AI clip. Listen to the sound first: no private talk. Start on a clip where the camera moves."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
SH=[(d['clip'],d['at'],d['len'],d.get('y',.5)) for d in C['clips']];n_=len(SH);assert 5<=n_<=9,'5 to 9 clips'
CU=[0.]
for q in SH: CU.append(CU[-1]+q[2])
TE=CU[-1]-.9;TT=TE+2.3;CL=[Cl(k,a,a+d+(2.6 if j==n_-1 else .15)) for j,(k,a,d,_) in enumerate(SH)];L_=C['lines'];ON=[CU[l['from']] for l in L_]+[TE+.04]
def pic(j,v):
    k,a,d,cy=SH[j];x=CL[j].at(a+v*C['clips'][j].get('speed',1.));r_=C['clips'][j].get('turn',0)
    if r_: x=cv2.rotate(x,{90:cv2.ROTATE_90_CLOCKWISE,-90:cv2.ROTATE_90_COUNTERCLOCKWISE,180:cv2.ROTATE_180}[r_])
    if x.shape[1]>x.shape[0]:
        o=np.zeros((H,W,3),np.uint8);z=cv2.resize(x,(1404,790),interpolation=2);o[620:1410]=z[:,162:1242];return o
    h,w=x.shape[:2];s=max(W/w,H/h);return cv2.warpAffine(x,np.float32([[s,0,W/2-w/2*s],[0,s,float(np.clip(H/2-cy*h*s,H-h*s,0))]]),(W,H),flags=2)
def frame(n):
    t=n/FPS;j=min(n_-1,max(i for i in range(n_) if t>=CU[i]));fr=pic(j,t-CU[j]);o=fr
    if t<TE:
        for x,sx in((70,1),(W-70,-1)):
            for y,sy in((150,1),(1770,-1)): cv2.line(o,(x,y),(x+80*sx,y),(245,245,245),5,cv2.LINE_AA);cv2.line(o,(x,y),(x,y+80*sy),(245,245,245),5,cv2.LINE_AA)
        if (t*1.)%1<.6: cv2.circle(o,(118,208),17,(40,40,235),-1,cv2.LINE_AA)
        put(o,_en('REC',40,700,2.,WHITE,1.6),205,222,1.);put(o,_en(f'00:{int(t):02d}:{int(t*30)%30:02d}',40,700,1.,WHITE,1.6),W-215,222,1.)
    fr=o
    for i,l in enumerate(L_): fr=tt(fr,t,l['text'][0],430,ON[i]+.02 if i else -.45,ON[i+1]-.02,en=l['text'][1],size=l.get('size',190),esz=int(min(46,1480/len(l['text'][1]))),maxw=985,shade=1.9,fout=.03 if i<len(L_)-1 else .22)
    if .3<t<TE: fr=tag(fr,'مراحل حقيقية من مشاريعنا',1700,32,.9)
    return end(fr,t,TE)
def score(out):
    import sound as A;from sound import strings,taiko,crash,subdrop
    m=A.Mix(TT);Z=A.hz;m.add(A.click(1000,30)*.0,0,-60)
    b=np.sin(2*np.pi*1180*A.T(.16))*np.minimum(1,(.16-A.T(.16))/.02);m.add(A.norm(b),0,-16);m.add(A.norm(b),.26,-16)
    for j,(k,a,d,_) in enumerate(SH): m.add(A.real(k,a,d+(.6 if j<n_-1 else 1.6),60,11000,.02,.35)*3.6,CU[j],-5,0)
    for j in range(n_): m.add(taiko(46+3*(j%3),1.6),CU[j],-6 if j else -9,0,'hall',-9)
    y=0;i=0
    while y<TE: m.add(taiko(60,.8),y,-17,0,'hall',-12);y+=.6;i+=1
    for a,b_,c in((0,max(1.,ON[-2]),('D2','A2')),(ON[-2],TT,('D2','A2','D3','Fs3'))):
        for q in c: m.add(strings(Z(q),b_-a,.5,.5),a,-20,0,'hall',-8)
    m.add(taiko(40,2.4),CU[-2],-3,0,'hall',-5);m.add(taiko(44,2.),TE,-6,0,'hall',-5);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.05,.9,1.9,2.4,3.1,3.8,5,5.8,7,8.2,9.5,11])
