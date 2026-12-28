"""PAUSE reel: eight cards flash by, people stop the video to see what they get and write it in the comments.
Use:  REEL_DIR=/work python3 pause.py plan.json sheet   then   ... all
"cards": 8 times [Arabic, ENGLISH, picture number]. Pictures: 1 pool, 2 majlis, 3 palm garden, 4 cinema, 5 store room, 6 dressing room, 7 balcony, 8 lift. The cards stay sharp and change 10 times a second: do not make it faster, fast flashing is unsafe for some people."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
from shots import *
C=json.load(open(sys.argv.pop(1)));name=C["name"]
GD=(70,185,255);CY=(255,215,140);WH=(240,240,240);GN=(130,225,150);RD=(90,90,245);BL=(255,180,90)
def icon(k):
    l=np.zeros((640,760,3),np.uint8);ln=lambda P,c,w=11,cl=False:cv2.polylines(l,[np.int32(np.float32(P)*8)],cl,c,w,cv2.LINE_AA,3);bx=lambda x0,y0,x1,y1,c,w=11:ln([(x0,y0),(x1,y0),(x1,y1),(x0,y1)],c,w,True)
    if k==1:                                                                    # pool
        ln([(150,250),(610,250),(720,540),(40,540)],WH,13,True)
        for j,y in enumerate((320,390,465)): ln([(x,y+13*math.sin(x*.045+j)) for x in range(150-35*j,612+35*j,8)],BL,11)
        ln([(520,120),(520,330)],GD,13);ln([(590,120),(590,330)],GD,13);[ln([(520,y),(590,y)],GD,9) for y in(190,250,305)];ln([(520,120),(540,90),(570,90),(590,120)],GD,13)
        cv2.circle(l,(170,130),50,GD,11,cv2.LINE_AA);[ln([(170+72*math.cos(a),130+72*math.sin(a)),(170+98*math.cos(a),130+98*math.sin(a))],GD,9) for a in np.linspace(0,6.283,9)[:-1]]
    if k==2:                                                                    # majlis
        bx(140,230,620,400,WH);ln([(300,230),(300,400)],WH,9);ln([(460,230),(460,400)],WH,9);bx(150,400,610,500,WH);bx(70,320,150,520,WH);bx(610,320,690,520,WH);ln([(330,585),(430,585)],GD,11);ln([(352,580),(344,520),(362,486),(398,486),(416,520),(408,580)],GD,10);ln([(414,522),(452,500)],GD,10);ln([(380,486),(380,462)],GD,9)
        for x in(190,570): ln([(x,20),(x,80)],GD,8);ln([(x-34,120),(x,80),(x+34,120),(x+20,176),(x-20,176)],GD,9,True)
    if k==3:                                                                    # garden, a palm
        ln([(372,560),(362,440),(372,320),(390,230)],GD,17)
        for a in(-2.75,-2.25,-1.55,-.9,-.4,.05,3.1): ln([(390+190*u*math.cos(a)+0,230+150*u*math.sin(a)+110*u*u) for u in np.linspace(0,1,14)],GN,13)
        ln([(60,560),(700,560)],GN,12)
        for x in(120,170,220,520,570,630): ln([(x-16,560),(x-24,510)],GN,8);ln([(x,560),(x,496)],GN,8);ln([(x+16,560),(x+24,510)],GN,8)
        cv2.circle(l,(610,140),52,GD,10,cv2.LINE_AA)
    if k==4:                                                                    # home cinema
        bx(110,70,650,370,WH,13);ln([(330,150),(330,290),(455,220)],GD,13,True);[(bx(x,470,x+120,570,RD),ln([(x+10,470),(x+10,420),(x+110,420),(x+110,470)],RD,11)) for x in(120,320,520)];ln([(380,400),(120,470)],(70,70,70),4);ln([(380,400),(640,470)],(70,70,70),4)
    if k==5:                                                                    # storage
        ln([(110,60),(110,580)],WH,13);ln([(650,60),(650,580)],WH,13)
        for y in(200,360,540): ln([(110,y),(650,y)],WH,12)
        for x,y,w,h in((140,100,130,100),(300,130,110,70),(470,90,150,110),(150,270,160,90),(350,250,120,110),(510,290,110,70),(140,420,140,120),(320,450,140,90),(500,410,120,130)): bx(x,y,x+w,y+h-8,GD,9);ln([(x+w*.5,y),(x+w*.5,y+22)],GD,7)
    if k==6:                                                                    # dressing room
        ln([(70,120),(690,120)],WH,13)
        for x,c in((190,GD),(380,CY),(570,GD)): ln([(x,120),(x+14,140),(x,160),(x,186)],WH,8);ln([(x,186),(x-92,260),(x+92,260)],WH,9,True);ln([(x-92,262),(x-70,360),(x-46,330),(x-52,560),(x+52,560),(x+46,330),(x+70,360),(x+92,262)],c,11)
    if k==7:                                                                    # balcony
        ln([(220,330),(220,190),(250,130),(320,86),(380,74),(440,86),(510,130),(540,190),(540,330)],WH,13);ln([(380,74),(380,330)],WH,8);ln([(60,330),(700,330)],GD,15);ln([(60,560),(700,560)],GD,15);[ln([(x,330),(x-13,400),(x+13,470),(x,560)],GD,9) for x in range(90,701,68)];cv2.circle(l,(640,150),46,CY,10,cv2.LINE_AA)
    if k==8:                                                                    # lift
        bx(190,50,570,570,WH,14);ln([(380,50),(380,570)],WH,10);ln([(300,370),(300,230)],GD,17);ln([(255,285),(300,225),(345,285)],GD,17);ln([(460,240),(460,380)],GD,17);ln([(415,325),(460,385),(505,325)],GD,17);bx(620,240,690,380,WH,9);cv2.circle(l,(655,282),16,GD,8,cv2.LINE_AA);cv2.circle(l,(655,338),16,WH,8,cv2.LINE_AA)
    g=cv2.GaussianBlur(l,(0,0),16);return cv2.add(l,cv2.convertScaleAbs(g,alpha=1.6))
IC=[icon(c[2]) for c in C['cards']];NM_=[c[0] for c in C['cards']];EN=[c[1] for c in C['cards']];assert len(NM_)==8,'8 cards'
BGP=[(C['photo'],C.get('x',.5))]*8
def bgd(i,cx): a=photo(i,up=1);h,w=a.shape[:2];cw=int(h*9/16);x=int(np.clip(cx*w-cw/2,0,w-cw));a=cv2.GaussianBlur(cv2.resize(a[:,x:x+cw],(270,480)),(0,0),3.2);return cv2.convertScaleAbs(cv2.resize(a,(W,H),interpolation=2),alpha=.30)
BGS=[bgd(*b) for b in BGP]
def card(i):
    fr=BGS[0].copy();o=fr.copy();rr(o,110,470,970,1530,60,(20,16,14));fr=cv2.addWeighted(o,.78,fr,.22,0)
    l=np.zeros_like(fr);P=[(170,470),(910,470)]
    for a,b in(((170,470),(910,470)),((170,1530),(910,1530)),((110,530),(110,1470)),((970,530),(970,1470))): cv2.line(l,a,b,GOLD,7,cv2.LINE_AA)
    for c,s in(((170,530),180),((910,530),270),((910,1470),0),((170,1470),90)): cv2.ellipse(l,c,(60,60),0,s,s+90,GOLD,7,cv2.LINE_AA)
    g=cv2.resize(cv2.GaussianBlur(cv2.resize(l,(W//4,H//4)),(0,0),6),(W,H));fr=cv2.add(cv2.add(fr,l),g);fr[540:1180,160:920]=cv2.add(fr[540:1180,160:920],IC[i]);put(fr,_ar(NM_[i],170,780,WHITE,GOLD,1.),W//2,1370,1.);put(fr,_en(EN[i],40,700,4.,GOLD,.6),W//2,1470,1.);return fr
CD=[card(i) for i in range(8)]
r=np.random.default_rng(17);SQ=[0]
while len(SQ)<220: x=int(r.integers(0,8));SQ.append(x) if x!=SQ[-1] and (len(SQ)<2 or x!=SQ[-2]) else None
T1=7.4;TE=10.0;TT=TE+2.2
def frame(n):
    t=n/FPS;fl=0
    if t<T1: fr=CD[SQ[n//3]].copy()                                             # a new one every two frames, always sharp, so a paused picture is clean
    else:
        v=t-T1;fr=cv2.convertScaleAbs(BGS[0],alpha=.55)
        for i in range(8):
            k=float(eo(np.clip((v-.10-i*.06)/.3,0,1)));
            if k<=0: continue
            c,rw=i%2,i//2;x,y=(560 if c==0 else 60),560+rw*290;im=cv2.resize(IC[i],(212,178),interpolation=3);im=cv2.convertScaleAbs(im,alpha=k);o=fr.copy();rr(o,x,y,x+460,y+260,34,(24,20,18));fr=cv2.addWeighted(o,.8*k,fr,1-.8*k,0);q=fr[y+14:y+192,x+124:x+336];q[:]=cv2.add(q,im);put(fr,_ar(NM_[i],50,420,WHITE,GOLD,1.),x+230,y+242,k)
        fl=.4*math.exp(-v*9)
    fr=jolt(fr,shake(t,[T1],14,9)) if t>=T1 else fr;fr=flash(fr,fl)
    fr=tt(fr,t,C['hook'][0],270,-.45,T1-.02,en=C['hook'][1],size=150,esz=42,maxw=985,shade=1.6,fout=.05)
    fr=tt(fr,t,C['end'][0],190,T1+.05,TE+.02,en=C['end'][1],size=170,esz=44,maxw=940,shade=1.4)
    fr=tt(fr,t,C['ask'],465,T1+.6,TE+.02,size=84,maxw=800,shade=1.2)
    if .3<t<TE: fr=tag(fr,'رسم توضيحي',1810,28,.7)
    fr=end(fr,t,TE);return finish(fr,n,.10)
def score(out):
    import sound as A;from sound import strings,brass,taiko,choir,revcym,crash,ost
    m=A.Mix(TT);Z=A.hz;sc=('D5','E5','Fs5','A5','B5','D6','E6','Fs6');m.add(taiko(46,2.),0,-2,0,'hall',-5)
    for i in range(int(T1*10)): m.add(A.click(1300+170*SQ[i],200),i/10,-12 if i%2 else -9,(-1)**i*.35,'hall',-10)
    for i in range(int(T1*5)): k=A.T(.16);f=Z(sc[SQ[i*2]]);m.add(A.norm((np.sin(2*np.pi*f*k)+.3*np.sin(4*np.pi*f*k))*np.exp(-k*26)),i/5,-15,(-1)**i*.3,'hall',-8)
    B=.2667
    for i in range(int(T1/B)): m.add(taiko(52 if i%4==0 else 68,1.),i*B,-5 if i%4==0 else -11,(-1)**i*.15,'hall',-7);(m.add(A.shaker(),i*B+B/2,-15,.3))
    for i,ch in enumerate((('D3','A3','Fs4'),('G2','D3','B3'),('A2','E3','Cs4'),('B2','Fs3','D4'))):
        for q in ch: m.add(strings(Z(q),T1/4+.05,.05,.2,2800),i*T1/4,-14,0,'hall',-6)
    m.add(A.riser(1.6) if hasattr(A,'riser') else revcym(1.6),T1-1.6,-14);m.add(taiko(40,2.6),T1,0,0,'hall',-4);m.add(crash(),T1,-16)
    for a,b,ch in((T1,TE+.1,('G2','D3','B3','G4')),(TE,TT,('D2','D3','A3','Fs4','D5'))):
        for q in ch: m.add(strings(Z(q),b-a,.05,.7),a,-12,0,'hall',-5)
    for i in range(8): m.add(A.piano(Z(sc[i]),2.,1,i),T1+.1+i*.06,-10,(-1)**i*.3,'hall',-5)
    for i,q in enumerate(('D6','B5','G5','B5','A5')): m.add(A.piano(Z(q),2.4,1,i),T1+.9+i*.4,-11,(-1)**i*.25,'hall',-4)
    m.add(taiko(44,2.),TE,-5,0,'hall',-5);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.1,.4,1,2,7.6,8.6,9.6])
