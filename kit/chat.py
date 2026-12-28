"""CHAT reel: a phone chat everybody in the audience has lived through, then the real site, loud.
Use:  REEL_DIR=/work python3 chat.py plan.json sheet   then   ... all
messages: [seconds, "Arabic text", 1 = the client / 0 = the other side]. days: [from second, to second, first day, last day] spins the day counter.
typing: [from, to] shows the three dots. Leave one pair with no message after it: that silence is the joke. 5 messages at most."""
import json,sys
from reelkit import *
from reelkit import _put,_ar,_en
C=json.load(open(sys.argv.pop(1)));name=C["name"]
SW,SH=980,1720                                                               # phone screen texture
def rr(im,x0,y0,x1,y1,r,c):
    x0,y0,x1,y1,r=map(int,(x0,y0,x1,y1,r));cv2.rectangle(im,(x0+r,y0),(x1-r,y1),c,-1);cv2.rectangle(im,(x0,y0+r),(x1,y1-r),c,-1)
    for q in((x0+r,y0+r),(x1-r,y0+r),(x0+r,y1-r),(x1-r,y1-r)): cv2.circle(im,q,r,c,-1,cv2.LINE_AA)
def put(im,L,x,y,al=1.):
    c,o,b=L;h,w=o.shape[:2];x0,y0=int(x-w/2),int(y-b);a,bb=max(0,x0),max(0,y0);x1,y1=min(im.shape[1],x0+w),min(im.shape[0],y0+h)
    if x1<=a or y1<=bb:return
    r=im[bb:y1,a:x1];im[bb:y1,a:x1]=np.clip(r*(1-o[bb-y0:y1-y0,a-x0:x1-x0]*al)+c[bb-y0:y1-y0,a-x0:x1-x0]*al,0,255).astype(np.uint8)
ME=(70,176,246);HIM=(66,58,54);DARK=(26,22,20)
def btxt(k,mine): c=DARK if mine else (240,240,240);return _ar(k,78,700,c,c,0.)
MSG=[(a,b,m) for a,b,m in C['messages']];SPIN=[tuple(x) for x in C.get('days',[])];DOTS=[tuple(x) for x in C.get('typing',[])];READ=C.get('read','تمت القراءة');OFF=C.get('offline',1e9)
def day(t):
    v=1
    for a,b,x,y in SPIN:
        if t>=a: v=x+(y-x)*float(ease(np.clip((t-a)/(b-a),0,1)))
    return int(round(v))
def spin(t): return max([math.sin(math.pi*np.clip((t-a)/(b-a),0,1)) for a,b,_,_ in SPIN]+[0])
BGT=np.zeros((SH,SW,3),np.uint8);yy=np.linspace(0,1,SH)[:,None];BGT[:]=(np.float32([34,28,25])*(1-yy)+np.float32([24,19,17])*yy)[:,None].astype(np.uint8)
rg=np.random.default_rng(2)
for i in range(70):                                                          # faint building pattern
    x,y=rg.integers(0,SW),rg.integers(200,SH);q=rg.integers(24,52);cv2.rectangle(BGT,(x,y),(x+q,y+int(q*.5)),(40,34,31),2,cv2.LINE_AA)
def screen(t):
    im=BGT.copy();y=352;bot=1500;tot=0;H_=188;items=[]
    for t0,k,m in MSG:
        if t>=t0: items.append((t0,k,m))
    for t0,k,m in items:
        p=eo((t-t0)/.32,4);L=btxt(k,m);w=AR(k)['a'].shape[1]*min(.78,700/AR(k)['a'].shape[1]);bw=w+92;yb=y+H_*0;x1=SW-46 if m else 46+bw;x0=x1-bw;sc=.7+.3*p;cx=(x1 if m else x0);X0=cx-(cx-x0)*sc;X1=cx+(x1-cx)*sc;c=tuple(int(a*p+b*(1-p)) for a,b in zip(ME if m else HIM,(30,25,22)))
        rr(im,X0,y+(1-p)*50,X1,y+(1-p)*50+146,42,c);put(im,L,(x0+x1)/2,y+96+(1-p)*50,p)
        if m:                                                               # sent and read ticks
            rd=t-t0>(.55 if t0<MSG[-1][0] else .75);cc=(235,150,40) if rd else (120,120,110)
            for o in(0,13): cv2.polylines(im,[np.int32([(x0-52+o,y+112),(x0-44+o,y+121),(x0-27+o,y+100)])],False,cc,4,cv2.LINE_AA)
        y+=H_+(34 if m else 14)
    if items and READ and items[-1][0]==MSG[-1][0] and t>MSG[-1][0]+.75: put(im,_ar(READ,44,500,(235,170,80),(235,170,80),0.),SW-150,y+12,float(np.clip((t-MSG[-1][0]-.75)*4,0,1)))
    for a,b in DOTS:
        if a<=t<b:
            p=eo((t-a)/.2,3);rr(im,46,y,46+190,y+110,40,HIM)
            for i in range(3): cv2.circle(im,(46+52+i*43,int(y+56-10*max(0,math.sin((t-a)*9-i*.9)))),13,(185,180,175),-1,cv2.LINE_AA)
    # header
    cv2.rectangle(im,(0,0),(SW,232),(46,39,35),-1);cv2.line(im,(0,232),(SW,232),(70,62,58),2);cv2.circle(im,(SW-112,146),58,(84,74,68),-1,cv2.LINE_AA)
    cv2.ellipse(im,(SW-112,150),(37,33),0,180,360,(50,190,250),-1,cv2.LINE_AA);rr(im,SW-160,146,SW-64,160,7,(50,190,250));cv2.rectangle(im,(SW-117,114),(SW-107,146),(35,150,215),-1)
    L=_ar(C['other_side'],64,420,(245,245,245),(245,245,245),0.);w=L[1].shape[1];put(im,L,SW-190-(w-2*(int(64*.5)+10))/2,138)
    ty=any(a<=t<b for a,b in DOTS);onl=t<OFF or ty;L=_en('typing...' if ty else ('online' if onl else 'last seen just now'),30,500,.4,(120,205,120) if onl else (150,145,140),0.);w=L[1].shape[1];put(im,L,SW-190-(w-2*(int(30*.8)+16))/2,190)
    # day pill
    s_=spin(t);dn=f'DAY {day(t)}';rr(im,SW/2-130-22*s_,254-6*s_,SW/2+130+22*s_,254+66+6*s_,33,tuple(int(a+(b-a)*s_) for a,b in zip((62,55,51),GOLD)));put(im,_en(dn,34,700,2.,tuple(int(a+(b-a)*s_) for a,b in zip((225,225,225),DARK)),0.),SW/2,254+45)
    # input bar
    rr(im,36,SH-170,SW-36,SH-60,55,(50,43,40));cv2.circle(im,(94,SH-115),40,ME,-1,cv2.LINE_AA);cv2.fillPoly(im,[np.int32([(110,SH-133),(110,SH-97),(74,SH-115)])],DARK,cv2.LINE_AA)
    nx=next((m for m in MSG if m[2] and m[0]-.7<=t<m[0]),None)
    if nx:                                                                  # he types his question
        q=(t-nx[0]+.7)/.6;L=_ar(nx[1],56,700,(235,235,235),(235,235,235),0.);c,o,b=L;w=o.shape[1];cut=int(w*(1-np.clip(q,0,1)));x=SW-70-w/2+36;m_=np.zeros((1,w,1),np.float32);m_[:,cut:]=1;put(im,(c*m_,o*m_,b),x,SH-95)
    return im
PHB=cv2.GaussianBlur(cv2.resize(cover(look(photo(C['background'],up=1),1.2,.8,.02,0,.8,.06)),(270,480)),(0,0),9);PHB=cv2.resize(PHB,(W,H),interpolation=cv2.INTER_CUBIC)
def phone(t):
    s=spin(t);lit=.34+.55*s*abs(math.sin(t*13));bg=cv2.convertScaleAbs(PHB,alpha=lit);sc=screen(t);u=t/SC
    B=26;T=np.zeros((SH+2*B,SW+2*B,3),np.uint8);T[:]=(30,28,27);T[B:-B,B:-B]=sc;
    if s>.02:                                                               # daylight and night sweep over the glass
        x=np.linspace(-1,1,SW+2*B)[None,:]+np.linspace(-.6,.6,SH+2*B)[:,None];g=np.exp(-((x-1.6*math.sin(t*13))/.35)**2)*70*s;T=cv2.add(T,np.repeat(g[...,None],3,2).astype(np.uint8))
    ya=.10-.16*float(ease(u))+.012*math.sin(t*.9);pa=-.09+.05*math.sin(t*.5+1);ro=.018*math.sin(t*.7);w,h=T.shape[1],T.shape[0];z=1.0+.05*float(ease(u));f=2600.
    P=np.float32([[-w/2,-h/2,0],[w/2,-h/2,0],[w/2,h/2,0],[-w/2,h/2,0]]);cy,sy,cp,sp,cr_,sr=math.cos(ya),math.sin(ya),math.cos(pa),math.sin(pa),math.cos(ro),math.sin(ro)
    R=np.float32([[cr_,-sr,0],[sr,cr_,0],[0,0,1]])@np.float32([[1,0,0],[0,cp,-sp],[0,sp,cp]])@np.float32([[cy,0,sy],[0,1,0],[-sy,0,cy]]);Q=P@R.T;q=Q[:,:2]/(f+Q[:,2:])*f*.885*z+[W/2,H/2+205+8*math.sin(t*1.1)]
    M=cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]),np.float32(q));m=np.zeros((h,w),np.uint8);r=92;cv2.rectangle(m,(r,0),(w-r,h),255,-1);cv2.rectangle(m,(0,r),(w,h-r),255,-1);[cv2.circle(m,c,r,255,-1,cv2.LINE_AA) for c in((r,r),(w-r-1,r),(r,h-r-1),(w-r-1,h-r-1))]
    o=cv2.warpPerspective(T,M,(W,H),flags=cv2.INTER_AREA);a=cv2.warpPerspective(m,M,(W,H),flags=cv2.INTER_LINEAR);sh=cv2.resize(cv2.GaussianBlur(cv2.resize(a,(W//8,H//8)),(0,0),8),(W,H));bg=(bg*(1-sh[...,None]/255.*.55)).astype(np.uint8)
    a=a[...,None]/255.;e=cv2.morphologyEx((a[...,0]*255).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8));fr=np.clip(bg*(1-a)+o*a,0,255).astype(np.uint8);return cv2.add(fr,cv2.merge([cv2.convertScaleAbs(e,alpha=.42)]*3))
SC=C['site_from'];CL=[];CUT=[SC]
for d in C['site']: CL.append(clip(d['clip'],d['from'],d['from']+d['seconds']+.1));CUT.append(CUT[-1]+d['seconds'])
TE=CUT[-1];TT=TE+2.3
def frame(n):
    t=n/FPS;fl=0
    if t<SC:
        fr=glow(phone(t),190,.30)
        if t>SC-.55: fr=cv2.convertScaleAbs(fr,alpha=1-.45*float(ease((t-SC+.55)/.4)))
    else:
        i=max(j for j in range(len(CL)) if t>=CUT[j]);L,f=CL[i];q=L[min(len(L)-1,int((t-CUT[i])*f))];x=C['site'][i];q=np.ascontiguousarray(np.rot90(q,x['turn'])) if x.get('turn') else q
        fr=cover(q,cx=x.get('x',.5),z=1.05+.05*min(1.5,t-CUT[i]));b=cv2.GaussianBlur(fr,(0,0),3);fr=look(cv2.addWeighted(fr,1.6,b,-.6,0),1.12,1.05,.03);fl=.6*math.exp(-(t-SC)*9) if i==0 else 0;fr=blurmove(fr,max(0,.07-(t-CUT[i]))*900)
    fr=jolt(fr,shake(t,[SC],20,8));fr=flash(fr,fl);h=C['hook'];a=C['answer'];mid=CUT[max(1,len(CL)//2)]
    fr=tt(fr,t,h[0],215,-.45,SC-.3,en=h[1],size=112,esz=33,maxw=1000,fout=.2)
    fr=tt(fr,t,a[0][0],340,SC+.08,mid if len(a)>1 else TE,en=a[0][1],size=116,esz=36,maxw=1000,fout=.1)
    if len(a)>1: fr=tt(fr,t,a[1][0],1500,mid+.05,TE+.02,en=a[1][1],size=124,esz=38,maxw=990)
    if SC+.1<t<TE: fr=tag(fr,C.get('tag','تصوير حقيقي من موقعنا'),1745,32,.7)
    fr=end(fr,t,TE,*(C.get('end') or []));return finish(fr,n,.2)
def score(out):
    import sound as A;from sound import strings,taiko,subdrop,revcym,crash,drone
    m=A.Mix(TT);Z=A.hz
    # sly plucked tune under the chat
    seq=['D3','','F3','','A3','','F3','','Bb2','','D3','','F3','','E3','C3'];B=.30
    for i in range(int(SC/B)-2):
        q=seq[i%16]
        if q and not(MSG[-1][0]+.9<i*B<SC-.2): m.add(A.pizz(Z(q),.6,1,i),i*B,-13,(-1)**i*.2,'room',-8);(i%4==0) and m.add(A.pizz(Z(q)/2,.7,1,i+3),i*B,-13,0,'room',-9)
    for t0,k,mn in MSG:
        m.add(A.pop(560 if mn else 420),t0,-7,.25 if mn else -.25,'room',-10)
        if not mn: m.add(A.notif(),t0+.02,-15,-.2)
        else:
            for j in range(7): m.add(A.click(1700+150*(j%3),260),t0-.68+j*.085,-19,.2)
    for a,b,_,_ in SPIN:
        for j in range(int((b-a)/.055)): m.add(A.click(2300,300),a+j*.055,-22+3*math.sin(math.pi*j*.055/(b-a)),0)
        m.add(A.whoosh(b-a,700,.6),a,-15)
    m.add(A.crickets(max(.6,SC-MSG[-1][0]-.95)),MSG[-1][0]+.95,-13,.1)
    m.add(revcym(.9),SC-.9,-12)
    # real site, loud
    for i,d in enumerate(C['site']): m.add(A.real(d['clip'],d['from'],(TT if i==len(CL)-1 else CUT[i+1])-CUT[i]+.15,fin=.03,fout=.15),CUT[i],-10)
    m.add(taiko(48,2.),SC,-3,0,'hall',-5);m.add(A.boom(40,2.2),SC,-6);m.add(crash(),SC,-20)
    for i in range(int((TE-SC)/.4375)): m.add(taiko(62 if i%4 else 50,1.),SC+i*.4375,-9 if i%4==0 else -13,(-1)**i*.2,'hall',-8)
    for a,b,ch,g in((SC,(SC+TE)/2,('D2','D3','A3','F4'),-14),((SC+TE)/2,TE,('Bb2','F3','D4','Bb4'),-14),(TE-.05,TT,('F2','C4','A4','F5'),-13)):
        for q in ch: m.add(strings(Z(q),b-a,.12 if a==SC else .4,.6),a,g,0,'hall',-7)
    m.add(taiko(48,2.),TE,-6,0,'hall',-5);A.master(m,out,-14.)
if __name__=='__main__': run(name,TT,frame,score,[.1]+[m[0]+.5 for m in MSG]+[SC-.6]+[x+.6 for x in CUT[:-1]]+[TE+1.8])
