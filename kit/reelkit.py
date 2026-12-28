# Everything a reel needs: Arabic + small English text, colour, shakes, closing card, rendering.
import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import cv2,numpy as np,math,re,subprocess,multiprocessing as mp
from PIL import Image,ImageDraw,ImageFont
import engine as E
from engine import W,H,FPS,photo,Scene,ground,Move,ease,eo,ei,mix,grain,vig,dark,Out,WHITE,INK,logo,lock,rise,hand
HERE=os.path.dirname(os.path.abspath(__file__))+'/'
P=os.environ.get('REEL_DIR',os.getcwd()).rstrip('/')+'/'
os.makedirs(P+'w',exist_ok=True);os.makedirs(P+'out',exist_ok=True)
import json as _json
BRAND=_json.load(open(HERE+'brand.json',encoding='utf-8'))   # closing card words and phone
GOLD=(60,190,255);RED=(60,60,235)
with np.load(HERE+'letters.npz') as _f:_z={k:_f[k] for k in _f.files}
_nm=[str(x) for x in _z['names']];_ix={re.sub('[{}]','',n):i for i,n in enumerate(_nm)}
_AR={}
def AR(s):
    """Arabic lettering for a sentence. {word} = gold. Ready-made ones are listed in letters.txt; others are drawn with a plain backup font."""
    if s in _AR: return _AR[s]
    key=re.sub('[{}]','',s)
    if key in _ix:
        i=_ix[key];a=_z[f'a{i}'];size,base,w=[int(v) for v in _z['meta'][i]];k=np.unpackbits(_z[f'k{i}'],axis=1)[:,:w]*255;f=100/size
        if abs(f-1)>.01: a=cv2.resize(a,None,fx=f,fy=f,interpolation=cv2.INTER_CUBIC);k=cv2.resize(k,(a.shape[1],a.shape[0]));base=int(base*f)
        _AR[s]=dict(a=a,k=k,base=base)
    else:
        print('BACKUP FONT for:',key);f=ImageFont.truetype(os.environ.get('REEL_FONT_AR','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),84,layout_engine=ImageFont.Layout.RAQM)
        def dr(t,col):
            w=int(f.getlength(t,direction='rtl',language='ar'))+40;im=Image.new('L',(w,170));ImageDraw.Draw(im).text((w-20,116),t,font=f,fill=255,anchor='rs',direction='rtl',language='ar');return np.array(im)
        parts=[(p.strip('{}'),p.startswith('{')) for p in re.split(r'(\{.*?\})',s) if p.strip()];ims=[]
        for t,g in parts:
            im=dr(t.strip(),g);x=np.where(im.max(0)>20)[0];im=im[:,x.min():x.max()+1];ims.append((im,g))
        gap=26;w=sum(i.shape[1] for i,_ in ims)+gap*(len(ims)-1);a=np.zeros((170,w),np.uint8);k=a.copy();x=w
        for im,g in ims: x-=im.shape[1];a[:,x:x+im.shape[1]]=im;k[:,x:x+im.shape[1]]=255*g;x-=gap
        _AR[s]=dict(a=a,k=k,base=116)
    return _AR[s]
FB=os.environ.get('REEL_FONT_EN','/usr/share/fonts/truetype/google-fonts/ofl/montserrat/Montserrat[wght].ttf')
if not os.path.exists(FB): FB='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def font(sz,w=600):
    f=ImageFont.truetype(FB,sz)
    try:f.set_variation_by_axes([w])
    except Exception:pass
    return f
_c={}
def _shadow(a,sz):   # soft dark halo so white letters read on any picture
    return np.clip(cv2.GaussianBlur(a,(0,0),sz*.11)*1.3+cv2.GaussianBlur(a,(0,0),sz*.035)*.8,0,1)*.62
def _ar(n,size,maxw,col,key,shade):
    k=('a',n,size,maxw,col,key,shade)
    if k not in _c:
        d=AR(n);s=size/100.
        if d['a'].shape[1]*s>maxw:s=maxw/d['a'].shape[1]
        f=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC
        a=cv2.resize(d['a'],None,fx=s,fy=s,interpolation=f).astype(np.float32)/255;q=cv2.resize(d['k'],(a.shape[1],a.shape[0])).astype(np.float32)/255
        B=int(size*.5)+10;a=cv2.copyMakeBorder(a,B,B,B,B,cv2.BORDER_CONSTANT);q=cv2.copyMakeBorder(q,B,B,B,B,cv2.BORDER_CONSTANT);q=q[...,None]
        c=np.float32(col)*(1-q)+np.float32(key)*q;sh=_shadow(a,size)*shade;o=sh*(1-a)+a;_c[k]=(c*a[...,None],o[...,None],B+int(d['base']*s))
    return _c[k]
def _en(t,size,w,track,col,shade):
    k=('e',t,size,w,track,col,shade)
    if k not in _c:
        f=font(size*2,w);xs=[0]
        for ch in t: xs.append(xs[-1]+f.getlength(ch)+track*2)
        B=int(size*.8)+16;im=Image.new('L',(int(xs[-1])+4*B,size*4+4*B));d=ImageDraw.Draw(im)
        for ch,x in zip(t,xs): d.text((2*B+x,2*B+size*2),ch,font=f,fill=255,anchor='ls')
        a=np.asarray(im);a=cv2.resize(a,(a.shape[1]//2,a.shape[0]//2),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        sh=_shadow(a,size)*shade;o=sh*(1-a)+a;_c[k]=(np.float32(col)*a[...,None],o[...,None],B+size)
    return _c[k]
def _put(fr,L,cx,y,al=1.,sc=1.,rx=None):
    """premultiplied layer, baseline at y; rx = right edge instead of centre"""
    c,o,b=L;h,w=o.shape[:2]
    if al<=.003:return fr
    if abs(sc-1)>1e-3: M=np.float32([[sc,0,0],[0,sc,0]]);nw,nh=int(w*sc)+1,int(h*sc)+1;c=cv2.warpAffine(c,M,(nw,nh));o=cv2.warpAffine(o,M,(nw,nh))[...,None];h,w=nh,nw
    x0=int(round(cx-w/2));y0=int(round(y-b*sc));a,bb=max(0,x0),max(0,y0);x1,y1=min(W,x0+w),min(H,y0+h)
    if x1<=a or y1<=bb:return fr
    c=c[bb-y0:y1-y0,a-x0:x1-x0];o=o[bb-y0:y1-y0,a-x0:x1-x0];r=fr[bb:y1,a:x1];fr[bb:y1,a:x1]=np.clip(r*(1-o*al)+c*al+.5,0,255).astype(np.uint8);return fr
_MUTE=dict(on=False,rec=[],tag=[])
def tt(fr,t,n,y,t0,t1,en=None,size=104,esz=36,col=WHITE,key=GOLD,cx=W/2,style='up',maxw=950,shade=1.,gap=None,fout=.22):
    """Arabic line n (baseline y) with a small English line under it, on screen t0..t1"""
    if t<t0 or t>=t1:return fr
    if _MUTE['on']: _MUTE['rec'].append((n,(y,t0,t1),dict(en=en,size=size,esz=esz,col=col,key=key,cx=cx,style=style,maxw=maxw,shade=shade,gap=gap)));return fr
    p=(t-t0)/.42;q=np.clip((t-(t1-fout))/fout,0,1) if fout else 0;al=float(np.clip(p*2.2,0,1)*(1-ease(q)));e=eo(p,4);dy=(1-e)*44 if style=='up' else 0;sc=1.
    if style=='slam':sc=1+.55*(1-np.clip(p*2.6,0,1))**2
    if style=='track':sc=1+.05*np.clip((t-t0)/max(.1,t1-t0),0,1)
    fr=_put(fr,_ar(n,size,maxw,col,key,shade),cx,y+dy,al,sc)
    if en: fr=_put(fr,_en(en,esz,600,2.2,(235,235,235),shade),cx,y+(gap or size*.40+esz*1.35)+dy*1.3,al*float(np.clip((t-t0-.12)/.3,0,1)))
    return fr
def en(fr,s,cx,y,size=36,w=600,track=2.,col=WHITE,al=1.,shade=1.): return _put(fr,_en(s,size,w,track,col,shade),cx,y,al)
def tag(fr,n,y=1712,size=34,al=.85):
    if _MUTE['on']: _MUTE['tag'].append((n,y,size,al));return fr
    return _put(fr,_ar(n,size,800,(240,240,240),(240,240,240),1.),W/2,y,al)
def end(fr,t,t0,lead=None,en_=None,dim=.66):
    """closing card over the live picture"""
    if t<t0 or _MUTE['on']:return fr
    u=t-t0;fr=cv2.convertScaleAbs(fr,alpha=1-dim*float(ease(u/.4)))
    fr=logo(fr,590,(u-.05)/.55,sc=.92)
    if lead: fr=tt(fr,t,lead,890,t0+.18,1e9,en=en_,size=84,esz=34)
    y=1100 if lead else 960
    fr=_put(fr,_ar(BRAND['line_ar'],92,960,WHITE,GOLD,1.),W/2,y+(1-eo((u-.38)/.45,4))*40,float(np.clip((u-.38)*4,0,1)))
    fr=en(fr,BRAND['line_en'],W/2,y+82,32,600,3.,(235,235,235),float(np.clip((u-.5)*4,0,1)))
    if BRAND.get('phone'): fr=en(fr,BRAND['phone'],W/2,y+232,82,700,4.,GOLD,float(np.clip((u-.62)*4,0,1)))
    return fr
# ---- pictures
def cover(im,cx=.5,cy=.5,z=1.,dx=0,dy=0,rot=0.,size=(W,H),border=cv2.BORDER_REFLECT_101):
    h,w=im.shape[:2];s=max(size[0]/w,size[1]/h)*z;M=cv2.getRotationMatrix2D((w*cx,h*cy),rot,s);M[0,2]+=size[0]/2-w*cx+dx;M[1,2]+=size[1]/2-h*cy+dy
    # keep inside
    if rot==0: M[0,2]=min(0,max(size[0]-w*s,M[0,2]));M[1,2]=min(0,max(size[1]-h*s,M[1,2]))
    return cv2.warpAffine(im,M,size,flags=cv2.INTER_LINEAR if s>.6 else cv2.INTER_AREA,borderMode=border)
def look(im,con=1.12,sat=1.06,warm=.03,lift=0,exp=1.,teal=.03):
    """film look: contrast S curve, warm lights, cool shadows (fast lookup)"""
    k=('L',con,sat,warm,lift,exp,teal)
    if k not in _c:
        x=np.linspace(0,1,256)*exp;x=np.clip(x,0,1);s=x+(con-1)*1.6*(x-.45)*(1-np.abs(2*x-1));s=np.clip(s+lift,0,1);c=np.stack([s*(1-warm*x)+teal*(1-x)**3*.6,s,s*(1+warm*x)-teal*(1-x)**3*.4],1);_c[k]=(np.clip(c,0,1)*255).astype(np.uint8)[None]
    o=cv2.LUT(im,_c[k])
    if abs(sat-1)>.01: g=cv2.cvtColor(cv2.cvtColor(o,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR);o=cv2.addWeighted(o,sat,g,1-sat,0)
    return o
def glow(fr,th=205,k=.35,s=22):
    q=cv2.resize(fr,(W//6,H//6),interpolation=cv2.INTER_AREA);q=cv2.subtract(q,(th,)*3);q=cv2.GaussianBlur(cv2.convertScaleAbs(q,alpha=255/(255-th)),(0,0),s/6);return cv2.addWeighted(fr,1,cv2.resize(q,(fr.shape[1],fr.shape[0])),k,0)
def blurmove(fr,d,ax=0):
    d=int(abs(d))
    if d<4:return fr
    return cv2.blur(fr,(d,1) if ax==0 else (1,d))
def flash(fr,a): return fr if a<=.004 else cv2.addWeighted(fr,1-a,np.full_like(fr,255),a,0)
_dust=np.random.default_rng(9).random((90,5))
def dust(fr,t,a=.5):
    """floating specks near the camera"""
    l=np.zeros((H//4,W//4),np.uint8)
    for x,y,z,s,p in _dust:
        X=((x+.02*t*(.4+z)+.01*math.sin(t+p*9))%1)*W/4;Y=((y-.018*t*(.4+z))%1)*H/4;cv2.circle(l,(int(X),int(Y)),1+int(z*2.6),int(60+150*s*(.6+.4*math.sin(2*t+p*20))),-1,cv2.LINE_AA)
    l=cv2.resize(cv2.GaussianBlur(l,(0,0),1.4),(W,H));return cv2.add(fr,cv2.merge([cv2.convertScaleAbs(l,alpha=a*.8),cv2.convertScaleAbs(l,alpha=a*.92),cv2.convertScaleAbs(l,alpha=a)]))
def shake(t,hits,amp=16,dec=9):
    x=y=r=0
    for i,h in enumerate(hits):
        u=t-h
        if 0<=u<.7: e=math.exp(-dec*u)*amp;x+=e*math.sin(u*78+i);y+=e*math.cos(u*66+i*2);r+=e*.02*math.sin(u*60+i)
    return x,y,r
def jolt(fr,s):
    x,y,r=s
    if abs(x)+abs(y)<.12:return fr
    M=cv2.getRotationMatrix2D((W/2,H/2),r,1+(abs(x)+abs(y))/W*1.6);M[:,2]+=(x,y);return cv2.warpAffine(fr,M,(W,H),borderMode=cv2.BORDER_REFLECT_101)
# ---- the user's phone clips
def clip(path,t0,t1):
    c=cv2.VideoCapture(path);c.set(0,t0*1000);f=c.get(5) or 30;L=[]
    for _ in range(int((t1-t0)*f)+1):
        ok,x=c.read()
        if not ok:break
        L.append(x)
    return L,f
def cutout(path,t=None):
    """a still from a photo, or from a clip at t seconds"""
    return photo(path,up=1.,sharp=0) if t is None else clip(path,t,t+.05)[0][0]
def num(fr,n,x,y,size=72): return _put(fr,_en(str(n),size,800,0.,(24,20,16),0.),x,y)
# ---- output
def finish(fr,n,v=.2,g=True):
    fr=vig(fr,v);return grain(fr,n) if g else fr
def opening(frame,spec,label=None):
    """A strong first second. spec "cut 5.4 8.9 3.6" = very short looks at the best moments; "back 9.2 2.0 .75" = the story runs backwards from 9.2 s to 2.0 s in .75 s.
    The hook stays on screen the whole time. Returns (number of frames, frame function, cut frames)."""
    _MUTE.update(on=True,rec=[],tag=[]);frame(12);H_=_MUTE['rec'][:3];G_=_MUTE['tag'][:1];_MUTE['on']=False
    if label: G_=[(label,1745,31,.7)]
    q=spec.split();v=[float(x) for x in q[1:]]
    if q[0]=='back': N=int(v[2]*FPS);TS=[v[0]-(v[0]-v[1])*float(ease(i/(N-1))) for i in range(N)];CU=[0]
    else: TS=[x+j/FPS for x in v for j in range(8)];CU=[8*i for i in range(len(v))];N=len(TS)
    def f(i):
        _MUTE['on']=True
        try: fr=frame(int(round(TS[i]*FPS)))
        finally: _MUTE['on']=False
        j=max(c for c in CU if i>=c);u=(i-j)/FPS;z=1+(.10 if q[0]=='back' else .16)*math.exp(-u*10)
        if q[0]!='back' and i: fr=blurmove(fr,max(0,.07-u)*900,(j//8)%2)
        if z>1.004: fr=cv2.warpAffine(fr,cv2.getRotationMatrix2D((W/2,H/2),0,z),(W,H),borderMode=1)
        fr=flash(fr,max(0,.2*math.exp(-u*20) if i else 0,.5*(i-N+3)/3 if i>N-3 else 0))
        for n,(y,_,_),k in H_: fr=tt(fr,.8,n,y,-1.,99.,fout=0.,**k)
        for g in G_: fr=tag(fr,*g)
        return fr
    return N,f,CU
def _opening_sound(N,CU,back,out):
    import sound as A;from scipy.io import wavfile
    d=N/FPS;m=A.Mix(d+1.2);k=A.T(d)
    for i,c in enumerate(CU): m.add(A.taiko(48+5*i,1.),c/FPS,-2,0,'hall',-9);m.add(A.boom(42,.8),c/FPS,-6);m.add(A.whoosh(.2,1500,.7),max(0,c/FPS-.05),-9,(-1)**i*.3)
    m.add(A.norm(A.bp(A.nz(k),700,5600)*(.6+.4*np.sin(2*np.pi*(16*k+14*k*k)))*np.sin(np.pi*k/d)) if back else A.norm(A.bp(A.nz(k),900,6000)*(k/d)**2),0,-6 if back else -13)
    x=m.out()[:int(round(d*A.SR))];x=x/np.abs(x).max()*.62;n=int(.012*A.SR);x[-n:]*=np.linspace(1,0,n)[:,None];wavfile.write(out,A.SR,x.astype(np.float32))
def run(name,T,frame,score,shots=None):
    """file.py sheet [0,1,2] | all | audio"""
    a=sys.argv[1] if len(sys.argv)>1 else 'all';C_=getattr(sys.modules['__main__'],'C',{});OP=C_.get('opening') if isinstance(C_,dict) else None
    if a=='sheet' and OP:
        N,f,_=opening(frame,OP,C_.get('opening_label'));cv2.imwrite(P+f'w/{name}_opening.jpg',np.hstack([cv2.resize(f(int(i)),(216,384),interpolation=cv2.INTER_AREA) for i in np.linspace(0,N-1,7)]))
    if a=='sheet':
        ts=[float(x) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else shots;w=int(sys.argv[3]) if len(sys.argv)>3 else 240;cols=int(sys.argv[4]) if len(sys.argv)>4 else 8;r=[]
        for t in ts: f=cv2.resize(frame(int(round(t*FPS))),(w,w*16//9),interpolation=cv2.INTER_AREA);cv2.putText(f,f'{t:g}',(5,18),0,.5,(0,0,0),3);cv2.putText(f,f'{t:g}',(5,18),0,.5,(80,255,80),1);r.append(f)
        while len(r)%cols:r.append(np.zeros_like(r[0]))
        cv2.imwrite(P+f'w/{name}.jpg',np.vstack([np.hstack(r[i:i+cols]) for i in range(0,len(r),cols)]),[1,88]);return
    wav=P+f'w/{name}.wav'
    if a in('audio','all'): 
        pa=mp.Process(target=score,args=(wav,));pa.start()
    if a=='all':
        N=int(round(T*FPS));k=N//2
        def go(i,r):
            o=Out(P+f'w/{name}_{i}.mp4',crf=18)
            for n in range(*r):o.w(frame(n))
            o.done()
        L=[mp.Process(target=go,args=(i,r)) for i,r in enumerate(((0,k),(k,N)))];[p.start() for p in L];[p.join() for p in L]
        assert all(p.exitcode==0 for p in L)
    pa.join();assert pa.exitcode==0
    parts=['0','1']
    if OP and a=='all':
        N,f,CU=opening(frame,OP,C_.get('opening_label'));o=Out(P+f'w/{name}_p.mp4',crf=18);[o.w(f(i)) for i in range(N)];o.done();_opening_sound(N,CU,OP.startswith('back'),P+'w/op.wav');parts=['p','0','1'];w2=P+f'w/{name}_full.wav'
        subprocess.run(['ffmpeg','-v','error','-y','-i',P+'w/op.wav','-i',wav,'-filter_complex','[0:a]aresample=48000,aformat=channel_layouts=stereo[a];[1:a]aresample=48000,aformat=channel_layouts=stereo[b];[a][b]concat=n=2:v=0:a=1','-c:a','pcm_s24le',w2],check=True);wav=w2
    open(P+f'w/{name}.txt','w').write(''.join(f"file '{P}w/{name}_{i}.mp4'\n" for i in parts))
    subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',P+f'w/{name}.txt','-i',wav,'-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','256k','-shortest','-movflags','+faststart',P+f'out/{name}.mp4'],check=True);print(name,os.path.getsize(P+f'out/{name}.mp4')//1024,'KB')
