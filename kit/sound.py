# Sound made from scratch, so nothing can be muted for copyright. real() uses the sound of the user's own site clips.
import numpy as np,subprocess,math
from scipy.signal import butter,sosfilt,sosfiltfilt,lfilter,fftconvolve
SR=48000
rng=np.random.default_rng(11)
T=lambda d:np.arange(int(d*SR))/SR
def bp(x,a,b,o=2): return sosfilt(butter(o,[a,b],'band',fs=SR,output='sos'),x)
def lp(x,a,o=2): return sosfilt(butter(o,a,'low',fs=SR,output='sos'),x)
def hp(x,a,o=2): return sosfilt(butter(o,a,'high',fs=SR,output='sos'),x)
nz=lambda n:rng.standard_normal(n if isinstance(n,int) else len(n))
def fade(x,a=.004,b=.02):
    x=x.copy();n=int(a*SR);m=int(b*SR)
    if n: x[:n]*=np.linspace(0,1,n)
    if m: x[-m:]*=np.linspace(1,0,m)**1.5
    return x
def ir(t60,pre=.012,bright=6000,seed=1,dens=1.):
    r=np.random.default_rng(seed);n=int((t60*1.15+pre)*SR);o=[]
    for c in range(2):
        x=r.standard_normal(n);k=np.arange(n)/SR;hi=lp(x,bright)*np.exp(-6.9*k/t60);lo=lp(x,900)*np.exp(-6.9*k/(t60*1.25))*1.1;y=hi*.8+lo;p=int(pre*SR);y=np.concatenate([np.zeros(p),y])[:n]
        for _ in range(9): y[p+int(r.uniform(.002,.055)*SR)]+=r.uniform(-1,1)*2.2
        o.append(hp(y,120)/np.sqrt((y**2).sum()))
    return np.stack(o,1)
ROOM,HALL,CORR=ir(.45,.004,5000,2),ir(2.1,.022,5200,3),ir(1.25,.010,3600,4)
class Mix:
    def __init__(s,d): s.n=int(d*SR);s.b={k:np.zeros((s.n+SR*4,2)) for k in('dry','room','hall','corr')}
    def add(s,x,at,db=0,pan=0,send=None,wet=-10,bus='dry'):
        """x mono or stereo; send in room/hall/corr with wet dB"""
        i=int(at*SR)
        if i<0: x=x[-i:];i=0
        if i>=s.n: return
        x=x[:s.n+SR*3-i];g=10**(db/20)
        if x.ndim==1: a=(pan+1)*math.pi/4;x=np.stack([x*math.cos(a),x*math.sin(a)],1)*1.2
        s.b[bus][i:i+len(x)]+=x*g
        if send: s.b[send][i:i+len(x)]+=x*g*10**(wet/20)
    def out(s):
        y=s.b['dry'].copy()
        for k,h in(('room',ROOM),('hall',HALL),('corr',CORR)):
            if np.abs(s.b[k]).max()>0:
                m=s.b[k]
                for c in(0,1): y[:,c]+=fftconvolve(m[:,c],h[:,c])[:len(y)]
        return y[:s.n]
def norm(x,p=1.): return x*p/(np.abs(x).max()+1e-9)
# --- percussion
def boom(f=44,d=2.4): k=T(d);return norm(np.tanh(1.6*np.sin(2*np.pi*(f*k+1.1*(1-np.exp(-14*k))*f/18))*np.exp(-2.1*k))+lp(nz(k),420)*np.exp(-k*11)*.5+bp(nz(k),900,3800)*np.exp(-k*60)*.35)
def tom(f=78,d=1.1): k=T(d);return norm(np.sin(2*np.pi*(f*k+.05*f*(1-np.exp(-30*k))))*np.exp(-k*5.2)+.45*np.sin(2*np.pi*f*1.59*k)*np.exp(-k*9)+lp(nz(k),1500)*np.exp(-k*42)*.7)
def doum(): k=T(.7);return norm(np.tanh(1.5*np.sin(2*np.pi*(92*k+2.1*(1-np.exp(-38*k))))*np.exp(-k*9.5))+.75*np.sin(2*np.pi*181*k)*np.exp(-k*13)+.4*np.sin(2*np.pi*292*k)*np.exp(-k*20)+bp(nz(k),250,2200)*np.exp(-k*48)*.8)
def tak(b=1.): k=T(.28);return norm(bp(nz(k),1300,5200)*np.exp(-k*52)+.55*np.sin(2*np.pi*331*k)*np.exp(-k*30)+.35*np.sin(2*np.pi*517*k)*np.exp(-k*38)+.25*np.sin(2*np.pi*873*k)*np.exp(-k*50))*b
def ka(): k=T(.12);return norm(bp(nz(k),2400,8000)*np.exp(-k*95)+.3*np.sin(2*np.pi*610*k)*np.exp(-k*60))
def jing(): k=T(.22);x=bp(nz(k),6500,14000)*np.exp(-k*26)+sum(np.sin(2*np.pi*q*k+rng.uniform(0,6))*np.exp(-k*30)*.12 for q in(6120,7480,8950,10400));return norm(x)
def clap():
    k=T(.34);x=np.zeros(len(k))
    for j in range(6):
        d=rng.uniform(0,.018);q=rng.uniform(950,1500);e=np.where(k>=d,np.exp(-np.clip(k-d,0,1)*rng.uniform(75,120)),0);x+=bp(nz(k),q,q*2.6)*e*rng.uniform(.6,1)
    return norm(x+bp(nz(k),900,3500)*np.exp(-k*28)*.10)
def shaker(): k=T(.09);return norm(bp(nz(k),5200,12500)*np.sin(np.pi*np.clip(k/.075,0,1))**2)
def hit(): 
    x=np.zeros(int(2.6*SR))
    for s,g in((boom(41,2.6),1.),(tom(62,1.4),.75),(tom(97,.9),.4),(bp(nz(T(.5)),300,2600)*np.exp(-T(.5)*16),.35)): x[:len(s)]+=norm(s)*g
    return norm(np.tanh(x*1.3))
def riser(d,lo=300,hi=7000):
    k=T(d);x=nz(k);o=np.zeros(len(k));N=24;e=np.linspace(0,1,N+1)
    for j in range(N):
        a,b=int(e[j]*len(k)),int(e[j+1]*len(k));c=lo*(hi/lo)**((j+.5)/N);i0=max(0,a-2400);y=bp(x[i0:b],c*.62,min(c*1.6,22000));o[a:b]=y[a-i0:]
    return norm(sosfiltfilt(butter(1,9000,'low',fs=SR,output='sos'),o)*(k/d)**2.4)
def whoosh(d=.55,f=900,p=.55):
    k=T(d);e=np.exp(-((k/d-p)/.2)**2);c=np.clip(f*(1+2.2*np.exp(-((k/d-p)/.26)**2)),80,9000);x=nz(k);y=np.zeros(len(k));N=30
    for j in range(N):
        a,b=j*len(k)//N,(j+1)*len(k)//N;i0=max(0,a-1500);m=c[(a+b)//2];y[a:b]=bp(x[i0:b],m*.5,min(m*1.9,20000))[a-i0:]
    return norm(sosfiltfilt(butter(1,7000,'low',fs=SR,output='sos'),y)*e)
# --- strings
def ks(f,d,bright=.42,dec=.9965,pos=.17,seed=0,exc=None):
    N=SR/f;b=.5*(1-bright)+.02;n0=int(N-b);fr=N-b-n0;r=np.random.default_rng(seed+int(f*7));e=r.uniform(-1,1,int(N)+2);e=lfilter([1-.35],[1,-.35],e);x=np.zeros(int(d*SR));m=min(len(e),len(x));x[:m]=e[:m]
    q=int(pos*N);y=x.copy();y[q:]-=x[:-q] if q else 0
    t=np.convolve([1-fr,fr],[1-b,b])*dec;a=np.zeros(n0+4);a[0]=1;a[n0:n0+3]=-t
    return lfilter([1],a,y)
def oud(f,d=2.,v=1.,seed=0):
    x=ks(f*1.0012,d,.40,.9958,.13,seed)+ks(f*.9985,d,.36,.9955,.15,seed+5)*.85;k=T(d)[:len(x)];x=x+1.1*bp(x,95,190)+.9*bp(x,210,340)+.5*bp(x,380,620);x=lp(x,3600,1)
    c=bp(nz(int(.03*SR)),1200,4200)*np.exp(-T(.03)*150);x=norm(x);x[:len(c)]+=c*.10;return fade(x*np.minimum(1,(d-k)*8)*v*1.45,.001,.06)
def pizz(f,d=.6,v=1.,seed=0):
    x=ks(f,d,.22,.985,.3,seed)+.6*ks(f*1.003,d,.2,.984,.27,seed+3);k=T(d)[:len(x)];x=lp(x,2300)+.8*bp(x,180,420);return fade(norm(x)*np.exp(-k*3.4)*v,.002,.05)
def pad(fs,d,att=.8,rel=1.2,cut=1500,v=1.):
    k=T(d);o=np.zeros((len(k),2))
    for f in fs:
        for j,de in enumerate((-.006,-.0024,.0019,.0057)):
            ph=2*np.pi*(f*(1+de)*k+.0011*f/5*np.sin(2*np.pi*(.17+.05*j)*k+j)+rng.uniform());s=sum(np.sin(m*ph)/m*(1 if m%2 else .7) for m in range(1,9));o[:,j%2]+=s*.6;o[:,1-j%2]+=s*.25
    e=np.minimum(1,k/att)*np.clip((d-k)/rel,0,1);o=np.stack([lp(o[:,c],cut) for c in(0,1)],1)*(e**1.2)[:,None];return o/np.abs(o).max()*v
def bass(f,d,v=1.): k=T(d);return norm(np.tanh(1.4*np.sin(2*np.pi*f*k)+.35*np.sin(4*np.pi*f*k)))*np.minimum(1,k*90)*np.clip((d-k)*14,0,1)*v
def piano(f,d=2.6,v=1.,seed=0):
    k=T(d);B=.0004*(f/220)**.6;x=0
    for m in range(1,13):
        q=f*m*math.sqrt(1+B*m*m)
        if q>9000: break
        x=x+np.sin(2*np.pi*q*k+rng.uniform(0,6))*math.exp(-.42*(m-1))*(.75*np.exp(-k*(1.5+.55*m)*(f/220)**.4)+.25*np.exp(-k*(.45+.2*m)))
    x=norm(x);h=lp(nz(int(.05*SR)),900)*np.exp(-T(.05)*90);x[:len(h)]+=h*.06;return fade(lp(x,3400,1)*v,.002,.2)
# --- foley
def ring1(): # what you hear while calling
    k=T(.4);t=(np.sin(2*np.pi*400*k)+np.sin(2*np.pi*450*k))*.5*np.minimum(1,k*200)*np.clip((.4-k)*200,0,1);z=np.zeros(int(.2*SR));x=np.concatenate([t,z,t]);return bp(np.tanh(x*1.6),380,3000)
def step(kind='grit',seed=0):
    r=np.random.default_rng(seed);k=T(.26);x=lp(nz(k),180)*np.exp(-k*34)*1.2
    for _ in range(26 if kind=='grit' else 7):
        d=abs(r.normal(.03,.045));e=np.where(k>=d,np.exp(-np.clip(k-d,0,1)*r.uniform(160,520)),0);q=r.uniform(1500,5200);x=x+bp(nz(k),q,q*1.7)*e*r.uniform(.15,.75)
    if kind!='grit': x=x+bp(nz(k),700,2400)*np.exp(-k*80)*.9
    return norm(x)
def drip(f=1500):
    k=T(.22);x=np.sin(2*np.pi*(f*k+f*.9*k**2*3))*np.exp(-k*42)+.4*np.sin(2*np.pi*(f*1.9*k+f*2*k**2))*np.exp(-k*70);return norm(x+bp(nz(k),2500,7000)*np.exp(-k*220)*.12)
def tapsolid(): k=T(.12);return norm(np.sin(2*np.pi*1750*k)*np.exp(-k*170)+.7*np.sin(2*np.pi*2890*k)*np.exp(-k*210)+.6*np.sin(2*np.pi*4120*k)*np.exp(-k*260)+bp(nz(k),2500,9000)*np.exp(-k*380)*.8)
def taphollow(): k=T(.3);return norm(np.sin(2*np.pi*412*k)*np.exp(-k*32)+.6*np.sin(2*np.pi*655*k)*np.exp(-k*44)+.35*np.sin(2*np.pi*1190*k)*np.exp(-k*80)+bp(nz(k),900,4200)*np.exp(-k*240)*.5)
def click(f=2100,s=230): k=T(.06);return norm(np.sin(2*np.pi*f*k)*np.exp(-k*s)+bp(nz(k),2500,9500)*np.exp(-k*s*1.6)*.9)
def switch():
    k=T(.14);c=lambda d,v:np.where(k>=d,np.exp(-np.clip(k-d,0,1)*260),0)*v;return norm(bp(nz(k),1500,7500)*(c(0,.8)+c(.032,1))+np.sin(2*np.pi*740*k)*c(.032,.45)+np.sin(2*np.pi*1310*k)*c(.032,.25))
def shutter():
    k=T(.22);c=lambda d,s,v:np.where(k>=d,np.exp(-np.clip(k-d,0,1)*s),0)*v;return norm(bp(nz(k),1800,9000)*(c(0,190,1)+c(.055,120,.75)+c(.075,260,.8)))
def doorclose():
    k=T(.6);c=lambda d,s,v:np.where(k>=d,np.exp(-np.clip(k-d,0,1)*s),0)*v;return norm(lp(nz(k),420)*c(.07,20,2.6)+np.sin(2*np.pi*92*k)*c(.07,17,1.1)+bp(nz(k),1100,5200)*(c(0,190,.8)+c(.115,170,1.1)+c(.15,260,.6)))
def notif():
    k=T(.5);x=0
    for d,f in((0,1318.5),(.11,1760)): e=np.where(k>=d,np.exp(-np.clip(k-d,0,1)*13)*np.minimum(1,np.clip(k-d,0,1)*500),0);x=x+(np.sin(2*np.pi*f*k)+.25*np.sin(2*np.pi*f*2.01*k)+.1*np.sin(2*np.pi*f*3.02*k))*e
    return norm(x)
def pop(f=420): k=T(.09);return norm(np.sin(2*np.pi*(f*k+f*1.6*k*np.minimum(1,k*18)))*np.exp(-k*46)*np.minimum(1,k*900))
def marker(d=.5):
    k=T(d);x=bp(nz(k),1700,5200)*(0.55+.45*np.sin(2*np.pi*(11*k+1.5*np.sin(5*k))));return norm(x*np.minimum(1,k*40)*np.clip((d-k)*22,0,1))
def pour(d):
    k=T(d);x=bp(nz(k),420,2600)*.6+bp(nz(k),2600,8000)*.35;m=1+.35*lp(nz(k),9)*12;r=np.random.default_rng(3)
    for _ in range(int(d*34)):
        a=int(r.uniform(0,d-.06)*SR);f=r.uniform(500,1700);q=T(.05);x[a:a+len(q)]+=np.sin(2*np.pi*(f*q+f*4*q*q))*np.exp(-q*75)*r.uniform(.2,.9)
    return norm(x*np.clip(m,.4,1.7)*np.minimum(1,k*9)*np.clip((d-k)*5,0,1))
def crickets(d):
    k=T(d);x=0
    for f,r_,p in((4150,2.1,0),(4680,1.7,.3),(3890,2.6,.7)): g=((k*r_+p)%1<.42)*(.5+.5*np.sin(2*np.pi*31*k+p));x=x+np.sin(2*np.pi*f*k)*lp(g.astype(float),160)*.5
    return norm(x)
def zap(d=.5): k=T(d);x=bp(nz(k),3000,11000)*np.exp(-k*9)*.5+np.sin(2*np.pi*(240*k+900*k*k))*np.exp(-k*7)*.35+np.sign(np.sin(2*np.pi*100*k))*.08*np.exp(-k*3);return norm(x*np.minimum(1,k*120))
def real(n,t0,d,lo=70,hi=9500,fin=.25,fout=.35):
    p=n;r=subprocess.run(['ffmpeg','-v','error','-ss',str(t0),'-t',str(d),'-i',p,'-ac','2','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout;x=np.frombuffer(r,np.float32).reshape(-1,2).astype(float)
    x=np.stack([hp(lp(x[:,c],hi),lo) for c in(0,1)],1);n_=len(x);e=np.minimum(1,np.arange(n_)/SR/fin)*np.clip((n_-np.arange(n_))/SR/fout,0,1);x=x*e[:,None];return x/(np.sqrt((x**2).mean())+1e-9)*.1
N=dict(C=0,Cs=1,D=2,Ds=3,Eb=3,E=4,F=5,Fs=6,G=7,Gs=8,Ab=8,A=9,As=10,Bb=10,B=11)
def hz(s): 
    p=s.rstrip('0123456789');o=int(s[len(p):]);return 440*2**((N[p]+12*(o+1)-69)/12)
def khaleeji(m,t0,t1,B,db=-12,lvl=2,jg=True):
    """Gulf 2/4 beat; B = one beat; level 1 light .. 3 full with claps"""
    s=B/4;n=int(round((t1-t0)/s))
    for i in range(n):
        t=t0+i*s;j=i%8;h=rng.uniform(-.004,.004)
        if j in(0,3): m.add(doum(),t+h,db+1 if j==0 else db-2,-.1,'room',-14)
        if j==6: m.add(tak(),t+h,db-3,.18,'room',-12)
        if lvl>=2 and j in(2,5,7): m.add(ka(),t+h,db-13-(j==7)*2,.3,'room',-12)
        if lvl>=3 and j in(4,): m.add(clap(),t+h,db-6,-.25,'room',-9)
        if lvl>=3 and j==7: m.add(clap(),t+h,db-11,.35,'room',-9)
        if jg and lvl>=2 and j%2==1: m.add(shaker(),t+h,db-19,.45)
def master(m,out,tgt=-14.,tp=-1.4,tail=.35):
    x=m.out();n=int(tail*SR);x[-n:]*=np.linspace(1,0,n)[:,None]**1.3
    low=np.stack([lp(x[:,c],110) for c in(0,1)],1);x=x-low+low.mean(1,keepdims=True)*.50     # mono bass, lighter so it reads on phone speakers
    x=x+np.stack([bp(x[:,c],1100,4800,1) for c in(0,1)],1)*.62+np.stack([bp(x[:,c],170,420,1) for c in(0,1)],1)*.22
    x=x/(np.abs(x).max()+1e-9)
    # slow bus compressor
    e=np.sqrt(np.maximum(sosfilt(butter(1,9,'low',fs=SR,output='sos'),(x**2).mean(1)),1e-9));th=.16;g=np.where(e>th,(th/e)**.42,1.);x=x*g[:,None]
    import tempfile,os;from scipy.io import wavfile
    p=out+'.raw.wav';wavfile.write(p,SR,(np.clip(x/np.abs(x).max()*.9,-1,1)).astype(np.float32))
    def L(q): 
        r=subprocess.run(['ffmpeg','-hide_banner','-i',q,'-af','ebur128=peak=true','-f','null','-'],capture_output=True,text=True).stderr.split('Summary:')[1];return float(r.split('I:')[1].split()[0]),float(r.split('Peak:')[1].split()[0])
    g=0.
    for _ in range(4):
        subprocess.run(['ffmpeg','-v','error','-y','-i',p,'-af',f'volume={g:.2f}dB,alimiter=limit={10**((tp-.3)/20):.4f}:attack=4:release=90:level=false:asc=1','-ar','48000','-c:a','pcm_s24le',out],check=True);i,pk=L(out)
        if abs(i-tgt)<.25: break
        g+=tgt-i
    os.remove(p);print('audio',out.split('/')[-1],i,'LUFS',pk,'dB');return i

# ---------- film score: strings, low brass, big drums, choir, risers
R0=np.random.default_rng(77)
def saws(f,d,n=7,det=.006,vib=.0025,seed=0):
    r=np.random.default_rng(seed+int(f*10));k=T(d);o=np.zeros((len(k),2))
    for i in range(n):
        q=f*(1+det*(i-(n-1)/2)/((n-1)/2)*r.uniform(.7,1.1));ph=q*k+vib*q/(2*np.pi*5.2)*np.sin(2*np.pi*(5.2+r.uniform(-.5,.5))*k+r.uniform(0,6))+r.uniform(0,1);w=np.zeros(len(k));m=int(min(24,15000//q))
        for h in range(1,m+1): w+=np.sin(2*np.pi*h*ph)/h
        p=(i/(n-1)-.5)*1.5 if n>1 else 0;o[:,0]+=w*np.sqrt(.5-p*.5*.8);o[:,1]+=w*np.sqrt(.5+p*.5*.8)
    return o/np.abs(o).max()
def st(x,fn): return np.stack([fn(x[:,0]),fn(x[:,1])],1)
def strings(f,d,att=.35,rel=.5,cut=2600,seed=0):
    k=T(d);x=st(saws(f,d,7,.0055,.003,seed),lambda c:lp(hp(c,max(60,f*.7)),cut));e=np.minimum(1,k/att)**1.4*np.clip((d-k)/rel,0,1);return norm(x*e[:,None])
def spic(f,d=.19,seed=0):
    k=T(d);x=st(saws(f,d,5,.004,0,seed),lambda c:lp(hp(c,90),3400));n=bp(nz(k),1500,6000)*np.exp(-k*70)*.25;e=np.minimum(1,k/.006)*np.exp(-k*15);return norm(x*e[:,None]+n[:,None])
def brass(f,d,cut=1500,drive=2.2):
    k=T(d);x=saws(f,d,6,.004,.0012,3)*.8+saws(f*2,d,4,.004,.0012,4)*.35+.5*np.sin(2*np.pi*f*k)[:,None];sw=np.minimum(1,k/.22)*np.exp(-np.maximum(0,k-.25)*1.1/d*2.2);lo=st(x,lambda c:lp(c,320));hi=st(x,lambda c:lp(c,cut));y=lo*.75+(hi-lo)*(.25+.9*sw)[:,None];y=np.tanh(y*drive);e=np.minimum(1,k/.05)*np.clip((d-k)/min(.9,d*.5),0,1);return norm(y*e[:,None])
def taiko(f=62,d=1.5,v=1.):
    k=T(d);x=np.sin(2*np.pi*(f*k+1.4*(1-np.exp(-30*k))))*np.exp(-k*4.6)+.55*np.sin(2*np.pi*(f*1.62*k+.5*(1-np.exp(-40*k))))*np.exp(-k*8)+.35*np.sin(2*np.pi*f*2.35*k)*np.exp(-k*13)+lp(nz(k),2200)*np.exp(-k*46)*.9+bp(nz(k),180,900)*np.exp(-k*17)*.35;return norm(np.tanh(x*1.5))*v
def drums(m,t,db=-6,big=True):
    """a row of big drums played together"""
    for i,(f,p,dt) in enumerate(((56,0,0),(66,-.45,.006),(74,.45,.011))): m.add(taiko(f,1.7),t+dt,db-(0 if i==0 else 4),p,'hall',-7)
    if big: m.add(boom(41,2.6),t,db-3)
def choir(fs,d,att=1.,rel=1.2):
    k=T(d);o=np.zeros((len(k),2))
    for j,f in enumerate(fs):
        x=saws(f,d,6,.007,.006,20+j);y=sum(st(x,lambda c,a=a,b=b:bp(c,a,b,1))*g for a,b,g in((520,820,1.),(1000,1300,.55),(2500,2950,.22)));o+=y
    e=np.minimum(1,k/att)**1.3*np.clip((d-k)/rel,0,1);return norm(o*e[:,None])
def subdrop(d=1.6,a=92,b=30): k=T(d);f=b+(a-b)*np.exp(-k*3.2);return norm(np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-k*1.5)*np.minimum(1,k*200))
def revcym(d): k=T(d);x=np.stack([bp(nz(k),2600,13000),bp(nz(k),2600,13000)],1);return norm(x*(np.exp((k-d)*4.2/d)*np.clip((d-k)*60,0,1))[:,None])
def crash(d=2.6): k=T(d);x=np.stack([hp(nz(k),3200),hp(nz(k),3200)],1);return norm(x*(np.exp(-k*2.3)*np.minimum(1,k*400))[:,None])
def drone(f,d): k=T(d);x=saws(f,d,6,.004,.001,9);x=st(x,lambda c:lp(c,240))+.7*np.sin(2*np.pi*f*k)[:,None];e=np.minimum(1,k/.6)*np.clip((d-k)/.4,0,1)*(1+.18*np.sin(2*np.pi*.35*k));return norm(x*e[:,None])
def ost(m,t0,t1,B,notes,db=-12,acc=4,up=False,g0=0.,seed=0):
    """fast short string notes; g0 = how much quieter it starts (dB)"""
    n=int(round((t1-t0)/B))
    for i in range(n): f=hz(notes[i%len(notes)]);d_=db+(0 if i%acc==0 else -3.5)+g0*(1-i/max(1,n-1));m.add(spic(f,.2,i%3),t0+i*B,d_,-.25,'hall',-11);m.add(spic(f/2,.22,i%3),t0+i*B,d_-3,.25,'hall',-12)
