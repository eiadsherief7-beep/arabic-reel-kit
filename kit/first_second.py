"""Does the first second move?  python3 first_second.py reel.mp4 [more.mp4]
Most people leave in the first second when nothing changes. Under 1.5 = almost still, fix it. 1.5 to 3 = weak. Over 3 = good."""
import cv2,sys,numpy as np
for f in sys.argv[1:]:
    c=cv2.VideoCapture(f);p=None;d=[]
    for _ in range(46):
        ok,x=c.read()
        if not ok:break
        x=cv2.GaussianBlur(cv2.cvtColor(cv2.resize(x,(135,240),interpolation=cv2.INTER_AREA),6).astype(np.float32),(0,0),2)
        if p is not None:d.append(float(np.abs(x-p).mean()))
        p=x
    a=float(np.mean(d[:30]));e=next((i/30 for i in range(3,len(d)) if d[i]>4),None)
    print(f.split('/')[-1],f'movement {a:.1f}','GOOD' if a>3 else 'WEAK' if a>1.5 else 'ALMOST STILL, add "opening"',f'first big change at {e:.2f} s' if e else 'no big change in 1.5 s')
