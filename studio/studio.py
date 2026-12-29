"""Cut-out -> studio card: clean edge, common floor, soft baked reflection."""
import cv2
import numpy as np
def load(f):
    a=cv2.imread(f,cv2.IMREAD_UNCHANGED)
    return a if a.shape[2]==4 else None
def clean(a):
    al=a[...,3];al=np.where(al<24,0,al).astype(np.uint8)
    # drop specks: keep components over 0.4% of the largest
    n,lab,st,_=cv2.connectedComponentsWithStats((al>60).astype(np.uint8),connectivity=8)
    if n<2:return None
    big=st[1:,4].max();keep=np.zeros(n,bool);keep[1:]=st[1:,4]>big*.004
    m=cv2.dilate(keep[lab].astype(np.uint8),np.ones((5,5),np.uint8));al=al*m
    # pull the matte in past the white fringe
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5));e=cv2.erode(al,k);e=cv2.GaussianBlur(e,(0,0),.9)
    # recolour the last pixels from inside the object
    core=(cv2.erode(al,np.ones((9,9),np.uint8))>245).astype(np.float32);w=cv2.GaussianBlur(core,(0,0),3)[...,None]
    c=cv2.GaussianBlur(a[...,:3].astype(np.float32)*core[...,None],(0,0),3)/np.maximum(w,1e-3)
    ring=np.clip((255-cv2.erode(al,np.ones((7,7),np.uint8)).astype(np.float32))/255,0,1)[...,None]*(w>.02)*.85
    rgb=a[...,:3]*(1-ring)+c*ring
    o=np.dstack([rgb.clip(0,255).astype(np.uint8),e]);ys,xs=np.where(e>40)
    return o[ys.min():ys.max()+1,xs.min():xs.max()+1]
def place(o,W,H,mw=.80,mh=.66,floor=.80,refl=True):
    h,w=o.shape[:2];s=min(W*mw/w,H*mh/h);nw,nh=max(1,round(w*s)),max(1,round(h*s))
    p=o.astype(np.float32);p[...,:3]*=p[...,3:]/255
    p=cv2.resize(p,(nw,nh),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LANCZOS4).clip(0,255)
    C=np.zeros((H,W,4),np.float32);x=(W-nw)//2;y=round(H*floor)-nh
    if refl:
        rh=min(int(nh*.3),H-y-nh);r=p[::-1][:rh].copy();r=cv2.GaussianBlur(r,(0,0),W/420)
        r*=(np.linspace(1,0,rh)**1.7*.30)[:,None,None];C[y+nh:y+nh+rh,x:x+nw]=r
        # contact shadow keeps the base from floating
        sh=np.zeros((H,W),np.float32);cv2.ellipse(sh,(W//2,y+nh),(int(nw*.49),max(2,int(H*.008))),0,0,360,1,-1);sh=cv2.GaussianBlur(sh,(0,0),W/130)*.75
        C[...,:3]*=(1-sh[...,None]);C[...,3]=255*(1-(1-C[...,3]/255)*(1-sh))
    a=p[...,3:]/255;R=C[y:y+nh,x:x+nw];C[y:y+nh,x:x+nw]=p+R*(1-a)
    A=C[...,3:];C[...,:3]=np.where(A>0,C[...,:3]*255/np.maximum(A,1),0)
    return C.clip(0,255).astype(np.uint8)
def solid(a):
    """Close see-through patches the old background removal left inside a box or
    bottle. Only where the photo's own colour survives; real gaps stay open."""
    a=a.copy();al=a[...,3];m=cv2.morphologyEx((al>60).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    e=cv2.erode(m,np.ones((9,9),np.uint8))*(al>24).astype(np.uint8)
    a[...,3]=np.maximum(al,cv2.GaussianBlur(e*255,(0,0),1.2)*(al>24));return a
