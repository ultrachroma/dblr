"""DEFAULT = single-pass parse + binary() + weight(). guided() refine is optional and NOT default (regressions on 8811/8663).
Face-parsing soft mask with TTA, guided-filter edge refinement, offset and feather controls."""
import cv2, numpy as np, os, onnxruntime as ort, torch
R=os.path.dirname(os.path.abspath(__file__)); ort.preload_dlls()
S=ort.InferenceSession(R+r"\weights\face_parsing\model.onnx",providers=["CUDAExecutionProvider","CPUExecutionProvider"]); NAME=S.get_inputs()[0].name
FACE=[1,2,3,4,5,6,7,10,11,12]
def _run(rgb,size,flip):
    x=cv2.resize(rgb,(size,size),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    if flip: x=x[:,::-1]
    x=((x-[0.485,0.456,0.406])/[0.229,0.224,0.225]).transpose(2,0,1)[None].astype(np.float32)
    lg=S.run(None,{NAME:np.ascontiguousarray(x)})[0][0]; lg=np.exp(lg-lg.max(0)); p=lg/lg.sum(0)
    pf=p[FACE].sum(0)
    if flip: pf=pf[:,::-1]
    return cv2.resize(np.ascontiguousarray(pf),(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_LINEAR)
def prob(bgr,sizes=(512,),flip=False):  # DEFAULT = single pass (USER 2026-11-10). TTA: sizes=(512,768,1024), flip=True
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB); ps=[_run(rgb,s,f) for s in sizes for f in ((False,True) if flip else (False,))]
    return np.mean(ps,0).astype(np.float32)
def guided(p,guide,r=12,eps=2e-3):
    g=cv2.cvtColor(guide,cv2.COLOR_BGR2GRAY).astype(np.float32)/255; k=(2*r+1,2*r+1); bf=lambda a:cv2.boxFilter(a,-1,k)
    mg,mp=bf(g),bf(p); cov=bf(g*p)-mg*mp; var=bf(g*g)-mg*mg; a=cov/(var+eps); b=mp-a*mg
    return np.clip(bf(a)*g+bf(b),0,1)
def binary(p,thr=0.5):
    m=(p>thr).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((25,25),np.uint8))
    n,cc,st,_=cv2.connectedComponentsWithStats(m); k=np.zeros_like(m)
    for i in range(1,n):
        if st[i,4]>0.15*st[1:,4].max(): k[cc==i]=1
    return k
def weight(m,offset=0,feather=12):
    """m binary. offset px: +grow / -shrink the boundary. feather px: total width of the linear->smooth ramp centred on the shifted boundary."""
    sd=cv2.distanceTransform(m,cv2.DIST_L2,5)-cv2.distanceTransform(1-m,cv2.DIST_L2,5)  # +inside / -outside
    t=np.clip((sd+offset)/max(feather,1e-3)+0.5,0,1); return (t*t*(3-2*t)).astype(np.float32)
