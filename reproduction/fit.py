"""Numerical routines used in the original campaign. NumPy only."""
import numpy as np
def dist(x,y,cx,cy,ech):
    if ech==0: return (np.interp(x,cx,cy)-y)**2
    X,Y=x/ech,cx/ech; a=np.stack([Y[:-1],cy[:-1]],1); b=np.stack([Y[1:],cy[1:]],1); p=np.stack([X,y],1)[:,None]; d=b-a; t=np.clip(((p-a)*d).sum(-1)/(d*d).sum(-1),0,1); return ((a+t[...,None]*d-p)**2).sum(-1).min(1)
def nm(f,p,s):
    S=[np.array(p,float)]+[np.array(p,float)+np.eye(len(p))[i]*s[i] for i in range(len(p))]; F=[f(q) for q in S]
    for _ in range(500):
        o=np.argsort(F); S=[S[i] for i in o]; F=[F[i] for i in o]; m=np.mean(S[:-1],0); r=2*m-S[-1]; fr=f(r)
        if fr<F[0]: e=3*m-2*S[-1]; fe=f(e); S[-1],F[-1]=(e,fe) if fe<fr else (r,fr)
        elif fr<F[-2]: S[-1],F[-1]=r,fr
        else:
            c=(m+S[-1])/2; fc=f(c)
            if fc<F[-1]: S[-1],F[-1]=c,fc
            else: S=[S[0]]+[(S[0]+q)/2 for q in S[1:]]; F=[F[0]]+[f(q) for q in S[1:]]
    return S[int(np.argmin(F))]
def cale(x,y,ech):
    t=np.linspace(x.min()-.6,x.max()+.6,160); a,b,c=np.polyfit(x,y,2); P=lambda p:p[1]-np.exp(p[2])*(t-p[0])**2; f=lambda p:dist(x,y,t,P(p),ech).sum(); p=nm(f,[-b/2/a,c-b*b/4/a,np.log(-a)],[.2,.02,.2])
    V=lambda q:q[1]-np.where(t<q[0],np.exp(q[2])*(q[0]-t),np.exp(q[3])*(t-q[0])); h=lambda q:dist(x,y,t,V(q),ech).sum()+(9 if not x.min()+.15<q[0]<x.max()-.15 else 0)
    Q=[nm(h,[m,y.max(),np.log(.05),np.log(.2)],[.15,.02,.4,.4]) for m in np.quantile(x,[.35,.5,.65,.8])]; q=min(Q,key=h); return p,q,t,P(p),V(q)
def cubique(x,y,perp=True):
    c0=x.mean(); X=x-c0; p=np.polyfit(X,y,3); t=np.linspace(x.min()-.3,x.max()+.3,200)-c0
    if perp: e=np.ptp(x)/np.ptp(y); p=nm(lambda q:dist(X,y,t,np.polyval(q,t),e).sum(),p,np.abs(p)*.1+.005)
    g=np.linspace(X.min(),X.max(),2000); u=np.polyval(p,g); return float(g[u.argmax()]+c0),float(u.max()),lambda z:np.polyval(p,z-c0)
def lm(f,p,n=60):
    lam=1e-2; r=f(p); 
    for _ in range(n):
        J=np.stack([(f(p+np.eye(len(p))[i]*1e-5)-r)/1e-5 for i in range(len(p))],1); A=J.T@J; d=np.linalg.solve(A+lam*np.diag(np.diag(A)+1e-9),-J.T@r); q=p+d; t=f(q)
        if np.isfinite(t).all() and (t**2).sum()<(r**2).sum(): p,r,lam=q,t,lam/3
        else: lam*=4
        if lam>1e9: break
    return p,r
def ve(x,y):
    B=(9,)
    for m in np.linspace(x.min()+.15,x.max()-.15,150):
        A=np.stack([np.ones_like(x),np.minimum(x-m,0),np.maximum(x-m,0)],1); p=np.linalg.lstsq(A,y,rcond=None)[0]; e=((A@p-y)**2).sum()
        if e<B[0]: B=(e,m,p)
    _,m,p=B; return (lambda z:p[0]+p[1]*np.minimum(z-m,0)+p[2]*np.maximum(z-m,0)),m,p[0]
