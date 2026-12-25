"""Statistiques pour la reecriture de PEAK. Tout est calcule a partir des gains deja mesures ; les parties simulees le disent. usage: python risk.py"""
import re,sys,json,glob,pathlib,itertools,numpy as np
np.seterr(all="ignore"); H=pathlib.Path(__file__).resolve().parent;
import csv
R={}; exported={}; SIG=.0202; S={}
for row in csv.DictReader(open(H/'measurements.csv')):
    r=int(row['rank']); v=int(row['rate_millionths']); size=int(row['training_cycles'])
    if row['gain_after_export_pp']:exported[r,v]=float(row['gain_after_export_pp'])
    if size==404125 and row['role']!='used by both figures':continue
    key={24857:'0.0625',50059:'0.125',100603:'p0',201413:'p1',404125:'tout'}[size]
    R[r,('%0.6e'%(v*1e-6)).replace('00000e','e').replace('.0e','e').replace('e-0','e-'),key]=(v,size,float(row['gain_before_export_pp']))
def fit(x,y,d=3): return np.polynomial.Polynomial.fit(x,y,d)
def som(p,a,b,n=1500): g=np.linspace(a,b,n); u=p(g); i=u.argmax(); return g[i],u[i]
def pr(*a): print(*a,flush=True)
REF={8:(np.log(151.96e-6),.89755,.10396,-.04206),32:(np.log(61.60e-6),.87060,.05389,-.01169)}  # formes gelees du papier, tableau 4
CH={8:1.5e-4,32:6.2e-5}; ME={8:1.7e-4,32:5.5e-5}
def sh(r,z): _,_,a,b=REF[r]; return -a*z**2+b*z**3
for r in(8,32):
    K=sorted((float(k[1]),v[2],v[0]) for k,v in R.items() if k[0]==r and k[2]=="tout" and not(r==8 and k[1]=="2e-5")); x=np.log([k[0] for k in K]); y=np.array([k[1] for k in K]); q=np.random.default_rng(1); s={}
    pr("\n===== rang",r,"|",len(K),"points")
    # A. perte selon l'erreur de vitesse
    s["perte"]={f:[float(-sh(r,-np.log(f))),float(-sh(r,np.log(f)))] for f in(1.1,1.25,1.5,2,3)}; pr("A perte si erreur d'un facteur (trop lent, trop rapide)",{k:[round(z,4) for z in v] for k,v in s["perte"].items()})
    # B. risque : courbes plausibles, regret de chaque vitesse
    p=fit(x,y); sd=max(SIG,np.sqrt(((p(x)-y)**2).sum()/(len(x)-4))); g=np.linspace(x[0],x[-1],600); C=np.array([fit(x,p(x)+q.normal(0,sd,len(x)))(g) for _ in range(4000)]); RG=C.max(1,keepdims=True)-C; E=RG.mean(0); W=np.percentile(RG,95,0); f=lambda v,A:float(np.interp(np.log(v),g,A)); mi,mw=np.exp(g[E.argmin()]),np.exp(g[W.argmin()])
    s["risque"]={n:[v,f(v,E),f(v,W)] for n,v in(("retenue",CH[r]),("meilleur essai",ME[r]),("risque moyen minimal",mi),("pire cas minimal",mw))}; pr("B vitesse, regret moyen, regret 95 % (simule)",{k:["%.3g"%v[0],"%.4f"%v[1],"%.4f"%v[2]] for k,v in s["risque"].items()}); ok=g[W<=.045]; s["zone_sure"]=[float(np.exp(ok[0])),float(np.exp(ok[-1]))] if len(ok) else None; pr("  zone ou la perte reste sous 0,045 a 95 % :",s["zone_sure"])
    # C. malediction du vainqueur : meilleur essai d'une grille bruitee
    t=p(x); Y=t+q.normal(0,SIG,(20000,len(x))); i=Y.argmax(1); s["vainqueur"]=[float((Y.max(1)-t[i]).mean()),float((t.max()-t[i]).mean()),float(np.mean(Y.max(1)>t[i]))]; ph=np.array([p_.max() for p_ in ()]) 
    B=[]; 
    for w in Y[:4000]: c=fit(x,w); a,h=som(c,x[0],x[-1],400); B.append((h-p(a),p(g).max()-p(a)))
    B=np.array(B); s["courbe_biais"]=[float(B[:,0].mean()),float(B[:,1].mean())]; pr("C surestimation : meilleur essai %+.4f (regret %.4f, surestime dans %.0f %% des cas) ; sommet de courbe %+.4f (regret %.4f)"%(s["vainqueur"][0],s["vainqueur"][1],100*s["vainqueur"][2],*s["courbe_biais"]))
    # D. apres export
    G={v:exported[r,n] for v,_,n in K}; vv=exported[r,round(CH[r]*1e6)]; ye=np.array([G[k[0]] for k in K]); pe=fit(x,ye); ae,he=som(pe,x[0],x[-1]); se=np.sqrt(((pe(x)-ye)**2).sum()/(len(x)-4)); BE=np.exp([som(fit(x,pe(x)+q.normal(0,max(se,SIG),len(x))),x[0],x[-1],500)[0] for _ in range(1500)]); lo=np.array([y[k]-ye[k] for k in range(len(x))])
    s["export"]=dict(sommet=float(np.exp(ae)),ic=[float(z) for z in np.percentile(BE,[2.5,97.5])],gain=float(he),residu=float(se),prevu_a_la_vitesse_retenue=float(pe(np.log(CH[r]))),mesure=vv,perte_moyenne=float(lo.mean()),perte_ecart_type=float(lo.std(ddof=1)),valeurs={"%g"%k:v for k,v in G.items()}); pr("D export : sommet %.3g [%.3g ; %.3g] gain %.3f residu %.3f | a la vitesse retenue courbe %.3f mesure %.3f | perte a l'arrondi %.3f +- %.3f"%(np.exp(ae),*s["export"]["ic"],he,se,s["export"]["prevu_a_la_vitesse_retenue"],vv,lo.mean(),lo.std(ddof=1)))
    S[r]=s
# E. meme budget, verite = cubique ajustee ; grille de n vitesses log-regulieres sur la meme plage, decalage aleatoire
pr("\n===== E budget egal (simule) : regret moyen / 95 %"); S["budget"]={}
for r in(8,32):
    K=sorted((float(k[1]),v[2]) for k,v in R.items() if k[0]==r and k[2]=="tout" and not(r==8 and k[1]=="2e-5")); x=np.log([k[0] for k in K]); T=fit(x,np.array([k[1] for k in K])); a,b=x[0],x[-1]; top=som(T,a,b)[1]; q=np.random.default_rng(2)
    for n in(4,5,6,8,11):
        A={"meilleur essai":[],"parabole":[],"degre 3":[]}
        for _ in range(4000):
            h=(b-a)/n; X=a+h*(np.arange(n)+q.random()); Y=T(X)+q.normal(0,SIG,n); A["meilleur essai"].append(top-T(X[Y.argmax()]))
            for nom,d in(("parabole",2),("degre 3",3)):
                if n>d+1 or(n==d+1 and d==2): A[nom].append(top-T(som(fit(X,Y,d),X[0],X[-1],300)[0]))
        S["budget"][f"{r}/{n}"]={k:[float(np.mean(v)),float(np.percentile(v,95))] for k,v in A.items() if v}; pr("rang",r,"essais",n,{k:"%.4f / %.4f"%(np.mean(v),np.percentile(v,95)) for k,v in A.items() if v})

Z=np.linspace(-3,3,3001)
def recale(X,Y,r):
    m=np.linspace(X.min(),X.max(),1201); h=Y[None]-sh(r,X[None]-m[:,None]); e=h.var(1); i=e.argmin(); return m[i],h[i].mean(),np.sqrt(e[i]*3)
pr("===== E bis. robustesse : autre forme vraie, autre bruit (simule), 5 essais")
S["robuste"]={}
for r in(8,32):
    K=sorted((float(k[1]),v[2]) for k,v in R.items() if k[0]==r and k[2]=="tout" and not(r==8 and k[1]=="2e-5")); x=np.log([k[0] for k in K]); y=np.array([k[1] for k in K]); a,b=x[0],x[-1]; Be=(9,)
    for m in np.linspace(a+.3,b-.3,200):
        A=np.stack([np.ones_like(x),np.minimum(x-m,0),np.maximum(x-m,0)],1); c=np.linalg.lstsq(A,y,rcond=None)[0]; e=((A@c-y)**2).sum()
        if e<Be[0]: Be=(e,m,c)
    _,m,c=Be; V=lambda z:c[0]+c[1]*np.minimum(z-m,0)+c[2]*np.maximum(z-m,0); q=np.random.default_rng(4)
    for nt,T in(("degre 3",fit(x,y)),("parabole",fit(x,y,2)),("V",V)):
        top=T(np.linspace(a,b,3000)).max()
        for sg in(.02,.04):
            A={"meilleur de 5":[],"meilleur de 11":[],"parabole, 5":[],"degre 3, 5":[]}
            for _ in range(2500):
                for n in(5,11):
                    X=a+(b-a)/n*(np.arange(n)+q.random()); Y=T(X)+q.normal(0,sg,n); A[f"meilleur de {n}"].append(top-T(X[Y.argmax()]))
                    if n==5:
                        for d,nm_ in((2,"parabole, 5"),(3,"degre 3, 5")): A[nm_].append(top-T(som(fit(X,Y,d),X[0],X[-1],300)[0]))
            S["robuste"][f"{r}/{nt}/{sg}"]={k:[float(np.mean(v)),float(np.percentile(v,95))] for k,v in A.items()}; pr("rang",r,"verite",nt,"bruit",sg,{k:"%.4f / %.4f"%(np.mean(v),np.percentile(v,95)) for k,v in A.items()})
pr("\n===== F. recalages retrospectifs, forme gelee, trois points locaux (reel)"); S["recal_reel"]=[]
P=json.load(open(H/"depth.json"))
for r,Vv in((8,("4e-5","1e-4","3e-4")),(32,("4e-5","7.5e-5","1.5e-4"))):
    for qn,N in(("0.0625",24857),("0.125",50059),("p0",100603),("p1",201413)):
        X=np.log([float(v) for v in Vv]); Y=np.array([R[r,v,qn][2] for v in Vv]); m,h,rs=recale(X,Y,r); j=P[str(r)]["p"]; mj=j[0]+j[1]*np.log2(N/404125); lo=-sh(r,np.log(CH[r])-m); S["recal_reel"].append([r,N,float(np.exp(m)),float(h),float(rs),float(np.exp(mj)),float(lo)]); pr("rang",r,N,"sommet recale %.3g, hauteur %.3f, residu %.3f | modele joint %.3g | perte prevue si on garde l'ancienne vitesse %.4f"%(np.exp(m),h,rs,np.exp(mj),lo))
pr("\n===== G. protocole propose : 1/2, 1, 2 fois l'ancienne vitesse (simule), regret moyen / 95 %"); S["protocole"]={}
for r in(8,32):
    q=np.random.default_rng(6); mu,_,a0,b0=REF[r]; X=np.log(CH[r])+np.log([.5,1,2])
    for cou in(.5,1,2):
        for der in(1,1.25,1.5,2,.8,.667,.5):
            t=np.log(CH[r])+np.log(der); T=lambda z:cou*sh(r,z-t); A={"garder":[],"3 points, forme gelee":[],"parabole libre":[],"meilleur des 3":[]}; ok=[]
            for _ in range(1500):
                Y=T(X)+q.normal(0,SIG,3); m,h,_=recale(X,Y,r); A["garder"].append(-T(np.log(CH[r]))); A["3 points, forme gelee"].append(-T(m)); A["meilleur des 3"].append(-T(X[Y.argmax()])); A["parabole libre"].append(-T(som(fit(X,Y,2),X[0],X[-1],200)[0])); ok.append(abs(T(m)+q.normal(0,SIG)-h)<=.045)
            S["protocole"][f"{r}/{cou}/{der}"]={k:[float(np.mean(v)),float(np.percentile(v,95))] for k,v in A.items()}|{"controle reussi":float(np.mean(ok))}
            pr("rang",r,"courbure x%g derive x%g"%(cou,der),{k:"%.4f / %.4f"%(np.mean(v),np.percentile(v,95)) for k,v in A.items()},"controle %.2f"%np.mean(ok))
pr("\n===== H. loi : combien de doublements avant de recaler ?"); S["loi"]={}
for r in(8,32):
    b=P[str(r)]["pente"]; L={}
    for nom,bb in zip(("estimee","basse","haute"),b):
        for seuil in(.01,.02,.045): k=np.linspace(0,60,60001); l=-sh(r,-bb*k); i=np.argmax(l>seuil); L[f"{nom}/{seuil}"]=float(k[i]) if l[i]>seuil else None
        L[f"{nom}/perte 1M"]=float(-sh(r,-bb*np.log2(1e6/404125))); L[f"{nom}/perte 10M"]=float(-sh(r,-bb*np.log2(1e7/404125)))
    S["loi"][r]=L; pr("rang",r,"pente",np.round(np.exp(b),3),{k:(round(v,4) if v is not None else None) for k,v in L.items()})
S={str(k):v for k,v in S.items()}
q=np.random.default_rng(11); chi=q.chisquare(3,400000); lo,hi=SIG*np.sqrt(3/np.percentile(chi,[97.5,2.5])); pr("bruit d'un essai %.4f, 95 %% [%.4f ; %.4f] (trois paires)"%(SIG,lo,hi)); S["bruit"]=[SIG,lo,hi]
def rec(X,Y,r):
    m=np.linspace(X.min(),X.max(),1201); h=Y[None]-sh(r,X[None]-m[:,None]); e=h.var(1); i=e.argmin(); return m[i],h[i].mean(),e[i]*len(X)
QT=("0.0625","0.125","p0","p1"); V8=("4e-5","1e-4","3e-4","6e-4"); V32=("4e-5","7.5e-5","1.5e-4")
def jeu(r,V,f=lambda r,X,q_:None):
    T=[]
    for qn in QT: X=np.log([float(v) for v in V]); T.append((X,np.array([R[r,v,qn][2] for v in V])))
    return T
for nom,LL in(("rang 8, 40/100/300",[(8,V8[:3])]),("rang 32, 40/75/150",[(32,V32)]),("les deux, locaux",[(8,V8[:3]),(32,V32)]),("rang 8 avec 600",[(8,V8)])):
    A=B=0;n1=n2=0;SM=np.zeros(1500);SK=np.zeros(1500)
    for r,V in LL:
        for X,Y in jeu(r,V):
            A+=rec(X,Y,r)[2]; h=Y-sh(r,X-REF[r][0]); B+=h.var()*len(X); n1+=len(X)-2; n2+=len(X)-1
            for s in range(1500): y=sh(r,X-REF[r][0])+q.normal(0,SIG,len(X)); SM[s]+=rec(X,y,r)[2]; hh=y-sh(r,X-REF[r][0]); SK[s]+=hh.var()*len(X)
    p1,p2=np.mean(SM>=A),np.mean(SK>=B); S.setdefault("forme",{})[nom]=dict(sse_recale=A,p_recale=p1,sse_fixe=B,p_fixe=p2,bruit_recale=float(np.sqrt(A/SM.mean())*SIG),bruit_fixe=float(np.sqrt(B/SK.mean())*SIG)); pr(nom,"| forme gelee, sommet libre : bruit equivalent %.3f, p %.3f | sommet fixe : bruit equivalent %.3f, p %.3f"%(np.sqrt(A/SM.mean())*SIG,p1,np.sqrt(B/SK.mean())*SIG,p2))
# points caches interieurs : attendu si la forme etait exacte
E=[];
for X,Y in jeu(8,V8):
    for j in(1,2): k=np.arange(4)!=j; m,h,_=rec(X[k],Y[k],8); E.append(h+sh(8,X[j]-m)-Y[j])
pr("points caches interieurs reels : erreur moyenne %.4f, dans 0,045 : %d/8"%(np.mean(np.abs(E)),sum(np.abs(E)<=.045)))
for sg in(.0202,.04):
    C=[];M=[]
    for _ in range(400):
        e=[]
        for X,Y in jeu(8,V8):
            y=sh(8,X-REF[8][0])+q.normal(0,sg,4)
            for j in(1,2): k=np.arange(4)!=j; m,h,_=rec(X[k],y[k],8); e.append(h+sh(8,X[j]-m)-y[j])
        C.append(sum(np.abs(e)<=.045)); M.append(np.mean(np.abs(e)))
    pr("  attendu forme exacte, bruit",sg,": erreur moyenne %.4f, reussites %.1f/8, proba d'en avoir 3 ou moins %.3f"%(np.mean(M),np.mean(C),np.mean(np.array(C)<=3))); S["forme"][f"attendu {sg}"]=[np.mean(M),np.mean(C),np.mean(np.array(C)<=3)]
# export : malediction du vainqueur sur le +0.790
K={r:sorted((float(k[1]),v[2]) for k,v in R.items() if k[0]==r and k[2]=="tout" and not(r==8 and k[1]=="2e-5")) for r in(8,32)}
for r in(8,32):
    ex={float(k):v for k,v in S[str(r)]["export"]["valeurs"].items()}; x=np.log([k[0] for k in K[r]]); ye=np.array([ex[k[0]] for k in K[r]]); pe=fit(x,ye); i=ye.argmax(); pr("rang",r,"meilleur essai exporte %.3g mesure %.3f, courbe %.3f ; vitesse retenue courbe %.3f, ecart courbe %.4f"%(np.exp(x[i]),ye[i],pe(x[i]),pe(np.log(CH[r])),pe(x[i])-pe(np.log(CH[r]))))
json.dump(S,open(H/"risk-results.json","w"),indent=1,default=float)
# Recreate the archived display data using the original simulation stream.
FR=["rank,rate_millionths,fitted_gain_pp,expected_loss_pp,loss_95th_percentile_pp"]
for r in (8,32):
    x=np.log([k[0] for k in K[r]]); y=np.array([k[1] for k in K[r]]); p=fit(x,y); sd=max(SIG,np.sqrt(((p(x)-y)**2).sum()/(len(x)-4))); g=np.linspace(x[0],x[-1],400); C=np.array([fit(x,p(x)+q.normal(0,sd,len(x)))(g) for _ in range(3000)]); L=C.max(1,keepdims=True)-C
    FR+=[f"{r},{np.exp(u)*1e6:.4f},{p(u):.5f},{m_:.5f},{c_:.5f}" for u,m_,c_ in zip(g,L.mean(0),np.percentile(L,95,0))]
(H/"data-fig-risk.csv").write_text("\n".join(FR)+"\n")
B=["rank,runs,method,mean_loss_pp,loss_95th_percentile_pp,shown_in_figure"]
for k,v in S["budget"].items():
    for m_,z in v.items(): B.append(",".join([*k.split("/"),{"meilleur essai":"best observed run","parabole":"quadratic peak","degre 3":"cubic peak"}[m_],"%.5f"%z[0],"%.5f"%z[1],"no" if m_=="parabole" else "yes"]))
(H/"data-fig-budget.csv").write_text("\n".join(B)+"\n")
