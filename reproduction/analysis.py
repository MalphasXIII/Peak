"""Reproduce the two rate selections from rounded training-log summaries."""
import csv,json
import numpy as np
from fit import cubique,cale,ve,dist,nm
data=list(csv.DictReader(open('sweep.csv')))
controls=json.load(open('forecast.json'))
def sample(r,role='fit'):
    return np.array(sorted((float(d['rate']),float(d['gain'])) for d in data if int(d['rank'])==r and d['role']==role)).T
def quadratic(x,y):
    X=x-x.mean()
    t=np.linspace(X.min()-.3,X.max()+.3,200)
    p=np.polyfit(X,y,2)
    a=nm(lambda b:dist(X,y,t,np.polyval(b,t),np.ptp(x)/np.ptp(y)).sum(),p,np.abs(p)*.1+.005)
    return lambda v:np.polyval(a,v-x.mean())
def main():
    np.seterr(under='ignore')
    rng=np.random.default_rng(11)
    noise=np.sqrt(np.mean(np.square([.846-.826,.657-.698,.864-.845]))/2)
    print('Single-run scale (pp)',noise)
    for r in (8,32):
        eta,y=sample(r); x=np.log(eta);n=len(y)
        c,h,f=cubique(x,y);p,q,t,par,v=cale(x,y,np.ptp(x)/np.ptp(y))
        sd=np.sqrt(np.sum((y-f(x))**2)/(n-4))
        z=controls[str(r)]
        t=t[(t>=x.min()-.15)&(t<=x.max()+.1)]
        forecast=np.interp(np.log(z['vitesse']),t,f(t))
        assert np.isclose(forecast,z['gain_prevu'],atol=1e-7)
        assert np.isclose(z['gain_mesure'],sample(r,'check')[1,0])
        print('Rank',r,'n',n,'cubic peak and height',np.exp(c),h,'check forecast',forecast,'error',z['gain_mesure']-forecast)
        print('residual scale',sd,'parabola, V and log midpoint',np.exp([p[0],q[0],(p[0]+q[0])/2]))
        print('vertical peak',np.exp(cubique(x,y,False)[0]))
        pred=[];peaks=[]
        for i in range(1,n-1):
            m=np.arange(n)!=i;a,b=x[m],y[m];u,_,fn=cubique(a,b)
            peaks.append(np.exp(u))
            pred.append([g(x[i])-y[i] for g in (quadratic(a,b),fn,ve(a,b)[0])])
        print('interior RMSE quadratic/cubic/V',np.sqrt(np.mean(np.square(pred),axis=0)), 'peak range',min(peaks),max(peaks))
        print('best grid gain',max(y),'check minus best',z['gain_mesure']-max(y))
        print('log-rate slopes from size model',np.exp(json.load(open('depth.json'))[str(r)]['pente']))
        boot=[cubique(x,y+rng.normal(0,max(sd,noise),n))[0] for _ in range(250)]
        print('250 perturbations',np.exp(np.percentile(boot,[2.5,97.5])),flush=True)
if __name__=='__main__':main()

def earlier():
    rate,y=sample(32)
    x=np.log(rate[2:]);y=y[2:]
    errors=[]
    for i in range(1,len(x)-1):
        m=np.arange(len(x))!=i;a,b=x[m],y[m]
        errors.append([f(x[i])-y[i] for f in (quadratic(a,b),cubique(a,b)[2],ve(a,b)[0])])
    print("16:38 rank 32 interior RMSE",np.sqrt(np.mean(np.square(errors),axis=0)))
if __name__=='__main__':earlier()
