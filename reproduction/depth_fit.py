"""Refit the seven-parameter corpus-size model and its perturbation ranges."""
from analysis import data,np,json
from fit import lm
def run():
    old=json.load(open("depth.json"))
    for rank in [8,32]:
        series=old[str(rank)]
        pts=series['points']
        assert sorted(pts)==sorted([[float(s[k]) for k in ['cycles','rate','gain']] for s in data if int(s['rank'])==rank])
        n,rate,y=np.array(pts).T
        L=np.log2(n/404125)
        x=np.log(rate)
        def model(p):
            u=x-p[0]-p[1]*L
            return p[2]+p[3]*L+np.exp(np.clip(p[6]*L,-3,3))*(-abs(p[4])*u**2+p[5]*u**3)
        def err(w):
            return lambda p:np.r_[(model(p)-w)/.022,p[1]/.3,p[6]/.5]
        start=np.array([np.log(.00015 if rank==8 else .000062),0,.87,.06,.05,0,-.1])
        p,_=lm(err(y),start)
        pred=model(p)
        sd=np.sqrt(np.sum((pred-y)**2)/(len(y)-7))
        q=np.random.default_rng(5)
        sims=np.array([lm(err(pred+q.normal(0,max(sd,.02),len(y))),p,25)[0] for _ in range(300)])
        print("Rank",rank,"residual scale",sd)
        for size in series['vitesse']:
            l=np.log2(int(size)/404125)
            estimate=np.exp(np.r_[p[0]+p[1]*l,np.quantile(sims[:,0]+sims[:,1]*l,[.025,.975])])
            print(size,np.round(estimate*1e6,2))
            assert np.allclose(estimate,series['vitesse'][size],atol=2e-7)
if __name__=="__main__":run()
