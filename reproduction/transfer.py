"""Exploratory reverse transfer. No measured check at the new peaks."""
import csv
from analysis import np, data, sample, cubique
def shape(r):
    rate,y=sample(r)
    x=np.log(rate)
    _,_,f=cubique(x,y)
    mid=x.mean()
    c=np.poly1d(np.polyfit(x-mid,f(x),3))
    peaks=[z.real for z in c.deriv().r if abs(z.imag)<1e-8 and c.deriv(2)(z.real)<0]
    assert len(peaks)==1
    t=peaks[0]
    return mid+t,c(t),-c.deriv(2)(t)/2,c[3]
def calc():
    out=[]
    for r in (8,32):
        m,h,a,b=shape(r)
        print(r,'peak, height, a, b',np.exp(m),h,a,b)
        if r==32:continue
        def g(z):return -a*z*z+b*z**3
        for n in [24857,50059,100603,201413]:
            rates,y=np.array(sorted((float(d['rate']),float(d['gain'])) for d in data if int(d['rank'])==8 and int(d['cycles'])==n)).T
            x=np.log(rates)
            for i in [1,2,0,3]:
                j=np.arange(4)!=i
                grid=np.linspace(x[j].min(),x[j].max(),20001)
                z=x[j,None]-grid
                off=y[j,None]-g(z)
                H=off.mean(0)
                rss=((off-H)**2).sum(0)
                k=np.argmin(rss)
                pred=H[k]+g(x[i]-grid[k])
                simple=g(x[i]-m)+(y[j]-g(x[j]-m)).mean()
                out.append(dict(cycles=n,held=int(round(1e6*rates[i])),peak_micro=round(1e6*np.exp(grid[k]),3),height=round(H[k],6),boundary=int(k==0 or k==len(grid)-1),observed=y[i],predicted=round(pred,6),error=round(pred-y[i],6),height_only_error=round(simple-y[i],6)))
    return out
if __name__=='__main__':
    rows=calc()
    with open('transfer.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for name,rates in [('inner',[100,300]),('outer',[40,600])]:
        group=[d for d in rows if d['held'] in rates]
        for col in ['error','height_only_error']:
            e=np.abs([d[col] for d in group])
            print(name,col,'MAE',e.mean(),'within .045',sum(e<=.045),'of',len(e))
