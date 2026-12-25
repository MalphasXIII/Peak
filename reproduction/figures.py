from analysis import np,controls,data,sample,cubique,cale,json
from reportlab.pdfgen.canvas import Canvas
from math import log,exp
def start(name,h):
 global c,H
 H=h
 c=Canvas('figures/'+name+'.pdf',pagesize=(458,H),invariant=1)
 c.setTitle('Telescope-inspired tuning / '+name)
def tx(x,y,s,b=0,z=10,align=0,ink=0):
 c.setFillGray(ink);c.setFont(['Times-Roman','Times-Bold','Times-Italic'][b],z)
 [c.drawString,c.drawCentredString,c.drawRightString][align](x,H-y,str(s))
def line(x,y,u,v,w=.65,g=0):
 c.setStrokeGray(g);c.setLineWidth(w);c.line(x,H-y,u,H-v)
def box(x,y,w,h,g):
 c.setFillGray(g);c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def dot(x,y,r=2,g=0):
 c.setStrokeGray(0);c.setLineWidth(.85);c.setFillGray(g);c.circle(x,H-y,r,fill=1,stroke=1)
def path(pts,w=1,g=0,dash=()):
 c.setDash(list(dash));c.setLineWidth(w);c.setStrokeGray(g);t=c.beginPath()
 for i,(x,y) in enumerate(pts):(t.lineTo if i else t.moveTo)(x,H-y)
 c.drawPath(t);c.setDash([])
def band(pts,g):
 c.setFillGray(g);t=c.beginPath()
 for i,(x,y) in enumerate(pts):(t.lineTo if i else t.moveTo)(x,H-y)
 t.close();c.drawPath(t,fill=1,stroke=0)
def axis(i,r,ymin=.56,ymax=.97):
 l=27+229*i
 X=lambda v:l+190*log(v/(20 if r==8 else 5))/log(32 if r==8 else 64)
 Y=lambda y:20+111*(ymax-y)/(ymax-ymin)
 tx(l,11,'Rank '+str(r),1,11)
 for v in ([.6,.7,.8,.9] if ymin>.3 else [.2,.4,.6,.8]):
  line(l,Y(v),l+190,Y(v),.45,.78);tx(l-5,Y(v)+3,'%.1f'%v,0,9,2)
 for v in ([20,40,80,160,320,640] if r==8 else [5,10,20,40,80,160,320]):
  tx(X(v),143,v,0,9,1)
 line(l,131,l+190,131)
 return X,Y,l
start('forecast',175)
for i,r in enumerate([8,32]):
 X,Y,l=axis(i,r)
 a,b=sample(r);x=np.log(a);u,h,f=cubique(x,b)
 z=controls[str(r)]
 g=np.linspace(x.min(),x.max(),120)
 path([(X(exp(t)*1e6),Y(f(t))) for t in g],1.3)
 for e,y in zip(a,b):dot(X(e*1e6),Y(y))
 xe=X(z['vitesse']*1e6);ye=Y(z['gain_mesure'])
 path([(xe,ye),(xe,131)],.6,.4,[2,2]);dot(xe,ye,3.8,1)
 tx(l+190,11,'Check   +%.3f pp'%z['gain_mesure'],2,10,2)
tx(229,161,'Peak learning rate (millionths, log scale)',0,10,1)
tx(229,173,'Vertical axis: change in first-token acceptance (percentage points)',2,9,1)
c.save()
start('models',175)
for i,r in enumerate([8,32]):
 X,Y,l=axis(i,r)
 a,b=sample(r);x=np.log(a);u,h,f=cubique(x,b)
 p,q,t,pr,v=cale(x,b,np.ptp(x)/np.ptp(b))
 c.saveState();cp=c.beginPath();cp.rect(l,H-131,190,111);c.clipPath(cp,stroke=0)
 for y,g,d,w in [(pr,.35,[5,2],1),(v,.25,[1,2],1),(f(t),0,[],1.45)]:
  path([(X(exp(e)*1e6),Y(yy)) for e,yy in zip(t,y) if x.min()<=e<=x.max()],w,g,d)
 path([(X(exp(m[0])*1e6),Y(m[1])) for m in [p,q]],.8,.4)
 dot(X(exp((p[0]+q[0])/2)*1e6),Y((p[1]+q[1])/2),3.1,1)
 c.restoreState()
 for e,y in zip(a,b):dot(X(e*1e6),Y(y),1.85)
for i,(s,d) in enumerate([('Cubic',[]),('Quadratic',[5,2]),('Broken line',[1,2])]):
 x=46+97*i;path([(x,162),(x+18,162)],1,0,d);tx(x+23,165,s)
dot(351,162,3,1);tx(360,165,'Peak midpoint')
c.save()
start('depth',187)
M=json.load(open('depth.json'))
X=lambda v:34+402*log(v/25000)/log(400)
Y=lambda v:20+131*log(360/v)/log(18)
box(X(404125),20,436-X(404125),131,.95)
for r in [8,32]:
 m=M[str(r)]['vitesse']
 pts=[(X(float(k)),Y(1e6*a[1])) for k,a in m.items()]+[(X(float(k)),Y(1e6*a[2])) for k,a in reversed(list(m.items()))]
 band(pts,.82 if r==8 else .90)
for v in [25,50,100,200,300]:
 line(34,Y(v),436,Y(v),.4,.70);tx(28,Y(v)+3,v,0,9,2)
for r in [8,32]:
 m=M[str(r)]['vitesse'];pts=[(X(float(k)),Y(a[0]*1e6)) for k,a in m.items()]
 path(pts[:5],1.3);path(pts[4:],1.3,0,[4,3])
 for x,y in pts[:5]:dot(x,y,1.9)
 tx(45,pts[0][1]-7,'Rank '+str(r),1,10)
for k,s in zip(m,['25k','50k','100k','200k','404k','1M','10M']):tx(X(float(k)),165,s,0,9,1)
line(X(404125),18,X(404125),151,.8);tx(34,11,'Fitted rate (millionths)',1,10);tx(436,11,'Extrapolated',2,10,2)
tx(229,182,'Training corpus size (cycles, log scale)',0,10,1)
c.save()
start('sweep',175)
for i,r in enumerate([8,32]):
 X,Y,l=axis(i,r,.10,.98)
 for j,(n,d) in enumerate(zip([24857,50059,100603,201413,404125],[[1,2],[4,2],[5,1,1,1],[9,3],[]])):
  e=sorted((float(a['rate'])*1e6,float(a['gain'])) for a in data if int(a['rank'])==r and int(a['cycles'])==n and a['role'] in ('fit','depth'))
  xy=[(X(x),Y(y)) for x,y in e];path(xy,1.2,.14 if j<4 else 0,d)
  for x,y in xy:dot(x,y,1.9,int(j<4))
  u=32+83*j;path([(u,162),(u+19,162)],1,0,d);tx(u+23,165,['25k','50k','101k','201k','404k'][j])
c.save()
start('controls',108)
for i,r in enumerate([8,32]):
 y=33+36*i;tx(5,y+3,'Rank '+str(r),1)
 X=lambda v:90+(v-.50)*530
 z=controls[str(r)]
 for j,(lo,v,hi) in enumerate([(z['ic_mesure'][0],z['gain_mesure'],z['ic_mesure'][1]),[(.557,.755,.956),(.600,.792,.990)][i]]):
  a=y+j*11;line(X(lo),a,X(hi),a,1);dot(X(v),a,2.7,j);tx(456,a+3,'+%.3f'%v,0,9,2)
for v in [.5,.6,.7,.8,.9,1,1.1]:
 tx(X(v),101,'%.1f'%v,0,9,1)
line(90,89,408,89)
dot(93,10,2.7);tx(103,13,'Before export');dot(212,10,2.7,1);tx(222,13,'After original-precision export')
c.save()
