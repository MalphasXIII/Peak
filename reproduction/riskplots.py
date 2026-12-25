from reportlab.pdfgen.canvas import Canvas
from math import log
import csv
for risk in (True,False):
 H=170
 c=Canvas('figures/'+('risk' if risk else 'budget')+'.pdf',pagesize=(458,H),invariant=1)
 c.setTitle('PEAK / simulated '+('regret' if risk else 'budget'))
 def label(x,y,t,b=0):
  c.setFont('Times-Bold' if b else 'Times-Roman',10 if b else 9)
  c.drawCentredString(x,H-y,str(t))
 def path(pts,i=0):
  c.setDash([[],[4,2],[1,2]][i]);c.setLineWidth(1.15);c.setStrokeGray(.22 if i else 0)
  p=c.beginPath();p.moveTo(pts[0][0],H-pts[0][1])
  for x,y in pts[1:]:p.lineTo(x,H-y)
  c.drawPath(p);c.setDash([])
 for j,r in enumerate([8,32]):
  l=32+227*j
  data=[d for d in csv.DictReader(open('data-fig-'+('risk' if risk else 'budget')+'.csv')) if int(d['rank'])==r]
  a,b=((40,600) if r==8 else (5,300)) if risk else (4,11)
  X=lambda x:l+185*(log(x/a)/log(b/a) if risk else (x-a)/(b-a))
  Y=lambda y:126-101*y/(.155 if risk else .033)
  label(l+93,12,'Rank '+str(r),1)
  for v in ([0,.045,.10,.15] if risk else [0,.01,.02,.03]):
   c.setStrokeGray(.74);c.setLineWidth(.5);c.line(l,H-Y(v),l+185,H-Y(v));label(l-16,Y(v)+3,'%g'%v)
  for v in (([40,80,160,320,600] if r==8 else [5,10,20,40,80,160,300]) if risk else [4,5,6,8,11]):label(X(v),138,v)
  c.saveState();cp=c.beginPath();cp.rect(l,H-128,186,106);c.clipPath(cp,stroke=0)
  if risk:
   for i,k in enumerate(['loss_95th_percentile_pp','expected_loss_pp']):
    path([(X(float(t['rate_millionths'])),Y(float(t[k]))) for t in data],i)
   u=X([150,62][j]);path([(u,25),(u,126)],2)
  else:
   for i,k in enumerate(['best observed run','cubic peak','quadratic peak']):
    xy=[(X(int(t['runs'])),Y(float(t['loss_95th_percentile_pp']))) for t in data if t['method']==k]
    path(xy,i)
    for x,y in xy:c.circle(x,H-y,1.5,stroke=0,fill=1)
  c.restoreState()
 for i,lbl in enumerate(['95th percentile','Mean','Selected rate'] if risk else ['Best observed','Cubic','Quadratic']):
  x=65+127*i;path([(x,157),(x+24,157)],i);label(x+63,160,lbl)
 c.save()
