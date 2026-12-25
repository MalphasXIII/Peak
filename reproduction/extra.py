"""Additional PEAK figures. Run after transfer.py and figures.py."""
from reportlab.pdfgen.canvas import Canvas
import csv
def make(name,h):
 global c,H
 H=h
 c=Canvas('figures/'+name+'.pdf',pagesize=(458,H),invariant=1)
 c.setTitle('PEAK / '+name)
def tx(x,y,s,b=0,z=10):
 c.setFont(['Times-Roman','Times-Bold','Times-Italic'][b],z)
 c.drawCentredString(x,H-y,s)
def line(x,y,u,v,w=.65):
 c.setLineWidth(w);c.line(x,H-y,u,H-v)
def arrow(x,y,u,v):
 line(x,y,u,v);d=1 if u>x else -1
 line(u-d*4,v+2,u,v);line(u-d*4,v-2,u,v)
make('workflow',108)
for i,(a,b,d) in enumerate([('1   Probe','Three rates','around prior peak'),('2   Estimate','Move the peak','and adjust height'),('3   Freeze','Record rate','and expected gain'),('4   Check','Train once','at the new rate')]):
 x=4+117*i
 c.setLineWidth(.7);c.rect(x,H-64,98,56)
 tx(x+49,23,a,1,11);tx(x+49,41,b);tx(x+49,53,d)
 if i<3:arrow(x+98,36,x+117,36)
line(404,64,404,90);arrow(404,90,299,90)
tx(209,93,'Extend the sweep if the check fails',2,11)
line(119,90,53,90);line(53,90,53,64);line(53,64,50,69);line(53,64,56,69)
c.save()
make('transfer',171)
rows=list(csv.DictReader(open('transfer.csv')))
Y=lambda a:107-296*a
for i,r in enumerate([40,100,300,600]):
 x=38+106*i
 tx(x+48,12,str(r)+'   /   '+('outer' if i in (0,3) else 'inner'),1)
 c.setFillGray(.91);c.rect(x,H-Y(-.045),96,296*.09,stroke=0,fill=1);c.setFillGray(0)
 for y in [-.1,0,.1,.2]:
  c.setStrokeGray(.7 if y else 0);line(x,Y(y),x+96,Y(y),.5)
  if i==0:tx(18,Y(y)+3,'%+.1f'%y if y else '0',0,9)
 c.setStrokeGray(0)
 for j,row in enumerate(z for z in rows if int(z['held'])==r):
  u=x+12+24*j;v=Y(float(row['error']))
  line(u,Y(0),u,v,1);c.circle(u,H-v,2.4,stroke=0,fill=1)
  tx(u,154,['25','50','101','201'][j],0,9)
tx(237,168,'Training corpus size (thousands of cycles)',2)
c.save()
