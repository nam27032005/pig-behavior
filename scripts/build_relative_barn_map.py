"""Render a relative floor layout inferred from the supplied two camera views.
No measured dimensions, calibrated homographies or inferred pig positions.
"""
import math
from PIL import Image, ImageDraw

if __package__:
 from .render_fonts import sans_font
else:
 from render_fonts import sans_font

SIZE = (1200, 1080)
RECT = (140, 210, 1060, 850)
FEEDERS = (
    ("F1", .2, .8),
    ("F2", .76, .8),
)


def xy(x,y):
 if not math.isfinite(x) or not math.isfinite(y) or not 0<=x<=1 or not 0<=y<=1:
  raise ValueError("Relative coordinates must be finite and inside [0,1]")
 x0,y0,x1,y1=RECT
 return (round(x0+x*(x1-x0)),round(y0+y*(y1-y0)))

def render():
 im=Image.new("RGB",SIZE,"#f5f7f3");d=ImageDraw.Draw(im)
 def text(pos,s,n=22,fill="#304c40",bold=False,anchor=None):
  d.text(pos,s,font=sans_font(n,bold=bold),fill=fill,anchor=anchor)
 def dash(a,b,fill="#9a7d47",width=4):
  ax,ay=a;bx,by=b;length=math.hypot(bx-ax,by-ay)
  for k in range(0,round(length),20):
   t=k/length;u=min((k+11)/length,1)
   d.line((ax+(bx-ax)*t,ay+(by-ay)*t,ax+(bx-ax)*u,ay+(by-ay)*u),fill=fill,width=width)
 text((60,40),"BẢN ĐỒ TƯƠNG ĐỐI CỦA CHUỒNG",34,bold=True)
 text((60,90),"Hệ tọa độ 0–1 · Hướng bản đồ theo camera trước · Chưa hiệu chỉnh phép chiếu",21)
 text((600,157),"Hướng nhìn camera sau  ↓",23,anchor="mm")
 d.rectangle(RECT,fill="#ffffff")
 for k in range(11):
  a=k/10
  d.line((*xy(a,0),*xy(a,1)),fill="#e1e8df",width=1)
  d.line((*xy(0,a),*xy(1,a)),fill="#e1e8df",width=1)
 for k in range(5):
  a=k/4
  text((xy(a,0)[0],188),f"{a:g}",18,anchor="mm",fill="#65766a")
  text((115,xy(0,a)[1]),f"{a:g}",18,anchor="rm",fill="#65766a")
 text((1085,188),"x",20)
 text((115,880),"y ↓",20,anchor="rm")
 d.line((*xy(0,1),*xy(0,0),*xy(1,0),*xy(1,1)),fill="#55735e",width=5)
 dash(xy(0,1),xy(1,1))
 d.line((*xy(.5,0),*xy(.5,1)),fill="#55735e",width=7)
 text(xy(.25,.07),"Ô CHUỒNG 1",24,bold=True,anchor="mm")
 text(xy(.75,.07),"Ô CHUỒNG 2",24,bold=True,anchor="mm")
 text((620,530),"Vách ngăn",18,fill="#55735e")
 for name, fx, fy in FEEDERS:
  x,y=xy(fx,fy);r=32
  d.ellipse((x-r,y-r,x+r,y+r),fill="#e5d8bc",outline="#967a45",width=3)
  text((x,y),name,18,bold=True,anchor="mm")
  text((x,y+52),"Máng ăn ≈",19,anchor="mm")
 text((600,900),"Hướng nhìn camera trước  ↑",23,anchor="mm")
 text((60,947),"≈ Vị trí máng ước lượng. Nét đứt: biên bị che một phần, dựng theo sơ đồ.",21)
 text((60,984),"Tỉ lệ và bề rộng hai ô là quy ước hiển thị; không dùng để đo khoảng cách.",21)
 text((60,1021),"Chưa đặt chấm lợn: bản đồ nền không tự xác định số lượng hoặc vị trí cá thể.",21)
 return im
