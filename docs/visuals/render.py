"""Original SAPOG portfolio artwork. Render with Python 3 and Pillow."""
from __future__ import annotations

import argparse
import math
import os
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W = 1200
FONTS = {
    "bold": ["/System/Library/Fonts/Avenir Next.ttc","/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    "regular": ["/System/Library/Fonts/Avenir Next.ttc","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "mono": ["/System/Library/Fonts/Menlo.ttc","/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"],
    "serif": ["/System/Library/Fonts/Supplemental/Georgia.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"],
}
PALETTES = {
    "field": ("#10201d", "#edf1df", "#a8bbab", "#345149", "#ddf580", "#192f29"),
    "paper": ("#eee9de", "#222921", "#455347", "#c6c1ae", "#a53f25", "#dcd7c7"),
    "signal": ("#17233d", "#f0ecdb", "#c0c9dc", "#405172", "#ffcf78", "#243250"),
}
PROJECTS = [
    ("stvor", "Stvor Core", "Payments", "59 local tests", "#ddf580",
     [("Commit", "Record intent"), ("Compare", "Check live payload"), ("Receipt", "Verify offline")]),
    ("zingo", "Zingo Private Contacts", "Privacy", "5 Testnet confirmations", "#a5e0cc",
     [("Snapshot", "Shared registry read"), ("Resolve", "Local exact lookup"), ("Re-review", "Check changed address")]),
    ("traceroot", "TraceRoot Contributions", "Observability", "OTLP + Harbor proposals", "#d4c1f0",
     [("Decode", "Read OTLP batch"), ("Normalize", "Handle nullable fields"), ("Stage", "Keep valid spans")]),
    ("halyk", "Halyk AI", "Backend", "36/36 public fixture", "#f0ce91",
     [("Extract", "Loan PDFs + ledger"), ("Evaluate", "Apply covenant rules"), ("Evidence", "Record source row")]),
    ("speko", "Speko", "Developer tools", "8 local Go tests", "#aad5f5",
     [("Capture", "Browser audio"), ("Request", "Session + preferences"), ("Stream", "Return routing data")]),
    ("agentbus", "AgentBus Cockpit", "Upstream", "1,361 upstream + regression tests", "#edbaad",
     [("Refresh", "Receive newest turn"), ("Paginate", "Load older turns"), ("Merge", "Keep new turn + cursor")]),
]


def font(size, face="regular"):
    override = os.environ.get("SAPOG_FONT_" + face.upper())
    path = next((p for p in [override, *FONTS[face]] if p and Path(p).exists()), None)
    if not path:
        raise RuntimeError(f"Set SAPOG_FONT_{face.upper()} to a font path")
    index = 2 if path.endswith("Avenir Next.ttc") and face == "bold" else 7 if path.endswith("Avenir Next.ttc") else 0
    return ImageFont.truetype(path, size=size, index=index)


def text(draw, pos, content, color, size, face="regular", anchor=None):
    draw.text(pos, content, fill=color, font=font(size, face), anchor=anchor)


def linear(a, b, f):
    return a + (b-a)*f


def ink_path(d, pts, color, width=1):
    d.line([(round(x), round(y)) for x,y in pts], fill=color, width=width, joint="curve")


def dot(d,x,y,r,color):
    d.ellipse((x-r,y-r,x+r,y+r), fill=color)


def rule(d, x, y, end, c):
    d.line((x,y,end,y),fill=c)


def aperture(d,x,y,s,c,bg,angle=0):
    """Two opposing tapered blades form a gate around an independent signal."""
    def point(a,b):
        return (x+s*(a*math.cos(angle)-b*math.sin(angle)),y+s*(a*math.sin(angle)+b*math.cos(angle)))
    for sign in (1,-1):
        d.polygon([point(sign*a,sign*b) for a,b in [(-.96,-.20),(-.15,-.98),(.63,-.98),(-.17,-.20),(.24,.25),(-.51,.25)]], fill=c)
    dot(d,*point(.06,-.04),s*.21,bg)
    dot(d,*point(.06,-.04),s*.11,c)


def stamp(d,x,y,s,c,variant):
    if variant=="paper":
        d.arc((x-s,y-s,x+s,y+s),42,306,fill=c,width=max(2,round(s/8)))
        d.line((x-s*.66,y+s*.60,x+s*.78,y-s*.72),fill=c,width=max(2,round(s/6)))
        d.ellipse((x-s*.19,y-s*.19,x+s*.19,y+s*.19),fill=c)
    else:
        line=max(2,round(s/6))
        for dx,dy in [(-.65,-.46),(0,0),(.65,.46)]:
            a=x+dx*s
            b=y+dy*s
            d.line((a-.33*s,b,a+.33*s,b),fill=c,width=line)
            dot(d,a+.42*s,b,max(1,s*.08),c)


def emblem(d,x,y,s,c,key):
    r=lambda a,b:(x+a*s,y+b*s)
    lw=max(2,round(s/7))
    if key=="stvor":
        ink_path(d,[r(-.4,-.7),r(-.78,-.7),r(-.78,.7),r(-.4,.7)],c,lw)
        ink_path(d,[r(.4,-.7),r(.78,-.7),r(.78,.7),r(.4,.7)],c,lw)
        dot(d,x,y,s*.23,c)
    elif key=="zingo":
        d.rounded_rectangle((*r(-.8,-.55),*r(.8,.55)),radius=4,outline=c,width=lw)
        dot(d,*r(-.38,0),s*.16,c)
        ink_path(d,[r(-.04,.06),r(.42,.06)],c,lw)
    elif key=="traceroot":
        for j,q in enumerate([(-.8,.42),(-.32,.78),(.12,.55)]):
            ink_path(d,[r(q[0],-.53+j*.51),r(q[1],-.53+j*.51)],c,lw)
    elif key=="halyk":
        d.rectangle((*r(-.56,-.75),*r(.56,.75)),outline=c,width=lw)
        for yoff in [-.33,0,.33]:
            ink_path(d,[r(-.28,yoff),r(.28,yoff)],c,1)
    elif key=="speko":
        ink_path(d,[r(-.9,0),r(-.61,0),r(-.40,-.64),r(-.04,.62),r(.37,-.44),r(.59,0),r(.88,0)],c,lw)
    else:
        for off in [-.48,.25]:
            d.rounded_rectangle((*r(-.73,off-.23),*r(.73,off+.24)),radius=4,outline=c,width=lw)


def field(height, palette="field", seed=8):
    bg,fg,muted,grid,signal,raised=PALETTES[palette]
    im=Image.new("RGB",(W,height),bg)
    d=ImageDraw.Draw(im)
    for x in range(27,W,24):
        for y in range(21,height,24):
            d.point((x,y),fill=grid)
    rnd=random.Random(seed)
    for i in range(46):
        x=rnd.randrange(20,W-20); y=rnd.randrange(20,height-20)
        if x>600: d.point((x,y),fill=muted if i%11==0 else grid)
    return im,d,(bg,fg,muted,grid,signal,raised)


def arc(cx,cy,rx,ry,rotation,count=130):
    return [(cx+rx*math.cos(t)*math.cos(rotation)-ry*math.sin(t)*math.sin(rotation),
             cy+rx*math.cos(t)*math.sin(rotation)+ry*math.sin(t)*math.cos(rotation))
             for t in [i*2*math.pi/count for i in range(count+1)]]


def hero(t, variant="field"):
    im,d,(bg,fg,muted,grid,signal,raised)=field(356,variant)
    if variant=="field":
        for r,h,angle in [(241,76,-.49),(197,63,.42),(171,125,-.12)]:
            path=arc(951,164,r,h,angle)
            ink_path(d,path,grid,2)
            phase=int(((t+r/548)%1)*(len(path)-1))
            segment=[path[(phase+k)%(len(path)-1)] for k in range(-7,1)]
            ink_path(d,segment,signal,2)
            dot(d,*path[phase],4,signal)
        for x,y,label in [(1011,54,"INTENT"),(1141,152,"VERIFY"),(969,278,"RECEIPT")]:
            dot(d,x,y,3,signal)
            text(d,(x-10,y+7),label,muted,13,"mono",anchor="rt")
        aperture(d,955,163,48,signal,bg,math.sin(t*2*math.pi)*.09)
        d.line((691,41,691,315),fill=grid)
        text(d,(57,39),"SAPOG  /  ENGINEERING UNIVERSE",signal,18,"mono")
        text(d,(54,84),"Ilyas",fg,88,"bold")
        text(d,(52,166),"Zhaisenbaev",fg,80,"bold")
        text(d,(60,265),"Software Engineer",fg,29,"bold")
        text(d,(60,313),"Backend Systems · AI Infrastructure · Applied Cryptography",muted,18)
    elif variant=="paper":
        for i in range(7):
            py=72+i*35
            d.line((723,py,1141,py),fill=grid,width=1)
        for i,r in enumerate([41,69,98,127]):
            x=934; y=174
            d.ellipse((x-r,y-r,x+r,y+r),outline=grid,width=1)
            th=(t*2*math.pi+i*.7)
            dot(d,x+r*math.cos(th),y+r*math.sin(th),3,signal)
        for x in [777,1090]:
            d.line((x,43,x,302),fill=grid)
        stamp(d,934,171,63,signal,"paper")
        text(d,(56,44),"SAPOG / ENGINEERING UNIVERSE",signal,18,"mono")
        text(d,(55,95),"Ilyas Zhaisenbaev",fg,66,"serif")
        rule(d,59,199,661,grid)
        text(d,(59,216),"Software Engineer",fg,34,"bold")
        text(d,(59,283),"Backend Systems · AI Infrastructure · Applied Cryptography",muted,18)
    else:
        d.rectangle((0,0,16,355),fill=signal)
        for y in (60,112,170,229,282):
            route=[(789,y),(878,y),(925,y+24),(1105,y+24),(1153,y)]
            ink_path(d,route,grid,2)
            pos=(t+y/379)%1
            x=789+364*pos
            yy=y+24 if 925<x<1105 else y
            dot(d,x,yy,3,signal)
        stamp(d,1008,178,49,signal,"signal")
        text(d,(60,41),"SAPOG  /  ENGINEERING UNIVERSE",signal,18,"mono")
        text(d,(55,97),"Ilyas Zhaisenbaev",fg,70,"bold")
        text(d,(61,204),"SOFTWARE ENGINEER",signal,27,"mono")
        text(d,(61,274),"BACKEND SYSTEMS  /  AI INFRASTRUCTURE",muted,18,"mono")
        text(d,(61,307),"APPLIED CRYPTOGRAPHY",muted,18,"mono")
    return im


def signal_map(t,variant="field"):
    im,d,(bg,fg,muted,grid,signal,raised)=field(263,variant)
    text(d,(34,20),"ENGINEERING ECOSYSTEM",signal,17,"mono")
    if variant=="paper":
        for i,(_,name,tag,_,_,_) in enumerate(PROJECTS):
            x,y=42+(i//3)*582,66+(i%3)*63
            rule(d,x,y+50,x+546,grid)
            stamp(d,x+16,y+18,14,signal,"paper")
            text(d,(x+48,y+3),name,fg,23,"bold")
            text(d,(x+530,y+12),tag,muted,16,"regular","rt")
        return im
    if variant=="signal":
        for i,(_,name,tag,_,_,_) in enumerate(PROJECTS):
            x,y=410+(i%3)*256,89+(i//3)*100
            ink_path(d,[(50,128),(166,128),(x-38,y+12),(x-12,y+12)],grid)
            stamp(d,x,y+12,13,signal,"signal")
            text(d,(x+14,y),name.replace(" Contributions","").replace("Private ",""),fg,19,"bold")
            text(d,(x+14,y+29),tag,muted,15)
        text(d,(51,141),"PROJECT INDEX",signal,15,"mono")
        return im
    centers=[(108+i*197,114 if i%2==0 else 154) for i in range(6)]
    rail=76
    rule(d,31,rail,1169,grid)
    for i,((key,name,tag,_,accent,_),(x,y)) in enumerate(zip(PROJECTS,centers)):
        tone=accent if variant=="field" else signal
        ink_path(d,[(x,rail),(x,y)],grid,2)
        dot(d,x,rail,3,tone)
        emblem(d,x,y,16,tone,key)
        phase=(t+i*.14)%1
        dot(d,x,linear(rail,y,phase),3,tone)
        names={"Zingo Private Contacts":"Zingo Contacts","TraceRoot Contributions":"TraceRoot"}
        text(d,(x,y+31),names.get(name,name),fg,22,"bold","mt")
        text(d,(x,y+62),tag,muted,16,"regular","mt")
    x=32+1135*t
    aperture(d,x,rail,8,signal,bg)
    return im


def workflow(t, spec):
    key,name,tag,result,accent,steps=spec
    im,d,(bg,fg,muted,grid,signal,raised)=field(268)
    text(d,(38,22),name,fg,38,"bold")
    text(d,(1100,40),tag.upper(),accent,17,"mono","rt")
    emblem(d,1140,45,18,accent,key)
    y=103
    centers=[208,600,992]
    rule(d,56,y,1142,grid)
    for i,((heading,detail),cx) in enumerate(zip(steps,centers)):
        aperture(d,cx,y,16,accent,bg)
        level=(t+i*.23)%1
        if level<.5:
            dot(d,cx,y-24-16*level,2,accent)
        text(d,(cx,132),heading,fg,26,"bold","mt")
        text(d,(cx,170),detail,muted,19,"regular","mt")
    phase=(math.cos((t-.5)*2*math.pi)+1)/2
    x=linear(58,1140,phase)
    dot(d,x,y,3,accent)
    rule(d,38,220,1162,grid)
    text(d,(39,233),result,accent,17,"mono")
    return im


def small_scene(t, kind, spec=None):
    bg,fg,muted,grid,signal,raised=PALETTES["field"]
    if kind=="hero":
        im=Image.new("RGB",(660,474),bg)
        d=ImageDraw.Draw(im)
        for r,v,a in [(191,56,-.27),(164,53,.32)]:
            route=arc(330,120,r,v,a)
            ink_path(d,route,grid,2)
            x,y=route[int(((t+r/400)%1)*(len(route)-1))]
            dot(d,x,y,5,signal)
        aperture(d,329,119,41,signal,bg,math.sin(t*2*math.pi)*.10)
        text(d,(40,28),"SAPOG / ENGINEERING UNIVERSE",signal,21,"mono")
        text(d,(38,204),"Ilyas Zhaisenbaev",fg,57,"bold")
        text(d,(40,281),"Software Engineer",fg,36,"bold")
        text(d,(40,344),"Backend Systems · AI Infrastructure",muted,27)
        text(d,(40,384),"Applied Cryptography",muted,27)
        rule(d,40,444,620,grid)
    elif kind=="map":
        im=Image.new("RGB",(660,356),bg)
        d=ImageDraw.Draw(im)
        text(d,(34,22),"ENGINEERING ECOSYSTEM",signal,21,"mono")
        d.line((330,68,330,325),fill=grid,width=2)
        for i,(key,name,tag,_,tone,_) in enumerate(PROJECTS):
            x=44+(i%2)*344
            y=94+(i//2)*89
            end=x+259
            rule(d,x,y+57,end,grid)
            px=linear(x,end,(t+i*.19)%1)
            dot(d,px,y+57,3,tone)
            emblem(d,x+11,y+15,13,tone,key)
            short={"Zingo Private Contacts":"Zingo Contacts","TraceRoot Contributions":"TraceRoot"}
            text(d,(x+35,y),short.get(name,name),fg,25,"bold")
            text(d,(x+35,y+31),tag,muted,21)
    else:
        key,name,tag,result,accent,steps=spec
        im=Image.new("RGB",(660,327),bg)
        d=ImageDraw.Draw(im)
        text(d,(33,22),name,fg,34,"bold")
        emblem(d,614,44,16,accent,key)
        d.line((59,98,59,278),fill=grid,width=2)
        dot(d,59,linear(95,278,t),5,accent)
        for i,(heading,detail) in enumerate(steps):
            y=100+i*78
            aperture(d,59,y+11,11,accent,bg)
            text(d,(94,y-9),heading,fg,29,"bold")
            text(d,(95,y+30),detail,muted,24)
        rule(d,34,310,625,grid)
    return im


def ledger(mobile=False):
    values=[("7","npm packages"),("9,478","npm downloads"),("36/36","Halyk public fixture")]
    if mobile:
        w,h=660,244
        im=Image.new("RGB",(w,h),PALETTES["field"][5])
        d=ImageDraw.Draw(im)
        for i,(score,label) in enumerate(values):
            y=28+i*65
            text(d,(32,y),score,"#ddf580",36,"bold")
            text(d,(227,y+6),label,"#edf1df",28)
            if i<2: rule(d,32,y+55,626,"#345149")
    else:
        im,d,(bg,fg,muted,grid,signal,raised)=field(140)
        for i,(score,label) in enumerate(values):
            x=37+i*399
            if i: d.line((x-18,28,x-18,111),fill=grid)
            text(d,(x,23),score,signal,52,"bold")
            text(d,(x,90),label,fg,22,"mono")
    return im


def animation(fn, dest, stem, frames=44):
    dest.mkdir(parents=True,exist_ok=True)
    source=[fn(i/frames) for i in range(frames)]
    still=source[min(12,len(source)-1)]
    still.save(dest/(stem+".png"),optimize=True)
    pal=still.quantize(colors=128)
    seq=[im.quantize(palette=pal,dither=Image.Dither.NONE) for im in source]
    seq[0].save(dest/(stem+".gif"),save_all=True,append_images=seq[1:],duration=[90]*(frames-1)+[1000],loop=0,
                optimize=True,disposal=1)


def concept(out,variant,title):
    width=920; panel=852
    bg,fg,muted,grid,accent,raised=PALETTES[variant]
    im=Image.new("RGB",(width,737),"#e7eae7"); d=ImageDraw.Draw(im)
    d.rectangle((16,13,904,720),fill="#fafbf8",outline="#c5cec7")
    text(d,(34,25),"GITHUB PROFILE  /  852 PX CONTENT WIDTH", "#445249",14,"mono")
    text(d,(886,25),title.upper(),"#263a2d",14,"mono","rt")
    visual=hero(.27,variant).resize((panel,253),Image.Resampling.LANCZOS)
    im.paste(visual,(34,57))
    d=ImageDraw.Draw(im)
    text(d,(34,330),"Stvor founder · Six engineering projects", "#1f3328",25,"bold")
    text(d,(34,371),"Backend systems, AI infrastructure, and applied cryptography.", "#425c4e",18)
    for i,(v,l) in enumerate([("7","npm packages"),("9,478","npm downloads"),("36/36","Halyk public fixture")]):
        x=34+i*286
        rule(d,x,415,x+262,"#b8c6bd")
        text(d,(x,425),v,"#21392c",35,"bold")
        text(d,(x,470),l,"#4d6253",15,"mono")
    im.paste(signal_map(.36,variant).resize((panel,187),Image.Resampling.LANCZOS),(34,516))
    im.save(out,optimize=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scene",choices=["concepts","hero","map","ledger",*[s[0] for s in PROJECTS]],required=True)
    p.add_argument("--out",type=Path,required=True)
    ns=p.parse_args()
    if ns.scene=="concepts":
        ns.out.mkdir(parents=True,exist_ok=True)
        for a,b in [("field","Signal Atlas"),("paper","Research Folio"),("signal","Relay Console")]:
            concept(ns.out/(b.lower().replace(" ","-")+".png"),a,b)
    elif ns.scene=="ledger":
        ns.out.mkdir(parents=True,exist_ok=True)
        ledger().save(ns.out/"evidence.png",optimize=True)
        ledger(mobile=True).save(ns.out/"evidence-mobile.png",optimize=True)
    elif ns.scene=="hero":
        animation(hero,ns.out,"hero")
        animation(lambda t:small_scene(t,"hero"),ns.out,"hero-mobile",frames=32)
    elif ns.scene=="map":
        animation(signal_map,ns.out,"ecosystem")
        animation(lambda t:small_scene(t,"map"),ns.out,"ecosystem-mobile",frames=32)
    else:
        spec=next(x for x in PROJECTS if x[0]==ns.scene)
        animation(lambda t:workflow(t,spec),ns.out,"workflow")
        animation(lambda t:small_scene(t,"workflow",spec),ns.out,"workflow-mobile",frames=32)


if __name__=="__main__":
    main()
