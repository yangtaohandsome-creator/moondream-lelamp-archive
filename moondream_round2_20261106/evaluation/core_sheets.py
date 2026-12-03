#!/usr/bin/env python3
"""Compact eight-scene sheets, target crop and original context kept separate."""
import json,textwrap,argparse
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps,ImageFont

def build(file,out):
    scenes=[json.loads(x) for x in Path(file).read_text().splitlines()];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    index=[]
    for start in range(0,len(scenes),8):
        page=Image.new('RGB',(2400,1040),'white');d=ImageDraw.Draw(page)
        for j,s in enumerate(scenes[start:start+8]):
            col,row=j%4,j//4;ox,oy=col*600,row*520
            im=Image.open(s['image_path']).convert('RGB');w,h=im.size
            show=ImageOps.contain(im,(370,330));page.paste(show,(ox,oy+25));sx,sy=show.width/w,show.height/h
            target=next((p for p in s['people'] if p.get('is_target') or str(p['id'])==str(s.get('target_person_id'))),None)
            if target:
                a,b,c,e=target['bbox_xyxy'];d.rectangle((ox+a*sx,oy+25+b*sy,ox+c*sx,oy+25+e*sy),outline='red',width=2)
                pad=.15*max(c-a,e-b);crop=im.crop((max(0,a-pad),max(0,b-pad),min(w,c+pad),min(h,e+pad)))
                crop=ImageOps.contain(crop,(220,330));page.paste(crop,(ox+375,oy+25))
            names=sorted({z['category'] for z in s['objects'] if z['category']!='person'})
            targetlabels=target['actions_positive'] if target else []
            text=f"{s['scene_id']} ({s['selection_role']})\nTARGET {target['id'] if target else 'none'}: {','.join(targetlabels)}\nobjects: {','.join(names)}"
            yy=oy+360
            for source_line in text.splitlines():
                for line in textwrap.wrap(source_line,75):d.text((ox+3,yy),line,font=font,fill='black');yy+=17
            d.text((ox+3,oy+5),f"#{start+j} {s['scene_id']}",font=font,fill='black')
            index.append({'sheet':start//8,'slot':j,'local_index':start+j,'scene_id':s['scene_id'],'image_path':s['image_path'],'target':target})
        page.save(out/f'sheet_{start//8:02d}.jpg',quality=93)
    (out/'index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n')
    return {'n':len(scenes),'out':str(out)}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('file');p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(build(a.file,a.out)))
