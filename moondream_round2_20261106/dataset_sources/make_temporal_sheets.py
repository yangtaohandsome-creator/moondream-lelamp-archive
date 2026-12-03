"""Timestamped contact sheets for actual visual annotation, not automatic truth."""
import argparse
import html
import json
import pathlib
import textwrap
from PIL import Image,ImageDraw,ImageFont,ImageOps

def make(source,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    scenes=[json.loads(x) for x in pathlib.Path(source).read_text().splitlines()]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    pages=[]
    for i,s in enumerate(scenes):
        paths=s['frame_paths'];n=len(paths);cols=4 if n>5 else 5;rows=(n+cols-1)//cols
        sheet=Image.new('RGB',(cols*330,140+rows*220),'white');d=ImageDraw.Draw(sheet)
        d.text((10,8),f"{i:03d} {s['scene_id']} | {s['split']} | subject {s['subject']}",fill='black',font=font)
        text='CANDIDATES ONLY: '+','.join(s.get('candidate_labels',[s.get('selection_action','')]))+' | '+s.get('source_descriptions','')
        for j,line in enumerate(textwrap.wrap(text,cols*36)[:5]):d.text((10,32+20*j),line,fill='black',font=font)
        for j,(p,t) in enumerate(zip(paths,s['frame_times_s'])):
            im=Image.open(p).convert('RGB');im=ImageOps.contain(im,(320,190))
            x=(j%cols)*330;y=140+(j//cols)*220
            sheet.paste(im,(x,y+25));d.text((x+4,y+3),f'frame {j:02d} @ {t:.2f}s',fill='black',font=font)
        name=f"{i:03d}_{s['video_id']}.jpg";sheet.save(out/name,quality=92);pages.append((name,s))
    body=''.join(f'<h2>{html.escape(s["scene_id"])}</h2><p>{html.escape(s.get("script",""))}</p><a href="{html.escape(name)}"><img style="max-width:100%" src="{html.escape(name)}"></a>' for name,s in pages)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>Human-description candidate review</h1><p>All visible actions need actual frame review. Text matches are not ground truth.</p>'+body)
    print('sheets',len(pages),out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out');a=p.parse_args();make(a.source,a.out)
