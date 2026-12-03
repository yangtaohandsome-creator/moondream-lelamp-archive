"""Fixed human-verifiable diagnostic set, not a general leaderboard benchmark."""
from pathlib import Path
import json,hashlib,shutil
from PIL import Image,ImageDraw,ImageFont,ImageOps
HERE=Path(__file__).resolve().parent;D=HERE/'data';D.mkdir(exist_ok=True)
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def canvas():
    im=Image.new('RGB',(756,756),'white');return im,ImageDraw.Draw(im)
def text(d,xy,s,size=48,fill='black'):d.text(xy,s,font=ImageFont.truetype(FONT,size),fill=fill)
items=[]
def add(id,im,cat,en,zh,answers,source,**kw):
    orig=D/f'{id}_original.png';im.convert('RGB').save(orig)
    low=ImageOps.contain(im.convert('RGB'),(378,378),Image.Resampling.LANCZOS)
    path=D/f'{id}.png';low.save(path)
    items.append(dict(id=id,image=str(path),original=str(orig),pixels=list(low.size),category=cat,en=en,zh=zh,answers=answers,source=source,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**kw))
old=Path('/home/yangyue/LeLamp/experiments/moondream31_cpu_20261105/inputs')
add('dog',Image.open(old/'dog_original.jpg'),'objects','What animal is shown? Answer briefly.','图中是什么动物？简短回答。',['dog','狗','犬'],'https://github.com/pytorch/hub/raw/master/images/dog.jpg',bbox=[.103,.030,.937,.943])
photos=[('astronaut','What is the person wearing? Answer briefly.','图中人物穿着什么？简短回答。',['space suit','spacesuit','astronaut','宇航','航天']),('coffee','What drink is shown in the cup? Answer briefly.','杯子里是什么饮料？简短回答。',['coffee','咖啡']),('chelsea','What animal is shown? Answer briefly.','图中是什么动物？简短回答。',['cat','猫']),('rocket','What tall vehicle is standing in this picture? Answer briefly.','图中竖立着的高大运载工具是什么？简短回答。',['rocket','火箭']),('camera','What is the man holding or operating? Answer briefly.','图中男子拿着或操作什么？简短回答。',['camera','相机','摄像','照相'])]
for id,en,zh,ans in photos:
    paths=list((D/'photos').glob(id+'.*'))
    add(id,Image.open(paths[0]),'real_scene',en,zh,ans,'https://github.com/scikit-image/scikit-image/tree/main/skimage/data')
im,d=canvas()
for x,y in [(100,100),(300,100),(500,100),(100,360),(300,360)]:d.ellipse((x,y,x+110,y+110),fill='red')
for x,y in [(500,360),(100,580)]:d.rectangle((x,y,x+110,y+110),fill='blue')
add('shapes',im,'count','How many red circles are there? Answer with a number only.','有多少个红色圆形？只回答数字。',['5'],'local synthetic: exact drawing coordinates',numeric=5)
im,d=canvas()
for row in range(3):
    for col in range(4):d.ellipse((90+col*160,90+row*210,170+col*160,170+row*210),fill='orange',outline='black',width=3)
add('many',im,'count','How many orange circles are shown? Answer with a number only.','图中有多少个橙色圆形？只回答数字。',['12'],'local synthetic grid 3x4',numeric=12)
im,d=canvas();text(d,(55,220),'OPEN 09:30',84);text(d,(55,350),'CLOSE 18:45',78)
add('ocr_en',im,'ocr_en','Read the line beginning with OPEN. Output the exact line only.','读出以 OPEN 开头的那一行。只输出原文。',['OPEN 09:30'],'local synthetic text',ocr='OPEN 09:30')
im,d=canvas();text(d,(80,200),'今天晴天',120);text(d,(90,410),'温度 26°C',90)
add('ocr_zh',im,'ocr_zh','Read the four Chinese characters on the first line. Output only those characters.','读出第一行的四个汉字。只输出那四个字。',['今天晴天'],'local synthetic Chinese text',ocr='今天晴天')
im,d=canvas();d.line((110,100,110,630,690,630),fill='black',width=5)
for x,v,color,label in [(180,4,'red','Red'),(360,7,'blue','Blue'),(540,2,'green','Green')]:
    d.rectangle((x,630-v*60,x+100,630),fill=color);text(d,(x+30,570-v*60),str(v),45);text(d,(x,645),label,38)
add('chart',im,'chart','How much higher is Blue than Red? Answer with a number only.','Blue 比 Red 高多少？只回答数字。',['3'],'local synthetic bars Red=4 Blue=7 Green=2',numeric=3)
im,d=canvas();text(d,(60,80),'Item    Qty   Price',54)
for y,s in [(220,'Pen       3       2'),(350,'Book      2       5'),(500,'Total: 16')]:text(d,(65,y),s,60)
add('table',im,'table','What quantity is listed for Book? Answer with a number only.','表格中 Book 的数量是多少？只回答数字。',['2'],'local synthetic table',numeric=2)
im,d=canvas();d.rectangle((60,230,280,470),fill='red');d.ellipse((470,230,700,470),fill='blue')
add('spatial',im,'spatial','What color is the shape on the left? Answer briefly.','左边形状是什么颜色？简短回答。',['red','红'],'local synthetic exact layout')
im,d=canvas();d.rectangle((220,220,550,550),fill='green')
add('absent',im,'absence','Is there an elephant in this image? Answer yes or no.','图中有大象吗？回答有或没有。',['no','没有','无','不存在'],'local synthetic one green square',absence=True)
im,d=canvas();text(d,(40,50),'PACKAGE LABEL',64);text(d,(50,230),'ORDER: 4281',35);text(d,(50,360),'CODE: B7K9',32);text(d,(50,510),'WEIGHT: 12 kg',45)
add('detail',im,'small_detail','Read the code after CODE:. Output the code only.','读出 CODE: 后的代码。只输出代码。',['B7K9'],'local synthetic fine text',ocr='B7K9',highres=True)
im,d=canvas();d.rectangle((250,40,500,700),fill='#333333')
for y,color in [(70,'#551111'),(280,'#555511'),(490,'#00ef50')]:d.ellipse((285,y,465,y+180),fill=color)
add('traffic',im,'color','Which traffic light color is lit? Answer briefly.','哪个颜色的交通灯亮着？简短回答。',['green','绿'],'local synthetic green light')
add('coco_cats',Image.open(D/'photos/000000039769.jpg'),'complex_count','How many remote controls are visible? Answer with a number only.','图中能看到几个遥控器？只回答数字。',['2'],'COCO val2017 000000039769; two remotes visually verified by human-readable image inspection',numeric=2,highres=True)
add('coco_room',Image.open(D/'photos/000000000139.jpg'),'complex_action','Is the visible person standing or sitting? Answer briefly.','图中能看到的那个人是站着还是坐着？简短回答。',['standing','stand','站'],'COCO val2017 000000000139; standing person visually verified')
assert len(items)==18
(D/'dataset.json').write_text(json.dumps(items,ensure_ascii=False,indent=2))
thumb=Image.new('RGB',(4*300,((len(items)+3)//4)*335),'#dddddd');draw=ImageDraw.Draw(thumb)
for i,it in enumerate(items):
    p=ImageOps.contain(Image.open(it['image']),(290,290));x=(i%4)*300;y=(i//4)*335;thumb.paste(p,(x,y+30));text(draw,(x+4,y),it['id'],22)
thumb.save(D/'contact_sheet.jpg')
print('Created',len(items),'images')
