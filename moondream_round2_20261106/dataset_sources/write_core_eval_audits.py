"""Record observations actually reviewed with view_image; no model outputs used."""
import datetime,json
from pathlib import Path
P=Path(__file__).resolve().parent
scenes=[json.loads(x) for x in (P/'scenes.review_last200.jsonl').read_text().splitlines()]
# local index | visually supported actions (target if present; otherwise whole-image
# subset) | source actions needing uncertainty | visually confirmed object subset |
# notes. Objects and actions are NOT exhaustive inventories.
DATA='''0|hold,stand,look|hit|sports_ball|Baseball batter holds raised bat; ball contact is not shown. Bat is also visible although unlisted by source objects.
1|sit,hold,look||chair,tennis_racket,bottle|Target is seated red-shirted spectator holding white cloth, not tennis player on court.
2|walk,stand,carry|look|bicycle,car,traffic_light|Target woman crosses street with bag; head/gaze is not specific evidence of look action.
3|stand,run||sports_ball|Blue/red soccer player runs among other players.
4|jump,skateboard,stand,look||skateboard|Board and rider airborne with shadow below; skateboarding jump visible.
5|hold,stand,walk,carry,look||surfboard|Wetsuit-clad target carries board by water, not currently surfing.
6|hold,stand,hit||baseball_bat,baseball_glove,sports_ball|Batter follows through swinging bat; broad hitting/swinging supported, ball contact not independently visible.
7|hold,sit,look|read|cup,dining_table,fork,knife,wine_glass|Target holds menu/paper while looking toward other diners, not visibly reading at instant.
8|hold,stand,walk||backpack,suitcase|Airport queue target holds/pulls suitcase while walking.
9|hold,stand,walk,carry|run|surfboard|Target moves with surfboard; single-frame gait does not reliably separate running from walking.
10|hold,sit,smile,drink||chair,dining_table,umbrella,wine_glass|Glass/straw at mouth supports drinking.
11|hold,stand,look|drink|bottle,cell_phone,chair,cup,dining_table,handbag|White-vest target holds glass near chest; drinking is not visible at this instant.
12|look,point,read||bed,book,cell_phone,laptop|Target leans over map and points/looks at map.
13|hold,sit,look,cut|eat|bottle,bowl,chair,cup,dining_table,knife,sandwich,umbrella,wine_glass|Utensils work over plate; no bite/mouth contact, eating source label only coarse dining context.
14|hold,sit,look,smile|drink|bottle,chair,cup,dining_table,fork,knife,pizza,wine_glass|Glass is held away from mouth while looking across table.
15|sit,smile,look|work_on_computer,read|book,chair,handbag,laptop|Target front-right man looks at camera smiling; open books/laptop do not prove reading/computer input now.
16|sit,point||chair,keyboard,tv|Only seated lower body/hand visible, finger touches tablet; device is a tablet, not ordinary desktop TV.
17|hold,sit,look,cut|eat|chair,cup,dining_table,donut,fork,knife,sandwich|Knife/fork over plate; no observed bite.
18|hold,sit,drink||bowl,chair,cup,dining_table,knife,spoon,wine_glass|Cup clearly at mouth.
19|sit,look|read|bottle,chair,cup,dining_table,laptop|White-shirt target writes/looks down at papers; reading versus writing not separable from source label. Writing is visible but not in original26 labels.
20|sit,look,smile,point|work_on_computer|chair,laptop|Finger points toward camera, smiles; laptop present but hands not operating keyboard.
21|hold,sit,look|eat|boat,bowl,chair,cup,dining_table,fork,knife|Fork/utensil above food away from mouth; dining context not evidence of bite.
22|hold,stand,look,cut||bowl,cake,chair,dining_table,knife,wine_glass|Knife cutting cake at table.
23|hold,sit,drink|eat,work_on_computer|bottle,couch,laptop|Bottle at mouth; laptop open on lap, computer operation not clear while drinking.
24|hold,sit,smile|read|book,chair,cup,dining_table,tie,wine_glass|Woman holds menu and looks across room laughing; not reading at instant.
25|stand,look,point||banana,car,chair,umbrella|Street fruit seller points downward at produce.
26|hold,sit,smile|eat|bowl,chair,cup,dining_table,donut,spoon,umbrella|Smiling man holds food on utensil away from mouth; do not equate food present with active eating.
27|hold,stand,look,cut|smile|bowl,cake,chair,dining_table,fork,knife|Knife at cake surface, target looks down. Specific smile weak at sheet resolution.
28|hold,sit,ride,talk_on_phone||cell_phone,chair|Seated soldier holds phone to ear inside airplane cabin; ride is contextual transport state.
29|hold,sit,drink||chair,dining_table,wine_glass|Glass visibly at mouth while seated by window.
30|hold,stand,look,read||book,chair,potted_plant,tie|Minister looks down at open book during ceremony.
31|stand,smile,raise_hand|point|cell_phone,knife,oven,pizza|Woman holds V/peace gesture; specific pointing action not certified.
32|sit,smile|eat|book,chair,cup,dining_table,pizza|Child smiles at camera with pizza on table; no mouth/food contact.
33|hold,stand,look,cut||cake,chair,couch,dining_table|Knife cuts birthday cake.
34|hold,sit,talk_on_phone||bottle,bowl,cell_phone,chair,cup,dining_table|Phone clearly at ear.
35|hold,stand,smile|drink|bottle,clock,cup,knife,oven,refrigerator|Red cup held under chin, not at lips.
36|sit,look|read|bottle,chair,dining_table,spoon,tie|Child seen from rear, face/book relation occluded; reading not certifiable.
37|point|eat|cup,dining_table,pizza,sandwich|Only hand pointing at plate; no evidence of eating by target partial person.
38|hold,sit,eat||bottle,chair,dining_table,sandwich,tv|Sandwich contacting mouth, clear bite/eating.
39|hold,sit,look,cut|eat,smile|bowl,cake,chair,dining_table,knife|Target works knife at cake; no bite, facial smile weak/uncertain.
40|hold,sit,talk_on_phone||cell_phone,chair,couch,dining_table|Phone at ear while seated.
41|hold,sit,smile|eat,drink|bottle,chair,cup,dining_table,fork,knife,pizza|Wine glass held at chest; neither drink nor bite presently visible.
42|hold,sit,look,read||book,chair,couch,dining_table,wine_glass|Woman on sofa looks into open book.
43|point||refrigerator|Only forearm/hand points at photo on fridge. People within photos are depictions, not extra physical occupants.
44|sit,smile|eat|bottle,chair,dining_table,fork,pizza,wine_glass|Man poses smiling with food on table, not visibly eating.
45|hold,stand,look,cut,smile||bowl,cake,chair,couch,cup,dining_table,knife,spoon,wine_glass|Birthday girl holds knife at cake and looks down smiling.
46|look,jump,kick|run|bench,chair,sports_ball|Soccer player's extended leg follows kicking motion, feet off ground; running phase not separable.
47|hold,sit,talk_on_phone,smile||bowl,cell_phone,chair,cup,dining_table,wine_glass|Phone at ear and smiling.
48|hold,stand,look|eat,drink|bottle,bowl,cell_phone,cup,oven,sink,spoon|Cup and utensil held away from mouth at buffet.
49|hold,sit,look,read||bed,book,chair,couch,dog,laptop|Reclining man looking down at open book.
50|hold,stand,talk_on_phone,point||cell_phone,laptop,tie|Engineer holds phone to ear and points outward; laptop held by second person.
51|hold,sit,look|eat,work_on_computer|chair,couch,dining_table,keyboard,laptop,mouse,pizza,potted_plant|Fork over plate, laptop open alongside. Neither bite nor typing at instant is visible.
52|hold,look,cut,smile||cake,chair,cup,dining_table,knife,spoon|Child holds knife cutting decorated cake.
53|stand,look,run|kick|chair,sports_ball|Footballer runs/dribbles toward ball; exact foot-ball contact not visible.
54|hold,stand,look,talk_on_phone||cell_phone,remote,tv|Back-facing long-haired target with phone held at ear.
55|hold,stand,drink||bottle,bowl,chair,cup,dining_table,sink|Glass at lips, clear drinking.
56|hold,sit,look,read||bench,book,chair|Seated bench reader with open book in hands.
57|lay,smile,raise_hand|point|bed|Girl lying in bed makes two-finger pose near face; not definite pointing.
58|sit,smile|eat|chair,cup,dining_table,pizza|Man looks at camera, food plate in front; no bite action visible.
59|hold,stand,cut,smile||cake,chair,cup,knife,wine_glass|Wedding couple jointly hold cake knife.
60|stand,look,run|kick|chair,sports_ball|Boy runs beside soccer ball; precise kick contact not observed.
61|hold,sit,talk_on_phone||bottle,cell_phone,chair|Seated tattooed man holds phone to ear.
62|hold,stand,smile,raise_hand|drink|bottle,carrot,chair,cup,dining_table,umbrella|Woman raises carrots and holds glass away from mouth.
63|hold,sit,look,read||book,chair,clock,couch|Seated man reading newspaper; book category is broad source document label.
64|look,lay,point||bed,book|Reclined reader points toward book/page.
65|hold,sit,eat||chair,dining_table,donut|Child biting sprinkled donut, hands at mouth.
66|hold,stand,look,cut||cake,chair,dining_table,knife,tie|Ceremonial cake knife held to cake by uniformed men.
67|stand,look,run,smile|kick|chair,handbag,sports_ball|Girl runs with soccer ball, kick contact not visible.
68|hold,sit,look,talk_on_phone|eat|bench,bottle,bowl,broccoli,chair,cup,dining_table,fork,knife,wine_glass|Woman on patio holds phone to ear, food remains on plate.
69|hold,sit,drink||chair,couch,wine_glass|Wine glass at mouth.
70|hold,sit,look,read||book,chair,dog|Girl looks down at open book; dog on floor nearby.
71|smile,bend|point|toilet|Man leans smiling by toilet. Hand rests on ledge rather than clear index-finger pointing.
72|sit,smile|eat|bottle,chair,dining_table,hot_dog,sandwich|Woman smiles toward camera with food plate, no bite.
73|hold,stand,look,cut||cake,chair,dining_table,knife,remote|Woman cuts cake.
74|stand,look,run|kick|chair,sports_ball|Soccer target's box overlaps another player; marked target intended right white-shirted player. Foot-ball contact not shown.
75|hold,sit,look,talk_on_phone|work_on_computer|book,chair,laptop,tie|Printed newspaper page includes office photograph; phone at ear. Treat as depicted scene, not direct camera observation. Headline text can confound.
76|hold,stand,smile|drink|bottle,chair,cup,dining_table,wine_glass|Group wine tasting, target glass below face; not sipping at instant.
77|hold,sit,look,talk_on_phone,read||book,cell_phone,chair,dining_table|Man reads paper while holding phone at ear.
78|hold,sit,look,work_on_computer,point||laptop|Black image/frame or display border surrounds photograph of laptop user; not pristine unframed scene. Raised index finger and computer use visible.
79|hold,sit,look|eat|bottle,bowl,chair,cup,dining_table,spoon,tv|Woman foreground holds utensil above plate, away from mouth.
80|hold,stand,cut||bottle,cake,chair,cup,dining_table,knife,wine_glass|Cropped upper body and hands cut cake.
81|stand,look,run|kick|backpack,chair,sports_ball,umbrella|Boys run competing for ball; precise kick contact not established.
82|hold,sit,talk_on_phone||bottle,cell_phone,chair,cup,dining_table|Phone at right ear, other hand near left ear/head.
83|hold,sit,smile|eat,drink|bottle,chair,dining_table,potted_plant,vase,wine_glass|Glass below lips, no bite/drink. Food/drink context alone not enough.
84|hold,sit,look,read||cell_phone,couch,cup,dining_table,laptop,tie|Man looking down at open reading material.
85|smile,point,sit||bed|Woman smiling on bed points at illustrated pillow/map.
86|sit,smile|eat|bowl,chair,cup,dining_table,fork,knife,potted_plant,spoon,tie|Man poses smiling with plate; not presently biting.
87|hold,stand,cut,smile||cake,chair,dining_table,fork,knife,spoon,wine_glass|Uniformed men cut ceremonial cake.
88|stand,look,jump,run|kick|bench,chair,sports_ball,umbrella|Blue soccer player airborne near ball. Cannot certify precise kick contact from frame.
89|hold,sit,talk_on_phone||bowl,cell_phone,chair,couch,dining_table,knife|Phone to ear while seated.
90|hold,sit,look|drink,work_on_computer|cup,dining_table,laptop,sandwich|Both hands around paper cup below mouth, laptop open; no visible sip/keyboard input.
91|hold,stand,look|read|backpack,book,bowl,cup,dining_table,handbag,knife,oven,refrigerator|Woman holds clipboard/book against body and looks aside rather than reading it.
92|stand,smile,point||refrigerator|Open-palm presenting gesture directed toward open refrigerator; broad pointing/presenting, not narrow index-point.
93|hold,sit,look,eat||chair,couch,cup,dining_table,handbag,pizza,tv|Pizza/food near mouth while seated at crowded table.
94|hold,stand,look,cut||bench,bottle,cup,dining_table,dog,fork,knife,oven,potted_plant,wine_glass|Man carves meat with knife at table.
95|stand,look,kick|run|backpack,chair,sports_ball|Raised kicking leg near ball; not clear running stride.
96|stand,look|talk_on_phone,work_on_computer|chair,laptop|Man rests hand on chin looking at laptop; no phone at ear and no keyboard input visible.
97|hold,sit,smile|eat,drink|bowl,broccoli,chair,cup,dining_table,fork,potted_plant|Child holds cup/utensil away from open smiling mouth; actual bite/drink not visible.
98|hold,sit|read|book,cell_phone,couch,cup,potted_plant|Man has open book on lap but head turns toward others, not currently reading.
99|stand,point||clock,fork,knife,microwave,spoon|Man points toward hanging cookware.
100|sit,stand,walk||bowl,chair,clock,cup,dining_table|Large crowded cafe under giant clock; individual tiny actions/count not certifiable. Refrigerator/vase source claims not clearly verified.
101|stand,bend||chair,clock,laptop|One visible woman at far-right chair; classroom projection screen not necessarily literal television. Count1 identifiable occupant.
102|||chair,dining_table,laptop,mouse|Meeting room; distant shapes near screen ambiguous occupants, so presence/count not certified. Projection screen visible.
103|stand,sit||chair,keyboard,laptop|Curved conference desks with several real people at rear; inspected original441293.jpg. Do not infer no people from absence of VCOCO named actors.
104|||chair,dining_table,umbrella|Outdoor cafe tables; no clearly identifiable foreground occupant, distant doorway/reflection uncertainty prevents exhaustive absence.
105|sit,stand,walk||chair,clock,dining_table|Crowded plaza with monumental clock; many tiny people, exact count/action details unknown.
106|||chair,dining_table,umbrella|Stone ruin cafe with stacked/open umbrellas and chairs; possible distant figures too tiny for certified global absence.
107|sit,drink||bottle,chair,dining_table,wine_glass|Two clearly visible diners at pub table; right man glass near mouth. Foreground bag present. Count2 identifiable people.
108|sit,stand||chair,cup,dining_table,fork,knife,wine_glass|Banquet crowd, posture evident, exact count not certified.
109|sit,stand||chair,laptop|Lecture audience laptops and one presenter on stage. Projection is not automatically physical TV; phone/cup small labels not certified.
110|||chair,dining_table,keyboard,laptop,mouse,tv|Empty classroom/meeting setup, no identifiable occupants. Physical wall monitors plus projection screen.
111|||book,chair,laptop,mouse|Empty computer/headset classroom, no visible occupants.
112|||chair,dining_table,umbrella|Outdoor seating; distant seated-like shapes/reflections prevent strong no-person claim at this scale.
113|sit,work_on_computer||backpack,bench,chair,dining_table,laptop|Group works on laptops at table; exact crowded count not certified.
114|stand,look||book,chair,cup,laptop,mouse|Group stands behind laptop-filled table, hands mostly crossed or away from keyboards. Do not label computer use just from laptops present.
115|||bench,chair,dining_table,umbrella|Stylized mostly monochrome canal photo with colored umbrellas; distant people unclear, no exact absence.
116|sit,work_on_computer||chair,laptop|One visible man uses laptop in curved classroom seating. Count1 identifiable person.
117|sit,smile||bench,bowl,chair,cup,dining_table,tie,wine_glass|Family foreground dining with many background diners; exact global count unknown.
118|sit,stand||chair,dining_table,horse,potted_plant,umbrella|Pony/horse foreground at outdoor cafe; real people seated/standing behind it.
119|||chair,dining_table,potted_plant,vase,wine_glass|Decorated banquet hall; distant dark forms may be people, cannot certify global absence.
120|sit||bottle,chair,clock,cup,dining_table,tie|Crowded pub group poses at table; many partial diners.
121|||sink,toilet|Display/storage of sinks and toilets, no visible people.
122|sit||bowl,chair,cup,dining_table,fork,knife|Partial diner torso and breakfast toast; source hot_dog/donut labels are not clearly supported and must not force food misclassification.
123|sit,walk,stand,ride||chair,dining_table,motorcycle,potted_plant|Motorcyclist foreground and distant cafe pedestrians/diners.
124|||bowl,chair,laptop,mouse|Empty laptop classroom; projection screen present, literal TV category ambiguous.
125|||chair,laptop|Empty tiered classroom with laptops/chairs, no people visible.
126|sit||chair,cup,dining_table,fork,knife,pizza,vase,wine_glass|Two women foreground plus background restaurant occupants; exact global count not certified.
127|sit,stand||chair,couch,cup,dining_table,laptop,potted_plant,umbrella|Indoor cafe with group at middle table and other distant people.
128|sit||bowl,chair,cup,dining_table,spoon,wine_glass|Several diners seated at long table, gaze/utensil details mixed.
129|||chair,dining_table,fork,knife,vase,wine_glass|Set banquet tables with no visible occupants.
130|sit,stand||chair,dining_table,potted_plant,umbrella|Canal-side cafe crowd; source bird too tiny to certify here.
131|sit,clap||chair,cup,dining_table|Gym banquet, foreground diners visibly clap hands; handbag/TV labels not individually certified.
132|sit,stand||bottle,chair,cup,dining_table,fork,knife,tie,wine_glass|Group posing around restaurant table, server/person standing behind.
133|sit,stand,walk,work_on_computer||backpack,bottle,chair,dining_table,keyboard,laptop,tv|Hackathon/computer tables, some working and some walking/standing. Not all source small items are verified.
134|sit||bottle,chair,cup,dining_table,fork,knife,tie,wine_glass|Banquet conversation, many diners; exact count and speaking semantics not certified.
135|sit,work_on_computer||bottle,chair,cup,keyboard,laptop,mouse|Men operating laptops around cable-covered table; foreground cropped hand may be extra person, avoid exact count.
136|stand,hold,smile||chair,dining_table,pizza,potted_plant,tie|Two people hold pizza; boat appears painted in wall mural, not a physical boat in room. Count2 physical people.
137|stand,hold||chair,dining_table,frisbee,umbrella|Woman holds frisbee at chest beside cafe furniture. Count1 visible person.
138|stand,hold||banana,chair,dining_table|Man by banana stall, other background/partial people may exist; no exact count.
139|sit||bowl,chair,dining_table,fork,knife,spoon,umbrella,wine_glass|Mountain restaurant with foreground and background diners; phone source label not clearly certified.
140|stand,sit,use_phone,work_on_computer||backpack,bottle,cell_phone,chair,cup,dining_table,donut,laptop,tv|Two foreground standing people look at handheld devices; computer users seated behind.
141|sit||bottle,bowl,chair,cup,dining_table,knife,spoon,vase,wine_glass|Crowded ornate dining hall, posture-only labels reliable.
142|sit,work_on_computer||book,cell_phone,chair,dining_table,handbag,laptop,tie|Two men at meeting table with laptops; screen on wall is projection. Count2 visible people.
143|sit,stand||bottle,chair,dining_table,knife,pizza,potted_plant,tv,wine_glass|Pub with foreground pizza and background patrons/server.
144|sit,stand||bottle,chair,cup,dining_table,handbag,tv|Group around restaurant table plus standing server.
145|sit,stand||bottle,chair,dining_table,vase,wine_glass|Outdoor banquet crowd, exact count/individual actions unknown.
146|sit,stand,run,hold||bench,chair,sports_ball|Basketball court action and audience; ball held, shot release not visible, do not force throw label.
147|sit,look||bench,boat,chair,dining_table,potted_plant|Canal cafe man rests hand near face while looking toward water; do not infer phone.
148|||chair,couch,suitcase|Stacked luggage in room, no visible people; laptop source label not clearly resolved.
149|||book,chair,couch,dining_table,potted_plant|Library/lounge interior with fireplace, no visible people.
150|||chair,keyboard,laptop,mouse,tv|Dark control room with many monitors, no identifiable occupants. Strong shadows leave minor hidden-person limitation.
151|sit||cake,chair,dining_table,potted_plant|Multi-tier cake foreground, distant reception guests behind; no exact count.
152|sit,stand,smile||chair,cup,dining_table,pizza|Smiling seated man, another person partially visible standing behind; count2 identifiable physical people, screen images excluded.
153|||boat,chair,dining_table,umbrella|Beach cafe empty foreground; distant water/boats do not certify absence of tiny occupants.
154|sit,stand||chair,laptop|Conference audience and panel, projection screen. Multiple partially occluded people, no exact count.
155|sit,stand,work_on_computer||chair,laptop|Dark lecture room, audience laptop user and stage presenter.
156|||chair,dining_table,microwave|Empty cafeteria with tables/chairs and microwaves at back.
157|sit,stand,hold||bowl,cake,chair,cup,dining_table,microwave,potted_plant,spoon,vase|Scouts/young people at kitchen table; multiple foreground and distant people, no exact count.
158|sit,stand,walk||bicycle,car,chair,dining_table,fire_hydrant,parking_meter,potted_plant,truck|Street cafe with pedestrians and diners; source vase tiny not certified.
159|sit,smile|drink|car,chair,cup,dining_table,fork,knife,pizza,wine_glass|Four men at foreground table plus background people. Glass at back man's chin is not definite sip.
180|hold,sit,smile|eat|chair,cup,dining_table,handbag,sandwich|Woman poses with sandwich away from mouth; eating not currently visible.
181|hold,sit,ride,look||car,cow,horse,truck|Rodeo rider on horse holding rope, looking toward cattle.
182|stand,look,run||backpack,frisbee|Gloved player running/ready posture on field; no disc release/contact by target.
183|stand,look||bottle,chair,cup,dining_table,laptop,mouse,tv|White-shirted man looks at monitors beside another man; no keyboard/phone action certified.
184|hold,stand||skis|Group poses with skis, not currently skiing.
185|hold,look|throw|frisbee|Disc held in preparation; throwing/release is not directly visible, not necessarily stand/run because deep lunge.
186|hold,sit,look,use_phone||bowl,cell_phone,chair,cup,dining_table,fork,spoon,wine_glass|Both hands at phone and gaze down; phone use, no phone-to-ear call.
187|sit,look,hand_near_face||cake,cup,dining_table,fork,knife,potted_plant,spoon|Girl rests hand near side of head while watching cake; no evidence of rubbing eyes or phone.
188|sit,look|work_on_computer|bottle,cell_phone,chair,cup,dining_table,fork,laptop,mouse,tv|Blue-shirted target looks aside near laptop, active keyboard operation ambiguous at instant.
189|stand,smile||backpack,cell_phone,handbag,teddy_bear|Woman with red scarf in crowd, standing; slight smile.
190|sit,look,eat||bowl,cup,dining_table,spoon|Child has mouth open as spoon/food approaches; feeding/eating supported, utensils may be held by adjacent adult.
191|stand,look||backpack,handbag,horse,stop_sign|Girls stand chatting near carriage horses; no dynamic action needed.
192|hold,stand,look,cut|eat|bottle,bowl,chair,cup,dining_table,fork,knife,wine_glass|Man cuts food over plate; no bite at mouth.
193|hold,stand,run|hit|sports_ball,tennis_racket|Source is multi-panel tennis collage; marked target ready with racket rather than visible ball contact. Must tag collage condition, not a pristine single view.
194|hold,sit,ride||chair,motorcycle,traffic_light|Police officer riding motorcycle, hands on controls.
195|hold,sit,ride||bicycle,car,traffic_light,truck|Cyclist riding through street, hands on handlebars.
196|stand,snowboard||snowboard|Person rides/stands on snowboard, other riders behind.
197|stand,hold,look,smile|throw|chair,dining_table,frisbee|Woman holds disc ready near waist; no release shown, exact throw should stay uncertain.
198|sit,look,carry,work_on_computer||backpack,bottle,chair,dining_table,laptop|Back-facing target with backpack operates laptop/pointing device at group table.
199|hold,stand,cut,smile||cake,dining_table,knife,tie|Ceremonial cake-cutting men jointly hold knife, smiling.
'''
records=[]
for line in DATA.splitlines():
    if not line:continue
    i,actions,unclear,objects,notes=line.split('|',4);i=int(i);s=scenes[i]
    target=next((p for p in s['people'] if p.get('is_target') or str(p['id'])==str(s.get('target_person_id'))),None)
    observed=actions.split(',') if actions else []
    rec={'scene_id':s['scene_id'],'local_index':i,'source_global_index':i+200,'target_person_id':str(target['id']) if target else None,
         'verified_target_actions':observed if target else [],'global_visible_actions':observed,'unclear_source_actions':unclear.split(',') if unclear else [],
         'visible_objects':objects.split(',') if objects else [],'objects_exhaustive':False,
         'person_present':True if observed or target else None,'person_count_visible':None,
         'source_target_positive_actions':target['actions_positive'] if target else [],
         'notes':notes,'reviewer':'evaluation_protocol','reviewer_type':'assistant_visual',
         'review_artifact':str(P/'review_core_last200_grid'/f'sheet_{i//8:02d}.jpg'),
         'reviewed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'review_scope':'Independent visual review of full-context thumbnail and target crop; original441293 also reviewed. Positive visible subset only; no claim of exhaustive object/action labels or human verification.',
         'negative_review_scope':'VCOCO source0 states retain published-annotation provenance; not silently upgraded to exhaustive locally verified absence.'}
    if i in (110,111,121,124,125,129,148,149,150,156):rec.update(person_present=False,person_count_visible=0)
    if i in (101,116,137):rec.update(person_present=True,person_count_visible=1)
    if i in (107,136,142,152):rec.update(person_present=True,person_count_visible=2)
    if i in (75,78,193):rec['media_type']={75:'printed_photo',78:'display_or_framed_photo',193:'multi_panel_collage'}[i]
    if i==136:rec['depicted_objects_not_physical']=['boat']
    records.append(rec)
assert len(records)==180
(P/'core_audits_eval.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'n':len(records),'target':sum(r['target_person_id'] is not None for r in records),'complex':sum(100<=r['local_index']<160 for r in records)}))
