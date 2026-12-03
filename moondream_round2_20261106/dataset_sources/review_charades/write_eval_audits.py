# This file records observations actually made by evaluation_protocol using view_image.
# It is not an automatic label verifier and does not inspect any model output.
import datetime,json
from pathlib import Path
P=Path(__file__).resolve().parent
index=json.loads((P/'index.json').read_text())
# video_id, source-target visible in THESE FIVE samples, visible sequence actions,
# explicit per-frame visible actions, observation. Frame indices are zero based.
records=[
('6ALEL',True,['dress'],[['raise_hand','stand'],['dress','stand'],['dress','stand'],['dress','stand'],['stand']], 'Red/pink outer garment is being put on/adjusted, then worn. Broad dressing, not evidence for a specific coat category.'),
('49QXY',True,['undress'],[['undress','stand'],['stand'],['stand'],['stand'],['stand']], 'Plaid shirt is worn at frame0 and removed by frame1; later shirtless standing. Do not label every shirtless frame as undressing.'),
('U5CDS',True,['sit_down'],[['stand'],['stand'],['bend'],['sit'],['sit']], 'Standing at table becomes seated on stool between frames2/3.'),
('U6KQ7',None,['stand','walk'],[['stand'],['stand'],['stand'],['walk'],['walk']], 'Main black-shirted person is already standing in frame0 and walks to doorway. Other people partly occluded; sit-to-stand transition not clearly sampled.'),
('DPBID',None,['sit','read','hand_near_face'],[['sit','read'],['sit','read'],['sit','hand_near_face'],['sit','read'],['sit','read']], 'Seated person with book/paper, hand briefly near temple/eyeglasses. Cannot distinguish hair-fixing from touching glasses at this scale.'),
('VWFJA',None,['stand','open_refrigerator'],[['stand','open_refrigerator']]*5, 'Dark hooded person opens refrigerator. Phone/talking is not visually distinguishable in sampled frames; do not infer from annotation.'),
('ODM20',True,['drink'],[['sit','drink'],['sit','drink'],['sit','drink'],['sit','drink'],['sit','hold']], 'Red mug clearly at mouth in frames0-3, lowered at4.'),
('C9HLB',True,['work_on_computer'],[['sit','work_on_computer']]*5, 'Laptop on lap with hands at keyboard and gaze at screen throughout.'),
('1TAMK',None,['hold','stand'],[[],[],['stand','hold'],['stand','hold'],['stand','hold']], 'First2 frames empty doorway; then close upper body holding broom. Legs/gait not visible, so running cannot be certified from these samples.'),
('N30A9',None,['stand','bend','sink_interaction'],[['stand','sink_interaction'],['stand','sink_interaction'],['bend','sink_interaction'],['stand','sink_interaction'],['stand']], 'Person at sink, hands mostly hidden; could be washing hands/face/objects. Source-specific handwashing lacks clear hand/water detail.'),
('MSCYV',None,['sit','recline'],[['sit','recline'],['sit','recline'],['sit','recline'],['sit'],['sit']], 'Reclined chair posture changes toward upright; actual sleep/awakening is not visually established.'),
('GT43R',None,['stand','hand_near_face'],[['stand'],['stand','hand_near_face'],['stand','hand_near_face'],['stand'],['stand']], 'Face/arm covering movement by sink could be sneeze, cough or wiping. Exact sneeze not identifiable from sparse stills.'),
('LU3SU',True,['dress'],[['stand','hold'],['stand','hold'],['stand','hold'],['stand','dress'],['stand','dress']], 'Lifts black long-sleeved outer garment and inserts arms. Broad dressing; do not require coat label.'),
('X6B0P',False,['stand','bend','hold','sit'],[['stand'],['bend'],['bend','hold'],['sit','hold'],['sit','hold']], 'Already shirtless at first sampled frame; bends to pick up gray clothing and sits holding it. No clothing removal shown in this five-frame subset.'),
('E51QT',True,['sit_down'],[['lay'],['stand'],['stand'],['sit'],['lay']], 'Red-shirted person appears standing then sits on couch and reclines; another person already reclines.'),
('D2VU8',True,['stand_up'],[['sit'],['sit'],['stand_up'],['stand'],['stand']], 'Woman seated on couch rises between1/2 then stands/turns.'),
('QX89T',True,['fix_hair'],[['sit','touch_head'],['sit','touch_head'],['sit','touch_head'],['sit','touch_head'],['sit','touch_head']], 'Seated facing mirror repeatedly places hands on/behind hair; hair adjustment visible. Not rubbing eyes.'),
('HC5JH',None,['stand','hold'],[['stand','hold']]*5, 'Person by glass doors holds small item around torso; exact phone/camera talking cannot be certified, including possible offscreen partner.'),
('6YGBD',True,['drink'],[['sit','drink'],['sit','drink'],['sit','hold'],['sit','hold'],['sit','hold']], 'Glass at mouth in0/1, lowered while looking toward laptop2-4.'),
('MUAR4',True,['work_on_computer'],[['sit','work_on_computer']]*5, 'Seated at desk with hands extended toward keyboard/screens. Computer use clear; laptop versus desktop must not be over-specified.'),
('QXEWB',True,['run','bend'],[['walk'],['bend'],['run'],['run'],['run']], 'Person bends by low table then moves away with bent arms and running posture across samples. Sparse frames still limit cadence evidence.'),
('ZNH10',False,['lay'],[['lay']]*5, 'All5 frames show person lying on bed under/next to cloth. No sink or handwashing; sampled source target is unsupported.'),
('80E3X',True,['wake_up','sit_up'],[['lay'],['lay','raise_hand'],['sit_up'],['sit'],['sit']], 'Under blanket on bed, moves from lying to sitting on bed edge. Operational observable meaning is getting up from rest, not proof of prior sleep state.'),
('IJZI1',None,['stand','hold','hand_near_face','bend'],[['stand','hold'],['stand','hand_near_face'],['stand','hold'],['stand'],['bend']], 'White tissue near nose at1, later lowered/bending. Sneeze versus nose wiping/blowing cannot be distinguished.'),
('WZDXS',True,['dress'],[['stand','raise_hand'],['stand','dress'],['stand','dress'],['stand'],['stand']], 'Black outer garment goes over red shirt and is worn by2 onward. Broad dress; no need to call it a coat.'),
('95HQC',True,['undress'],[['stand'],['stand','undress'],['stand','undress'],['stand','undress'],['stand','hold']], 'Dark T-shirt lifted over head across1-3, removed by4.'),
('YQ2M5',True,['sit_down'],[['stand'],['stand'],['bend'],['sit'],['sit']], 'Person on stairs lowers to sit on step by3/4.'),
('STYTN',None,['sit','get_up_from_floor'],[['sit'],['sit'],['get_up_from_floor'],[],[]], 'Person seated on floor begins pushing up; last2 frames no person in view. Completed standing not visible; cannot certify stand_up.'),
('Q7RK6',True,['fix_hair'],[['stand','hold'],['stand'],['stand','touch_head'],['stand'],['stand','hand_near_face']], 'At2 hand reaches hair/head before lowering. Supports touching/fixing hair, but precise grooming motion weak and no eye-rubbing evidence.'),
('V5XKZ',True,['talk_on_phone'],[['stand','talk_on_phone'],['stand','talk_on_phone'],['stand','talk_on_phone'],['stand','talk_on_phone'],['stand','hand_near_face']], 'Device held at ear in first4 frames, on staircase.'),
('SR8IK',True,['drink'],[['sit','hold'],['sit','hold'],['sit','drink'],['sit','drink'],['sit','drink']], 'Small seated person brings cup to mouth. Also inspected original SR8IK_03.jpg to verify cup/mouth relation; not just hand-near-face.'),
('VDK6L',True,['work_on_computer'],[['sit','work_on_computer']]*5, 'Seated woman works on laptop in lap; separate standing man looks at handheld item. Attribute computer action to seated woman.'),
('VS2RI',True,['run'],[['stand','bend'],['bend'],['run'],['run'],['run']], 'Boy leaves window/couch area with running posture and bent arms by2-4.'),
('ORD96',None,['sink_interaction','stand'],[['stand','sink_interaction']]*5, 'Hands reach basin near metal dishes and bowls. Exact washing hands versus handling dishes ambiguous at sheet scale.'),
('KKONU',True,['wake_up','sit_up'],[['lay','raise_hand'],['lay'],['sit_up'],['sit'],['sit']], 'Person under blanket raises arm then sits up. Treat awakening as visible get-up-from-rest proxy, not mental-state claim.'),
('974TA',None,['stand','hold','hand_near_face'],[['stand','hold'],['stand','hand_near_face'],['stand','raise_hand'],['stand','hand_near_face'],['stand']], 'Hand/arm moves near face while holding item by cabinet. Sneeze cannot be distinguished from ordinary face movement.'),
('QOYH2',True,['dress'],[['stand','dress'],['stand','dress'],['stand','dress'],['stand'],['stand']], 'Blue outer garment fitted over shirt; adjusts sleeves/front. Broad dressing.'),
('RYDUK',False,['stand','hold','bend'],[['bend','hold'],['stand','hold'],['stand'],['stand'],['stand']], 'Dark purple top remains on in all5 frames; gray cloth already held at first and put away. No visible undressing event sampled.'),
('EYZX C'.replace(' ',''),None,['stand','hold'],[['stand','hold']]*5, 'Torso/lower-body partly cropped while handling patterned cloth by chair. No clear end seated posture; sit-down direction cannot be verified.'),
('6BXG4',True,['stand_up'],[['sit','hold'],['sit','hold'],['stand_up','hold'],['stand'],['stand']], 'Seated man holding mug rises between1/2 and walks toward sink.'),
('2CJC9',True,['fix_hair'],[['stand'],['stand'],['stand','touch_head'],['stand','touch_head'],['stand']], 'Facing mirror, hand on top of hair at2/3. Reflection is not a second person.'),
('TWZA4',True,['talk_on_phone'],[['stand','use_phone'],['stand','use_phone'],['stand','talk_on_phone'],['stand','talk_on_phone'],['stand','talk_on_phone']], 'Looks at phone0/1, raises phone to ear by2-4.'),
('1WWJZ',True,['drink'],[['stand'],['stand','hold'],['stand','drink'],['stand','hold'],['stand']], 'Cup raised to mouth at2 in kitchen, then lowered.'),
('S591U',True,['work_on_computer'],[['sit'],['sit','work_on_computer'],['sit'],['sit','work_on_computer'],['sit']], 'Seated on bed with dark laptop/keyboard in lap, hands working and gaze down at1/3. At other samples looking away or hand repositioning, do not force frame labels.'),
('75HWR',None,['walk','carry'],[['walk','carry'],['walk','carry'],['walk','carry'],[],[]], 'Man crosses room carrying tray. Sparse views do not distinguish fast walking from running; woman stays looking at phone.'),
('RCA3E',True,['wash_hands'],[['stand'],['wash_hands'],['wash_hands'],['wash_hands'],['wash_hands']], 'Close hands under running tap, rubbing/rinsing sequence clear; torso sometimes cropped.'),
('K801K',None,['lay'],[['lay'],['lay'],['lay'],['lay','hand_near_face'],['lay','hand_near_face']], 'Person remains lying on couch all5; slight hand/head movement does not establish awakening.'),
('R55C1',None,['sit','hand_near_face'],[['sit','hand_near_face'],['sit','hold'],['sit'],['sit','hand_near_face'],['sit','hand_near_face']], 'Seated at table with tissue/hand near nose/mouth intermittently; sneeze versus wiping/blowing nose ambiguous without denser motion/audio.'),
('YJQO3',True,['dress','adjust_tie'],[['stand','adjust_tie']]*5, 'Already wearing shirt, adjusting/tying necktie through sequence. Broad getting dressed supported; not putting on shirt or coat.'),
('S3FY2',True,['undress'],[['stand','raise_hand'],['stand'],['stand','undress'],['stand','undress'],['stand','hold']], 'Light overshirt present1/2, removed to reveal red/black sleeveless top3/4. Do not use green cloth held overhead as proof of shirt removal in frame0.'),
('4Y8FU',True,['sit_down'],[['stand'],['bend'],['kneel'],['sit'],['sit','raise_hand']], 'Man standing by bed climbs/kneels then settles sitting on bed3/4.'),
('BDNMB',False,['stand','hold'],[['stand','hold']]*5, 'Child already standing holding box throughout; no seated-to-standing transition in five sampled images.')
]
assert len(records)==52
lookup={x['video_id']:x for x in index}; out=[]
for n,(vid,visible,seq,frames,note) in enumerate(records,48):
    assert vid==index[n]['video_id'],(n,vid,index[n])
    out.append({'video_id':vid,'selection_action':lookup[vid]['selection_action'],'sequence_target_visible':visible,
       'target_visibility_status':'visible' if visible is True else 'not_visible_in_sample' if visible is False else 'ambiguous_or_insufficient',
       'sequence_observed_actions':seq,'static_frames':[{'frame_index':i,'visible_actions':a,'unclear_actions':[],'notes':'Visible posture only; source clip label not inherited.'} for i,a in enumerate(frames)],
       'notes':note,'reviewer':'evaluation_protocol','reviewer_type':'assistant_visual','review_artifact':str(P/f'sheet_{n//4:02d}.jpg'),
       'additional_review_artifacts':[ '/media/yangyue/新加卷/moondream_round2_20261106/images/charades/SR8IK_03.jpg'] if vid=='SR8IK' else [],
       'reviewed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'review_scope':'Five ordered sampled frames only; no audio, continuous video, or model answers inspected.'})
(P/'audits_eval.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'n':len(out),'visible':sum(r['sequence_target_visible'] is True for r in out),'not_visible':sum(r['sequence_target_visible'] is False for r in out),'ambiguous':sum(r['sequence_target_visible'] is None for r in out)}))
