import copy,json,tempfile,unittest
from pathlib import Path
try:
    from . import score,manifest,audit_tools
except ImportError:
    import score,manifest,audit_tools

ONTOLOGY=json.loads((score.HERE/'ontology.json').read_text())
def question():
    return {'question_id':'q1','scene_id':'s1','source_group_id':'v1','split':'dev','suite':'core','condition':'full_378',
       'image_path':'/tmp/image.png','image_sha256':'0'*64,'question':'What is the person doing?','task':'action',
       'answer_spec':{'ontology':'actions','positive':['drink'],'negative':['run'],'negative_evidence':'explicit VCOCO person/action label0','unknown':[],'determinable':True,'exhaustive':False},
       'annotation':{'level':'source_image','source_annotation':'vcoco.json#1','audit_status':'unreviewed','frame_verified':False}}
def run(answer):return {'config_id':'m','question_id':'q1','answer':answer,'status':'ok'}

class TestScoring(unittest.TestCase):
    def test_boundary_bins_follow_transformed_pixels_not_copied_source_bins(self):
        q=question();q['suite']='boundary';q['tags']=dict(paired_source_scene_id='s1',person_pixel_height=12.4,person_pixel_height_bin='16-31px',input_bbox_xyxy=[0,0,10,12.4],input_width=100,input_height=100,person_area_ratio=.05,person_area_bin='3-10%')
        tags=score.derived_input_tags(q)
        self.assertEqual(tags['person_pixel_height_bin'],'<16px')
        self.assertEqual(tags['source_person_pixel_height_bin'],'16-31px')
        self.assertEqual(q['tags']['person_pixel_height_bin'],'16-31px')
        self.assertAlmostEqual(tags['person_area_ratio'],.0124)
        self.assertEqual(tags['person_area_bin'],'1-3%')
    def test_negation_and_bounded_phrase(self):
        p=score.parse_labels('The person is not drinking, but is running.',ONTOLOGY,'actions')
        self.assertNotIn('drink',p['positive']);self.assertIn('drink',p['negative']);self.assertIn('run',p['positive'])
        self.assertNotIn('run',score.parse_labels('A runway is visible.',ONTOLOGY,'actions')['positive'])
    def test_uncertain_keyword_does_not_get_credit(self):
        r=score.score_one(question(),run('Cannot determine if the person is drinking.'),ONTOLOGY)
        self.assertEqual(r['tp'],0);self.assertEqual(r['positive_recall'],0);self.assertTrue(r['abstained'])
    def test_unknown_not_negative_and_not_certified_exact(self):
        r=score.score_one(question(),run('The person is drinking and walking.'),ONTOLOGY)
        self.assertEqual(r['tp'],1);self.assertEqual(r['fp'],0);self.assertEqual(r['unknown_claims'],['walk']);self.assertIsNone(r['exact'])
    def test_explicit_negative_wrong_person_action(self):
        r=score.score_one(question(),run('Running.'),ONTOLOGY)
        self.assertEqual(r['fp'],1);self.assertEqual(r['fn'],1)
    def test_count_conflicting_values_not_cherrypicked(self):
        self.assertIsNone(score.parse_count('There are two people, or maybe three.'))
        self.assertEqual(score.parse_count('There are two people.'),2)
        self.assertFalse(score.parse_binary('No, nobody is drinking.'))
        self.assertIsNone(score.parse_binary('There might be no one there.'))
    def test_all_abstention_cannot_win(self):
        q=question();q['answer_spec']['exhaustive']=True
        r=score.score_one(q,run('Unclear.'),ONTOLOGY)
        self.assertEqual(r['exact'],0);self.assertFalse(r['covered'])
        q['answer_spec']['determinable']=False
        r=score.score_one(q,run('Unclear.'),ONTOLOGY)
        self.assertEqual(r['exact'],1);self.assertTrue(r['correct_abstention'])
    def test_structured_triplet_requires_entity_assignment(self):
        q=question();q['task']='interaction';q['answer_spec']={'expected_triplets':[{'person':'A','action':'drink','object':'cup'}],'exhaustive':True,'determinable':True}
        r=score.score_one(q,run('[{"person":"B","action":"drink","object":"cup"}]'),ONTOLOGY)
        self.assertEqual(r['exact'],0);self.assertEqual(r['tp'],0)
    def test_iou_assignment(self):
        self.assertAlmostEqual(score.iou([0,0,10,10],[0,0,10,10]),1)
        self.assertEqual(score.iou([0,0,1,1],[2,2,3,3]),0)
    def test_tiers_never_silently_upgrade(self):
        q=question();self.assertEqual(score.score_tier(q),'published_annotation_proxy')
        q['annotation'].update(audit_status='human_verified',reviewer='assistant',reviewer_type='assistant_visual',frame_verified=True,reviewed_at='now',review_artifact='sheet.png')
        self.assertFalse(score.verified(q))
        q['annotation']['audit_status']='visual_verified';self.assertEqual(score.score_tier(q),'assistant_visual_verified')
    def test_group_bootstrap_does_not_count_variants_as_independent(self):
        rows=[{'source_group_id':'v1','exact':1}]*20+[{'source_group_id':'v2','exact':0}]
        r=score.bootstrap_groups(rows,repeats=100)
        self.assertEqual(r['n_source_groups'],2);self.assertEqual(r['estimate'],.5)
    def test_proxy_cannot_enter_human_headline(self):
        r=score.score_one(question(),run('Drinking.'),ONTOLOGY)
        a=score.aggregate([r],repeats=50)['m']
        self.assertEqual(a['headline_human']['n_questions'],0)
        self.assertEqual(a['tiers']['published_annotation_proxy']['n_questions'],1)
    def test_child_action_can_satisfy_parent_without_certifying_extra_detail(self):
        ont=copy.deepcopy(ONTOLOGY)
        ont['actions'].update(dress=['getting dressed'],put_on_jacket=['putting on a jacket'])
        ont['hierarchy']={'put_on_jacket':['dress']}
        q=question();q['answer_spec'].update(positive=['dress'],negative=[])
        r=score.score_one(q,run('Putting on a jacket.'),ont)
        self.assertEqual(r['positive_recall'],1)
        self.assertEqual(r['hierarchy_implied_positive'],['dress'])
        self.assertEqual(r['unknown_claims'],['put_on_jacket'])
        q['answer_spec']['positive']=['put_on_jacket']
        r=score.score_one(q,run('Getting dressed.'),ont)
        self.assertEqual(r['positive_recall'],0)
        self.assertEqual(r['coarse_parent_only'],['put_on_jacket'])
    def test_hierarchy_is_cycle_safe_and_negation_does_not_infer_parent(self):
        ont=copy.deepcopy(ONTOLOGY);ont['hierarchy']={'drink':['hold'],'hold':['drink']}
        self.assertEqual(score.label_ancestors({'drink'},ont),{'drink','hold'})
        q=question();q['answer_spec'].update(positive=['hold'],negative=[])
        r=score.score_one(q,run('Not drinking.'),ont)
        self.assertEqual(r['positive_recall'],0)
    def test_binary_metrics_require_explicit_truth_and_do_not_reward_abstention(self):
        q=question();q['task']='binary';q['answer_spec']={'expected':True,'claim_label':'phone_at_ear'}
        a=score.score_one(q,run('Yes.'),ONTOLOGY)
        q['question_id']='q2';q['scene_id']='s2';q['source_group_id']='v2';q['answer_spec']['expected']=False
        b=score.score_one(q,run('No.'),ONTOLOGY)
        m=score.binary_summary([a,b]);self.assertEqual(m['macro_f1'],1);self.assertEqual(m['coverage'],1)
        a['prediction']=None;a['exact']=0;b['prediction']=None;b['exact']=0
        m=score.binary_summary([a,b]);self.assertEqual(m['macro_f1'],0);self.assertEqual(m['coverage'],0)
        self.assertEqual(m['per_predicate']['phone_at_ear']['tn'],0)
        error=score.score_one(q,dict(config_id='m',status='error'),ONTOLOGY)
        self.assertFalse(error['expected']);self.assertEqual(error['exact'],0)
        self.assertEqual(score.binary_summary([error])['per_predicate']['phone_at_ear']['runtime_errors'],1)

class TestManifest(unittest.TestCase):
    def test_split_leakage(self):
        a=question();b=copy.deepcopy(a);b.update(question_id='q2',scene_id='s2',split='test')
        r=manifest.validate([a,b],ONTOLOGY,check_files=False)
        self.assertTrue(any('source group crosses' in e for e in r['errors']))
        self.assertTrue(any('hash crosses' in e for e in r['errors']))
    def test_clip_label_not_frame_truth(self):
        q=question();q['annotation']['level']='source_clip'
        self.assertFalse(manifest.validate([q],ONTOLOGY,check_files=False)['ok'])
    def test_negatives_need_evidence(self):
        q=question();del q['answer_spec']['negative_evidence']
        self.assertFalse(manifest.validate([q],ONTOLOGY,check_files=False)['ok'])
    def test_no_automatic_review_upgrade(self):
        q=question();review={'scene_id':'s1','decision':'accepted','reviewer':'test','reviewer_type':'assistant_visual','reviewed_at':'now','review_artifact':'sheet.png','question_reviews':[]}
        self.assertEqual(audit_tools.apply_reviews([q],[review])[0]['annotation']['audit_status'],'unreviewed')
        review['question_reviews']=[{'question_id':'q1','decision':'accepted','checked_answer_spec':True,'checked_visible_evidence':True}]
        self.assertEqual(audit_tools.apply_reviews([q],[review])[0]['annotation']['audit_status'],'visual_verified')
if __name__=='__main__':unittest.main()
