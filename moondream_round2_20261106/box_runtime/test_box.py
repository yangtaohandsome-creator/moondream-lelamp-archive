"""Resource evidence, resumability and selection tests; never load a model."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import benchmark_box as b


def guard():
    return dict(unit_returncode=0,returncode=0,profile='cpu',limits={'memory.max':12*2**30,'memory.swap.max':0},
        final=dict(memory_swap_current_bytes=0,forbidden_nvidia_fds=[],memory_events={},pss_plus_amd_resident_conservative_bytes=1))


class BoxTests(unittest.TestCase):
    def test_worker_saves_guard_identity_and_resumes_exact_question_repeat(self):
        from PIL import Image
        class Dummy:
            ready={'event':'ready'}
            command=['test-double-never-loads-a-model']
            calls=0
            def query(self,*args,**kwargs):
                self.calls+=1;return {'answer':'Yes','n_tokens':1}
            def close(self):pass
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);g=p/'guard-a0';g.mkdir();im=p/'frame.png';Image.new('RGB',(10,10)).save(im)
            ont=p/'ontology.json';b.atomic(ont,dict(abstention_phrases=['unclear']))
            task=dict(question_id='q1',scene_id='s1',source_group_id='g1',split='dev',suite='boundary',condition='verified_binary_predicate',task='binary',question='Is a person visible?',image_path=str(im),image_sha256=b.sha(im),answer_spec=dict(expected=True),annotation={},box_action_predicate=True)
            job=dict(config=dict(id='dummy',profile='cpu'),tasks=[task],output=str(p),phase='screen',ontology=str(ont),manifest_sha256='frozen',repeats=2)
            b.atomic(p/'job.json',job);dummy=Dummy()
            with patch.dict(b.os.environ,BOX_WORKER_INSIDE_GUARD='1',BOX_RUN_OUTPUT_DIR=str(g)),patch.object(b,'create',return_value=dummy):
                b.worker(p/'job.json')
            self.assertEqual(dummy.calls,2)
            self.assertTrue(all(r['guard_dir']==str(g) for r in b.rows(p/'runs.jsonl')))
            b.atomic(g/'run.json',guard());self.assertEqual(b.audit_job(p),[])
            with patch.dict(b.os.environ,BOX_WORKER_INSIDE_GUARD='1',BOX_RUN_OUTPUT_DIR=str(g)),patch.object(b,'create',return_value=dummy):
                b.worker(p/'job.json')
            self.assertEqual(dummy.calls,2)
            self.assertEqual(len(b.rows(p/'runs.jsonl')),2)
    def test_high_resolution_uses_verified_source_not_renamed_378_input(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);small=p/'small.png';large=p/'large.png'
            Image.new('RGB',(100,75)).save(small);Image.new('RGB',(640,480)).save(large)
            task=dict(image_path=str(small),source_input_path=str(large),source_input_sha256=b.sha(large),question='What is A doing?',question_id='a',task='action',condition='target_marked_378')
            paths,question,info=b.prepare_inputs(task,dict(input_edge=756),p)
            with Image.open(paths[0]) as actual:self.assertEqual(actual.size,(640,480))
            self.assertIn('high_resolution_source_path',info)
            task['source_input_sha256']='wrong'
            with self.assertRaises(RuntimeError):b.prepare_inputs(task,dict(input_edge=756),p)
    def test_oom_and_device_failure_not_hidden_by_outer_success(self):
        config=dict(memory_gib=12,profile='cpu')
        self.assertEqual(b.guard_errors(guard(),config),[])
        for key in ['oom_kill_detected','nvidia_device_violation','incomplete_inner_telemetry','resident_budget_violation']:
            g=guard();g[key]=True;self.assertIn(key,b.guard_errors(g,config))
        self.assertTrue(b.guard_errors(guard(),dict(memory_gib=10,profile='cpu')))

    def test_failed_guard_records_not_resumed_as_completed_work(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);g=p/'guard-a0';g.mkdir();v=guard();v['oom_kill_detected']=True
            b.atomic(g/'run.json',v)
            b.append(p/'runs.jsonl',dict(question_id='q',status='ok',guard_dir=str(g)))
            self.assertEqual(b.accepted_records(p,dict(profile='cpu')),[])
            b.atomic(g/'run.json',guard())
            self.assertEqual(len(b.accepted_records(p,dict(profile='cpu'))),1)

    def test_nominal_complete_requires_exact_question_ids_not_only_row_count(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);g=p/'guard-a0';g.mkdir();b.atomic(g/'run.json',guard())
            b.atomic(p/'job.json',dict(config=dict(profile='cpu'),tasks=[dict(question_id='q1'),dict(question_id='q2')],repeats=1,manifest_sha256='x'))
            b.atomic(p/'done.json',dict(status='complete',expected=2));b.atomic(p/'load.json',{})
            for q in ['q1','q1']:
                b.append(p/'runs.jsonl',dict(question_id=q,repeat=0,status='ok',guard_dir=str(g),manifest_sha256='x',fresh=True))
            errors=b.audit_job(p)
            self.assertIn('duplicate question/repeat identities',errors)
            self.assertIn('question/repeat identities differ from exact expected set',errors)

    def test_fast_positive_only_open_answers_cannot_win_quality_selection(self):
        fake=dict(status='complete',summary=dict(ok=1,p50_s=.01,known_state_lexical_proxy_f1_not_accuracy=1))
        self.assertEqual(b.rank([(dict(id='unverified'),fake)]),[])
        confident=dict(status='complete',summary=dict(ok=4,p50_s=3,open_action_positive_recall=.5,binary_action_predicates=dict(macro_f1_two_class=.8,coverage=1,mean_fpr=.1)))
        self.assertEqual(b.rank([(dict(id='verified'),confident)])[0][0]['id'],'verified')

    def test_slow_or_abstaining_poor_quality_is_not_speed_winner(self):
        def item(score,seconds,coverage=1):
            return dict(status='complete',summary=dict(ok=10,p50_s=seconds,open_action_positive_recall=.5,binary_action_predicates=dict(macro_f1_two_class=score,coverage=coverage,mean_fpr=.1)))
        results=b.rank([(dict(id='good'),item(.8,3)),(dict(id='fast_bad'),item(.1,.1)),(dict(id='abstain'),item(1,.01,.1))])
        self.assertEqual(results[0][0]['id'],'good')
        self.assertNotIn('fast_bad',[c['id'] for c,d in results])


if __name__=='__main__':unittest.main()
