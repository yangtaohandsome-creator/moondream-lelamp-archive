import argparse
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from cue_ablation import parse_people, score_question, rows, read, HERE


class CueTests(unittest.TestCase):
    def setUp(self):
        self.ontology=read(HERE/'frozen/boundary.ontology.json')
        self.q=dict(question_id='q',scene_id='s',source_group_id='s',split='test',
            tags=dict(cue='unmarked',probe_mode='grounded',target_normalized_box=[.1,.1,.3,.9]),
            answer_spec=dict(positive=['drink']))

    def run_record(self,answer):
        return dict(config_id='m',status='ok',answer=answer,fresh=True,outer_client_e2e_s=1)

    def test_same_prompt_cap_truth_and_pixels_dimensions_in_every_frozen_pair(self):
        questions=rows(HERE/'frozen/cue_ablation.questions.jsonl')
        self.assertEqual(len(questions),320)
        by={(q['scene_id'],q['tags']['probe_mode'],q['tags']['cue']):q for q in questions}
        self.assertEqual(len(by),320)
        for (scene,mode,cue),q in by.items():
            pair=by[scene,mode,'unmarked' if cue=='marked' else 'marked']
            self.assertEqual(q['question'],pair['question'])
            self.assertNotIn('red outline',q['question'])
            self.assertEqual(q['max_tokens'],pair['max_tokens'])
            self.assertEqual(q['answer_spec'],pair['answer_spec'])
            self.assertEqual(q['tags']['target_normalized_box'],pair['tags']['target_normalized_box'])
            self.assertEqual(q['tags']['actual_pixels'],pair['tags']['actual_pixels'])
            self.assertNotEqual(q['image_sha256'],pair['image_sha256'])

    def test_correct_action_on_wrong_person_never_earns_target_credit(self):
        answer=json.dumps(dict(people=[dict(box=[.6,.1,.9,.9],actions=['drinking']),
                                       dict(box=[.1,.1,.3,.9],actions=['standing'])]))
        out=score_question(self.q,self.run_record(answer),self.ontology)
        self.assertTrue(out['format_ok']);self.assertTrue(out['target_hit'])
        self.assertEqual(out['recall'],0)

    def test_matched_person_actions_earn_credit(self):
        answer=json.dumps(dict(people=[dict(box=[.1,.1,.3,.9],actions=['drinking'])]))
        out=score_question(self.q,self.run_record(answer),self.ontology)
        self.assertEqual(out['recall'],1)
        self.assertEqual(out['best_iou'],1)

    def test_normalized_invalid_boxes_not_rescaled_or_repaired(self):
        for box in ([10,20,30,90],[.3,.1,.1,.9],[True,.1,.3,.9],[float('nan'),.1,.3,.9]):
            answer=json.dumps(dict(people=[dict(box=box,actions=['drinking'])]))
            self.assertEqual(parse_people(answer),(False,[]))

    def test_format_failure_separate_from_valid_empty_detection(self):
        bad=score_question(self.q,self.run_record('The person is drinking.'),self.ontology)
        empty=score_question(self.q,self.run_record('{"people":[]}'),self.ontology)
        self.assertFalse(bad['format_ok']);self.assertTrue(empty['format_ok'])
        self.assertFalse(empty['target_hit']);self.assertEqual(empty['recall'],0)

    def test_global_action_mention_does_not_claim_target_found(self):
        q=copy.deepcopy(self.q);q['tags']['probe_mode']='global'
        out=score_question(q,self.run_record('Someone is drinking.'),self.ontology)
        self.assertEqual(out['recall'],1);self.assertFalse(out['target_hit'])

    def test_new_temporal_supervisor_runs_supplement_first_without_worker_recursion(self):
        import runner
        args=argparse.Namespace(worker=False,phase='temporal',only='md31_q4_cpu',limit=None,
                                manifest='temporal',freeze='temporal',suite='temporal',split='all')
        with patch.object(runner,'supervise') as launch,patch.object(runner,'atomic'):
            runner.dispatch(args)
        self.assertEqual([c.args[0].phase for c in launch.call_args_list],['cue_ablation','temporal'])
        args.worker=True
        with patch.object(runner,'supervise') as launch,patch.object(runner,'execute') as worker:
            runner.dispatch(args)
        launch.assert_not_called();worker.assert_called_once_with(args)

    def test_supplement_failure_prevents_temporal_stage_from_skipping_it(self):
        import runner
        args=argparse.Namespace(worker=False,phase='temporal',only='md31_q4_cpu',limit=None,
                                manifest='temporal',freeze='temporal',suite='temporal',split='all')
        with patch.object(runner,'supervise',side_effect=RuntimeError('retry')) as launch:
            with self.assertRaises(RuntimeError):runner.dispatch(args)
        self.assertEqual(launch.call_count,1)


if __name__=='__main__':unittest.main()
