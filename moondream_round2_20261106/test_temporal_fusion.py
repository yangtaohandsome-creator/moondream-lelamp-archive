import unittest
from temporal_fusion import fuse


class FusionTest(unittest.TestCase):
    def setUp(self):
        self.qs=[dict(question_id=str(i),tags=dict(frame_index=i,frame_timestamp_s=float(i))) for i in range(5)]
        self.ontology=dict(actions={'sit':['sitting'],'stand':['standing']},abstention_phrases=['unclear'],negators=['not'],hedges=['maybe'])
        self.r={str(i):dict(status='ok',answer='sitting' if i<2 else 'standing',fresh=True,outer_client_e2e_s=2.0) for i in range(5)}

    def test_all_five_costs_count_without_inventing_transition(self):
        r=fuse(self.qs,self.r,self.ontology)
        self.assertEqual(r['total_five_frame_compute_s'],10)
        self.assertEqual(r['predicted_positive'],['sit','stand'])
        self.assertNotIn('stand_up',r['predicted_positive'])
        self.assertTrue(r['all_five_success'])

    def test_missing_result_is_incomplete_not_a_cached_speed_win(self):
        del self.r['3']
        r=fuse(self.qs,self.r,self.ontology)
        self.assertFalse(r['all_five_success'])
        self.assertIsNone(r['total_five_frame_compute_s'])

    def test_reused_frame_cannot_be_reported_as_fresh_sequence_cost(self):
        self.r['3']['fresh']=False
        self.assertIsNone(fuse(self.qs,self.r,self.ontology)['total_five_frame_compute_s'])

    def test_duplicate_frame_index_is_rejected(self):
        self.qs[-1]['tags']['frame_index']=3
        with self.assertRaises(ValueError):fuse(self.qs,self.r,self.ontology)


if __name__=='__main__':unittest.main()
