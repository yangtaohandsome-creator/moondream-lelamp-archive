"""Lightweight tests of experiment isolation, frozen inputs and resumable IDs."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
import time
from unittest.mock import patch
from types import SimpleNamespace

from runner import candidates, atomic, rows, sha, failure_status


class RunnerTests(unittest.TestCase):
    def test_scope_preserves_core_and_other_q8_routes(self):
        from execution_policy import exclusion, expected_configs
        matrix=json.loads((Path(__file__).parent/'results/runtime_matrix.json').read_text())
        self.assertEqual(len(expected_configs(matrix,'core')),13)
        for suite in ('boundary','temporal'):
            self.assertEqual(len(expected_configs(matrix,suite)),12)
            self.assertNotIn('md2_apr_ptq8_cpu',[c['id'] for c in expected_configs(matrix,suite)])
        self.assertTrue(exclusion({'id':'md2_apr_ptq8_cpu'}))
        self.assertTrue(exclusion({'engine':'box_native','key':'md2_apr_ptq8','profile':'cpu'}))
        for config in ({'id':'md31_q4_cpu'},{'id':'md2_gguf_q8_cuda'},
                       {'engine':'box_llama','quant':'q8','profile':'cpu'}):
            self.assertIsNone(exclusion(config))

    def test_stale_supervisor_child_skips_before_loading_or_reading_questions(self):
        import runner
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(only='md2_apr_ptq8_cpu',phase='boundary')
            with patch.object(runner,'RESULTS',Path(d)):
                runner.execute(args)
            receipt=json.loads((Path(d)/'user_pruned_runs.jsonl').read_text())
            self.assertEqual(receipt['status'],'user_pruned')
            self.assertFalse(receipt['model_loaded'])
            self.assertEqual(receipt['answer_rows_created'],0)
            self.assertFalse((Path(d)/'boundary_runs.jsonl').exists())

    def test_box_excludes_only_pruned_native_route(self):
        from box_runtime.engines import candidates as box_candidates
        for budget in (10,12):
            configs=box_candidates(budget)
            self.assertEqual(len(configs),17)
            self.assertFalse(any(c.get('key')=='md2_apr_ptq8' for c in configs))
            self.assertEqual(sum(c['engine']=='box_llama' and c['quant']=='q8' for c in configs),2)

    def test_runtime_failure_gets_one_retry_then_keeps_explicit_failure_kind(self):
        self.assertEqual(failure_status(RuntimeError('CUDA out of memory'),0),'error')
        self.assertEqual(failure_status(RuntimeError('CUDA out of memory'),1),'oom')
        self.assertEqual(failure_status(RuntimeError('broken response'),1),'failed_after_retry')
        self.assertEqual(failure_status(NotImplementedError('no region head'),0),'unsupported')
    def test_candidate_ids_are_unique_and_reference_loader_is_correct(self):
        configs=candidates()
        self.assertEqual(len(configs),len({c['id'] for c in configs}))
        self.assertEqual(next(c for c in configs if c['id']=='md31_original_cpu')['key'],'md31_original')
        # A model that failed to fit the GPU in round 1 is not silently marked CUDA.
        self.assertEqual(next(c for c in configs if c['id']=='md2_apr_ptq8_cpu')['device'],'cpu')

    def test_atomic_manifest_hash_changes_with_real_content(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'freeze.json'
            atomic(p,{'manifest_sha256':'first'})
            before=sha(p)
            atomic(p,{'manifest_sha256':'second'})
            self.assertNotEqual(before,sha(p))
            self.assertEqual(json.loads(p.read_text())['manifest_sha256'],'second')
            self.assertFalse(p.with_suffix('.json.tmp').exists())

    def test_adapter_can_set_same_output_limit_for_all_engines(self):
        import inspect
        p=Path(__file__).parent/'runtime/adapters.py'
        spec=importlib.util.spec_from_file_location('round2_adapter_test',p)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for cls in (module.Native,module.Sky,module.Llama):
            self.assertIn('max_tokens',inspect.signature(cls.query).parameters)

    def test_cleanup_reaches_owned_grandchild_with_separate_session(self):
        import psutil
        from process_cleanup import terminate_owned_tree
        code="import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True); print(p.pid,flush=True); time.sleep(60)"
        child=subprocess.Popen([sys.executable,'-u','-c',code],stdout=subprocess.PIPE,text=True,start_new_session=True)
        grandchild_pid=int(child.stdout.readline())
        unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])
        try:
            terminate_owned_tree(child,grace=.5)
            self.assertIsNotNone(child.poll())
            if psutil.pid_exists(grandchild_pid):
                self.assertIn(psutil.Process(grandchild_pid).status(),[psutil.STATUS_ZOMBIE,psutil.STATUS_DEAD])
            self.assertIsNone(unrelated.poll())
        finally:
            terminate_owned_tree(child,grace=.5)
            unrelated.terminate();unrelated.wait(timeout=2)
            child.stdout.close()


if __name__=='__main__': unittest.main()
