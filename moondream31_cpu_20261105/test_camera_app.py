"""Confirmation, comparable input, error recovery and cleanup; synthetic frames only."""
from collections import deque
import tkinter as tk
import unittest
from PIL import Image
from camera_app import CameraApp
from camera_models import DEFAULT_COMPARE


class FakeCamera:
    error = ''
    def __init__(self):
        self.image = Image.new('RGB', (640, 480), 'red')
        self.closed = False
    def snapshot(self):
        return self.image.copy() if self.image is not None else None
    def close(self): self.closed = True


class FakeInference:
    def __init__(self):
        self.calls = []
        self.events = deque()
        self.closed = False
    def submit(self, image, question, reasoning=False, **options):
        self.calls.append((image, question, reasoning, options))
    def poll(self):
        result = list(self.events)
        self.events.clear()
        return result
    def close(self): self.closed = True


class CameraAppTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.camera, self.engine = FakeCamera(), FakeInference()
        self.app = CameraApp(self.root, self.camera, self.engine)
    def tearDown(self): self.app.close()

    def test_only_confirmation_submits_frozen_frame(self):
        self.app.tick()
        self.app.capture()
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(self.app.snapshot_image.size, (378, 284))
        self.camera.image.paste('blue', (0, 0, 640, 480))
        self.app.question.set('What color is this frame?')
        self.app.confirm()
        sent, question, _, options = self.engine.calls[0]
        self.assertEqual(sent.getpixel((10, 10)), (255, 0, 0))
        self.assertEqual(question, 'What color is this frame?')
        self.assertEqual(options['models'], ['md2_apr_qat4_cuda'])
        self.assertTrue(options['fresh'])
        self.app.confirm()
        self.app.capture()
        self.assertEqual(len(self.engine.calls), 1)
        self.engine.events.extend([
            dict(kind='result', config='md2_apr_qat4_cuda', label='Test model', answer='Red.',
                 question=question, pixels=[378,284], device='CUDA', engine='native', fresh=True),
            dict(kind='done'),
        ])
        self.app.tick()
        self.assertFalse(self.app.busy)
        self.assertTrue(self.app.output.get('1.0', 'end').startswith('Red.'))
        self.assertEqual(len(self.app.records), 1)

    def test_compare_forces_fresh_input_and_fixed_model_set(self):
        self.app.capture()
        self.app.reuse.set(True)
        self.app.compare()
        sent, _, _, options = self.engine.calls[0]
        self.assertEqual(options['models'], DEFAULT_COMPARE)
        self.assertTrue(options['fresh'])
        self.assertEqual(sent.tobytes(), self.app.snapshot_image.tobytes())

    def test_retake_invalidates_confirmation_and_releases_cache(self):
        self.app.capture()
        self.app.retake()
        self.app.confirm()
        self.assertEqual(self.engine.calls, [])
        self.assertIsNone(self.app.snapshot_image)
        self.assertTrue(self.engine.closed)

    def test_missing_camera_and_worker_errors_recover(self):
        self.camera.image = None
        self.app.capture()
        self.app.confirm()
        self.assertEqual(self.engine.calls, [])
        self.app.set_photo(Image.new('RGB', (200,100), 'green'))
        self.app.confirm()
        self.engine.events.append(dict(kind='error', text='test failure'))
        self.app.tick()
        self.assertFalse(self.app.busy)
        self.app.confirm()
        self.assertEqual(len(self.engine.calls), 2)

    def test_unsupported_reasoning_does_not_silently_downgrade(self):
        self.app.capture()
        self.app.reasoning.set(True)
        self.app.compare()
        self.assertEqual(self.engine.calls, [])

    def test_cancel_keeps_completed_records_and_unlocks_controls(self):
        self.app.capture()
        self.app.compare()
        self.app.release()
        self.assertTrue(self.engine.closed)
        self.assertFalse(self.app.busy)
        self.assertEqual(str(self.app.model_box['state']), 'readonly')
        self.assertIsNotNone(self.app.snapshot_image)

    def test_round_summary_keeps_raw_answers_and_original_question(self):
        self.app.capture()
        self.app.question.set('Original question')
        self.app.compare()
        for name,answer in [('A',' Raw answer A'),('B','原样答案B')]:
            self.engine.events.append(dict(kind='result',config=name,label=name,answer=answer,
                question='Original question',pixels=[378,284],device='CPU',engine='native'))
        self.engine.events.append(dict(kind='done'))
        self.app.tick()
        self.app.question.set('Changed after inference')
        self.app.show_round()
        text=self.app.output.get('1.0','end')
        self.assertIn('Original question',text)
        self.assertIn(' Raw answer A',text)
        self.assertIn('原样答案B',text)
        self.assertNotIn('Changed after inference',text)

    def test_closing_releases_both_resources(self):
        self.app.close()
        self.assertTrue(self.camera.closed)
        self.assertTrue(self.engine.closed)

    def test_realtime_uses_latest_frame_and_question_only_after_done(self):
        self.app.question.set('Old question')
        self.app.reuse.set(True)
        self.app.resolution.set('756')
        self.app.toggle_realtime()
        sent, question, reasoning, options = self.engine.calls[0]
        self.assertEqual(options['models'], ['md2_apr_ptq4_cuda'])
        self.assertTrue(options['fresh'])
        self.assertFalse(reasoning)
        self.assertEqual(sent.size, (378,284))
        self.assertEqual(str(self.app.question_entry['state']), 'normal')
        self.camera.image.paste('blue', (0,0,640,480))
        self.app.question.set('New question')
        self.app.tick()
        self.assertEqual(len(self.engine.calls), 1)
        self.engine.events.extend([
            dict(kind='result',config='md2_apr_ptq4_cuda',label='PTQ4',answer='Old answer',
                 question=question,pixels=[378,284],device='CUDA',engine='native',fresh=True),
            dict(kind='done'),
        ])
        self.app.tick()
        self.assertEqual(len(self.engine.calls), 2)
        sent, question, _, options = self.engine.calls[-1]
        self.assertEqual(sent.getpixel((10,10)), (0,0,255))
        self.assertEqual(question, 'New question')
        self.assertEqual(self.app.records[0]['question'], 'Old question')
        self.assertTrue(options['fresh'])
        self.assertTrue(self.app.busy)

    def test_realtime_stop_finishes_current_without_sending_another_frame(self):
        self.app.toggle_realtime()
        self.app.stop_realtime()
        self.assertTrue(self.app.busy)
        self.engine.events.extend([
            dict(kind='result',config='md2_apr_ptq4_cuda',label='PTQ4',answer='Done',
                 question='Test',pixels=[378,284],device='CUDA',engine='native',fresh=True),
            dict(kind='done'),
        ])
        self.app.tick()
        self.assertFalse(self.app.realtime)
        self.assertFalse(self.app.busy)
        self.assertEqual(len(self.engine.calls),1)

    def test_realtime_error_stops_and_empty_prompt_waits_for_edit(self):
        self.app.toggle_realtime()
        self.app.question.set('')
        self.engine.events.append(dict(kind='done'))
        self.app.tick()
        self.assertTrue(self.app.realtime)
        self.assertFalse(self.app.busy)
        self.assertEqual(len(self.engine.calls),1)
        self.app.question.set('Changed question')
        self.app.tick()
        self.assertEqual(len(self.engine.calls),2)
        self.engine.events.extend([
            dict(kind='result',config='md2_apr_ptq4_cuda',label='PTQ4',error='CUDA out of memory',
                 question='Changed question',pixels=[378,284],device='—'),
            dict(kind='done'),
        ])
        self.app.tick()
        self.assertFalse(self.app.realtime)
        self.assertFalse(self.app.busy)
        self.assertEqual(len(self.engine.calls),2)


if __name__ == '__main__': unittest.main()
