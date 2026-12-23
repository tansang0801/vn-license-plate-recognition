"""Input-contract tests: reference transforms, not model-quality claims."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from scripts.plate_input_pipeline import geometry, inverse_boxes, brightness, load_sample


class InputContractTests(unittest.TestCase):
    def test_asymmetric_edges_inverse_all_arms_and_lossless_offline(self):
        from ultralytics.data.augment import LetterBox
        rgb = np.random.RandomState(2).randint(0, 256, (173, 311, 3), dtype=np.uint8)
        boxes = np.array([[0, 0, 311, 173], [308, 170, 311, 173], [90, 0, 97, 172]])
        for size in (512, 640, 768):
            for method in ('letterbox', 'direct'):
                with self.subTest(size=size, method=method):
                    transformed, mapped, affine = geometry(rgb, boxes, shape=(size, size), method=method)
                    np.testing.assert_allclose(inverse_boxes(mapped, affine), boxes, atol=1e-10)
                    if method == 'letterbox':
                        ref = LetterBox(new_shape=(size, size), auto=False, scale_fill=False, scaleup=True, center=True, stride=32, padding_value=114, interpolation=cv2.INTER_LINEAR)(image=rgb.copy())
                    else:
                        ref = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
                    np.testing.assert_array_equal(transformed, ref)
                    ok, png = cv2.imencode('.png', cv2.cvtColor(transformed, cv2.COLOR_RGB2BGR))
                    self.assertTrue(ok)
                    np.testing.assert_array_equal(transformed, cv2.cvtColor(cv2.imdecode(png, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))

    def test_detector_brightness_matches_pinned_randomhsv(self):
        from ultralytics.data.augment import RandomHSV
        rgb = np.random.RandomState(5).randint(0, 256, (53, 97, 3), dtype=np.uint8)
        actual, _ = brightness(rgb, partition='train', profile='detector_s8', image_id='fixture')
        key = '20261005\0' + '0\0' + '0\0fixture\0detector_s8'
        draws = np.random.RandomState(int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'big')).uniform(-1, 1, 3)
        with patch('numpy.random.uniform', return_value=draws):
            ref = RandomHSV(hgain=0, sgain=0, vgain=.2)({'img': cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)})['img']
        np.testing.assert_array_equal(actual, cv2.cvtColor(ref, cv2.COLOR_BGR2RGB))

    def test_eval_identity_determinism_input_and_rng_unchanged(self):
        rgb = np.random.RandomState(9).randint(0, 256, (20, 21, 3), dtype=np.uint8)
        original = rgb.copy()
        state = np.random.get_state()
        for profile in ('detector_s8', 'ocr_brightness'):
            for part in ('validation', 'test'):
                result, audit = brightness(rgb, partition=part, profile=profile, image_id='x')
                np.testing.assert_array_equal(result, rgb)
                self.assertFalse(audit['applied'])
            a, _ = brightness(rgb, partition='train', profile=profile, image_id='x', epoch=3)
            b, _ = brightness(rgb, partition='train', profile=profile, image_id='x', epoch=3)
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(original, rgb)
        after = np.random.get_state()
        self.assertEqual(state[0], after[0])
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])

    def test_ocr_png_named_jpg_full_two_rows_rgb_and_unicode_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgb = np.zeros((17, 31, 3), dtype=np.uint8)
            rgb[:8] = [255, 0, 0]
            rgb[9:] = [0, 0, 255]
            ok, png = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            self.assertTrue(ok)
            payload = png.tobytes()
            (root / 'a.jpg').write_bytes(payload)
            (root / 'charset.json').write_text(json.dumps({'characters': list('12ĐAB')}), encoding='utf-8')
            row = dict(split='train', status='exported', source_kind='generated', export_relative_path='a.jpg', image_sha256=hashlib.sha256(payload).hexdigest(), text='12ĐAB', raw_label='12 Đ-AB', label_status='source_unreviewed', width='31', height='17', image_id='fixture', group_id='g')
            sample = load_sample(root, row, task='ocr', shape=(17, 31))
            self.assertEqual(sample['target']['text'], '12ĐAB')
            np.testing.assert_array_equal(sample['rgb'], rgb)
            np.testing.assert_array_equal(sample['image'][0, :8], np.ones((8, 31), dtype=np.float32))
            np.testing.assert_array_equal(sample['image'][2, 9:], np.ones((8, 31), dtype=np.float32))
            self.assertEqual(sample['image'].dtype, np.float32)
            self.assertTrue(sample['image'].flags.c_contiguous)
            (root / 'a.jpg').write_bytes(payload + b'tamper')
            with self.assertRaisesRegex(ValueError, 'PAYLOAD_HASH_DRIFT'):
                load_sample(root, row, task='ocr')

    def test_test_pixels_blocked_before_read_and_generated_val_blocked(self):
        with patch('scripts.plate_input_pipeline.read_verified', side_effect=AssertionError('READ MUST NOT HAPPEN')):
            for task, row in [('detection', {'partition': 'test'}), ('ocr', {'split': 'test'})]:
                with self.assertRaisesRegex(ValueError, 'HOLDOUT_PIXEL_ACCESS_DISABLED'):
                    load_sample('nonexistent', row, task=task)
            with self.assertRaisesRegex(ValueError, 'GENERATED_EVALUATION_DISABLED'):
                load_sample('nonexistent', dict(split='validation', status='exported', source_kind='generated'), task='ocr')


if __name__ == '__main__':
    unittest.main()
