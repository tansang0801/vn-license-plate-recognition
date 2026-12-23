import csv
import hashlib
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from PIL import Image
from scripts.validate_reprocessed_vnlp import validate


def write(path, records):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


class IndependentDetectorFaultTests(unittest.TestCase):
    def test_changed_box_split_and_excluded_bridge_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups = [f'g{i}' for i in range(10)]
            totals = [0, 0, 0]
            assignment = {}
            for gid in sorted(groups, key=lambda g: (hashlib.sha256(f'20260923\0{g}'.encode()).digest(), g)):
                k = max(range(3), key=lambda i: [Fraction(8), Fraction(1), Fraction(1)][i] - totals[i])
                totals[k] += 1
                assignment[gid] = ('train', 'validation', 'test')[k]
            master, metadata, mapping = [], [], []
            for i, gid in enumerate(groups):
                part = assignment[gid]
                prefix = 'holdout' if part == 'test' else 'benchmark_dataset'
                image = f'{prefix}/images/{part}/{i}.jpg'
                label = f'{prefix}/labels/{part}/{i}.txt'
                for name in (image, label):
                    (root / name).parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (10, 8), (i * 20, 5, 70)).save(root / image)
                payload = b'0 0.5 0.5 0.6 0.5\n'
                (root / label).write_bytes(payload)
                digest = hashlib.sha256((root / image).read_bytes()).hexdigest()
                iid = f'i{i}'
                metadata.append(dict(image_id=iid, width='10', height='8', include_status='accepted_for_next_stage', normalized_plate=f'P{i}', source_sha256=digest, approved_bbox_xyxy='2,2,8,6'))
                mapping.append(dict(image_id=iid, group_id=gid))
                master.append(dict(image_id=iid, group_id=gid, partition=part, image=image, label=label, image_sha256=digest, label_sha256=hashlib.sha256(payload).hexdigest()))
            metadata.append(dict(metadata[0], image_id='excluded', include_status='quarantine'))
            mapping.append(dict(image_id='excluded', group_id='g0'))
            write(root / 'normalized_metadata.csv', metadata)
            write(root / 'master_split.csv', master)
            write(root / 'image_group_map.csv', mapping)
            write(root / 'leakage_edges.csv', [dict(union='yes', image_id_a='i0', image_id_b='excluded')])
            self.assertEqual(validate(root)['status'], 'PASS_STRUCTURAL')
            original = (root / master[0]['label']).read_bytes()
            bad = b'0 0.5 0.5 0.2 0.5\n'
            (root / master[0]['label']).write_bytes(bad)
            master[0]['label_sha256'] = hashlib.sha256(bad).hexdigest()
            write(root / 'master_split.csv', master)
            with self.assertRaisesRegex(ValueError, 'BBOX_INVERSE'):
                validate(root)
            (root / master[0]['label']).write_bytes(original)
            master[0]['label_sha256'] = hashlib.sha256(original).hexdigest()
            old = master[0]['partition']
            master[0]['partition'] = 'validation' if old == 'train' else 'train'
            write(root / 'master_split.csv', master)
            with self.assertRaisesRegex(ValueError, 'DETERMINISTIC_SPLIT_REPLAY'):
                validate(root)
            master[0]['partition'] = old
            write(root / 'master_split.csv', master)
            mapping[-1]['group_id'] = 'g1'
            write(root / 'image_group_map.csv', mapping)
            with self.assertRaisesRegex(ValueError, 'FULL_GRAPH_REPLAY'):
                validate(root)


if __name__ == '__main__':
    unittest.main()
