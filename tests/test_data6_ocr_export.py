import hashlib
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from scripts import data6_ocr_export as e


class ExportTests(unittest.TestCase):
    def test_full_frame_and_small_fractional_roundtrip(self):
        for width,height in ((760,560),(780,165),(5152,3864)):
            rows = [{'annotation_id':'a','class_id':5,'bbox_xyxy':[0,0,width,height]},
                    {'annotation_id':'b','class_id':21,'bbox_xyxy':['1.1234567','1.7654321','2.3333333','2.8888888']}]
            text = e.serialize_annotations(rows,width,height,10)
            lines = [line.split() for line in text.splitlines()]
            self.assertEqual([int(r[0]) for r in lines],[5,21])
            self.assertEqual(list(map(Decimal,lines[0][1:])),[Decimal('.5'),Decimal('.5'),Decimal(1),Decimal(1)])
            xc,yc,bw,bh = map(Decimal,lines[1][1:])
            box = [(xc-bw/2)*width,(yc-bh/2)*height,(xc+bw/2)*width,(yc+bh/2)*height]
            self.assertLessEqual(max(abs(a-Decimal(b)) for a,b in zip(box,rows[1]['bbox_xyxy'])),Decimal('.5'))

    def test_bad_geometry(self):
        for box in ([0,0,0,1],['NaN',0,1,1],[-1,0,1,1],[0,0,101,1]):
            with self.subTest(box=box), self.assertRaises(e.OcrError):
                e.serialize_annotations([{'annotation_id':'a','class_id':5,'bbox_xyxy':box}],100,40)

    def test_copy_drift_and_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source,target = root/'a.jpg',root/'b.jpg'
            source.write_bytes(b'fixture')
            sha = hashlib.sha256(b'fixture').hexdigest()
            self.assertEqual(e.copy_verified(source,target,sha),7)
            self.assertEqual(target.read_bytes(),b'fixture')
            with self.assertRaises(FileExistsError):
                e.copy_verified(source,target,sha)
            source.write_bytes(b'drift')
            with self.assertRaises(e.OcrError) as caught:
                e.copy_verified(source,root/'c.jpg',sha)
            self.assertEqual(caught.exception.reason,'SOURCE_DRIFT')
