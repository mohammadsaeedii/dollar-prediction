import tempfile,unittest
from pathlib import Path
from collections import Counter
from banknote_yolo.report import summarize
from banknote_yolo.dataset import _check_label, validate_dataset
from PIL import Image
import yaml

class MoneyTests(unittest.TestCase):
 def test_mixed_currencies_are_separate(self):
  r=summarize([{'class_name':c} for c in ['rial_10000','iran_cheque_500000','usd_100','usd_100']])
  self.assertEqual(r['total_toman'],51000);self.assertEqual(r['total_usd'],200)
  self.assertEqual(r['totals'],{'IRR':510000,'USD':200})
 def test_empty_frame_resets_total(self):
  self.assertEqual(summarize([])['totals'],{'IRR':0,'USD':0})
 def test_unknown_not_money(self):
  self.assertEqual(summarize([{'class_name':'person'}])['total_rial'],0)
 def test_invalid_labels_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   f=Path(tmp)/'label.txt'
   for row in ['0 nan .5 .2 .2','0 .1 .5 .9 .2','2 .5 .5 .2 .2','0 .5 .5 0 .2']:
    f.write_text(row)
    with self.assertRaises(ValueError):_check_label(f,2,Counter())
 def test_valid_labels(self):
  with tempfile.TemporaryDirectory() as tmp:
   f=Path(tmp)/'label.txt';f.write_text('1 .5 .5 1 1');c=Counter();_check_label(f,2,c);self.assertEqual(c[1],1)
class DatasetTests(unittest.TestCase):
 def make_data(self, root):
  for i,split in enumerate(['train','val','test']):
   (root/'images'/split).mkdir(parents=True);(root/'labels'/split).mkdir(parents=True)
   Image.new('RGB',(8,8),(i*80,0,0)).save(root/'images'/split/'sample.png')
   (root/'labels'/split/'sample.txt').write_text('0 .5 .5 .8 .8')
  p=root/'data.yaml';p.write_text(yaml.safe_dump({'path':'.','train':'images/train','val':'images/val','test':'images/test','names':['usd_1']}));return p
 def test_test_split_is_validated(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p=self.make_data(root)
   (root/'labels/test/sample.txt').write_text('0 .9 .9 1 1')
   with self.assertRaises(ValueError):validate_dataset(p)
 def test_duplicate_holdout_is_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p=self.make_data(root)
   (root/'images/test/sample.png').write_bytes((root/'images/train/sample.png').read_bytes())
   with self.assertRaises(ValueError):validate_dataset(p)
 def test_corrupt_image_is_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p=self.make_data(root)
   (root/'images/val/sample.png').write_bytes(b'not a png')
   with self.assertRaises(ValueError):validate_dataset(p)
if __name__=='__main__':unittest.main()
