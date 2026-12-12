import json,tempfile,unittest
from pathlib import Path
from banknote_yolo.reliability import assess,sha256,filter_detections

class ReliabilityTests(unittest.TestCase):
 def test_100k_toman_is_one_million_rials(self):
  from banknote_yolo.report import summarize
  self.assertEqual(summarize([{'class_name':'iran_cheque_1000000'}])['total_toman'],100000)
 def test_high_confidence_does_not_override_missing_evaluation(self):
  with tempfile.TemporaryDirectory() as directory:
   p=Path(directory)/'weights/best.pt';p.parent.mkdir();p.write_bytes(b'untrained')
   state=assess(p,{0:'iran_cheque_500000'})
   self.assertEqual(filter_detections([{'class_name':'iran_cheque_500000','confidence':.999}],state),[])
 def test_stale_checkpoint_card_rejected(self):
  with tempfile.TemporaryDirectory() as directory:
   p=Path(directory)/'weights/best.pt';p.parent.mkdir();p.write_bytes(b'changed')
   (p.parent.parent/'model_card.json').write_text(json.dumps({'weights_sha256':'old'}))
   self.assertEqual(assess(p,{})['reason'],'checkpoint_mismatch')
 def test_class_evidence_not_overall_average(self):
  with tempfile.TemporaryDirectory() as directory:
   p=Path(directory)/'weights/best.pt';p.parent.mkdir();p.write_bytes(b'weights')
   card={'weights_sha256':sha256(p),'epochs_completed':30,'validation_per_class':[
    {'class':'usd_1','images':25,'precision':.95,'recall':.9,'ap50':.9},
    {'class':'iran_cheque_500000','images':2,'precision':1,'recall':1,'ap50':1}]}
   (p.parent.parent/'model_card.json').write_text(json.dumps(card))
   state=assess(p,{0:'usd_1',1:'iran_cheque_500000'})
   self.assertEqual(state['accepted_classes'],['usd_1'])
   self.assertEqual(filter_detections([{'class_name':'iran_cheque_500000'}],state),[])
if __name__=='__main__':unittest.main()
