import unittest
from pathlib import Path
import cv2
from banknote_yolo.cheque_verify import ChequeVerifier,ROOT

class ChequeVerifierTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.verifier=ChequeVerifier()
 def test_known_million_reference(self):
  p=ROOT/'data/multicurrency/source/iran_million/IRNW0166o.jpg'
  self.assertEqual(self.verifier.identify(cv2.imread(str(p))),1000000)
 def test_unrelated_real_bill_is_not_cheque(self):
  p=ROOT/'data/banknotes/source/test/2000_4.jpg'
  self.assertIsNone(self.verifier.identify(cv2.imread(str(p))))
 def test_real_500k_cheque(self):
  p=ROOT/'data/banknotes/source/test/500000_6.jpg'
  self.assertEqual(self.verifier.identify(cv2.imread(str(p))),500000)
if __name__=='__main__':unittest.main()
