"""Independent local feature check for easily confused 500k and 1m rial cheques."""
from pathlib import Path
import cv2
ROOT=Path(__file__).resolve().parents[1]

class ChequeVerifier:
 def __init__(self):
  self.sift=cv2.SIFT_create(nfeatures=1800)
  self.matcher=cv2.BFMatcher()
  paths=[(500000,p) for p in (ROOT/'data/banknotes/source/train').glob('500000_*.jpg')]
  paths += [(1000000,p) for p in (ROOT/'data/multicurrency/source/iran_million').glob('*.jpg')]
  self.refs=[]
  for amount,p in paths:
   img=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
   if img is None:continue
   if max(img.shape)>700:img=cv2.resize(img,None,fx=700/max(img.shape),fy=700/max(img.shape))
   kp,des=self.sift.detectAndCompute(img,None)
   if des is not None and len(kp)>=12:self.refs.append((amount,kp,des))

 def identify(self,bgr):
  if bgr.size==0:return None
  gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
  if max(gray.shape)>800:gray=cv2.resize(gray,None,fx=800/max(gray.shape),fy=800/max(gray.shape))
  kp,des=self.sift.detectAndCompute(gray,None)
  if des is None or len(kp)<12:return None
  scores={500000:0,1000000:0}
  for amount,rkp,rdes in self.refs:
   pairs=self.matcher.knnMatch(rdes,des,k=2)
   good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.70*n.distance]
   if len(good)<12:continue
   import numpy as np
   a=np.float32([rkp[m.queryIdx].pt for m in good]);b=np.float32([kp[m.trainIdx].pt for m in good])
   H,mask=cv2.findHomography(a,b,cv2.RANSAC,5)
   if H is None or mask is None:continue
   score=int(mask.sum())
   scores[amount]=max(scores[amount],score)
  self.last_scores=scores.copy()
  best=max(scores,key=scores.get);other=1000000 if best==500000 else 500000
  return best if scores[best]>=30 and scores[best]>=scores[other]*1.3 else None
