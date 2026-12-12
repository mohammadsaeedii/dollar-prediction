"""Manual review corrections, coordinates on 250x185 review thumbnails.
All 88 real images remain held out. These coarse boxes are for prototype evaluation.
"""
import json,sys
from pathlib import Path
from collections import Counter
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_multicurrency import OUT,ROOT,AMOUNTS,save,line
# Rejected source filenames in sorted order, matching artifacts/rejected-{0,1,2}.jpg.
BOXES=[
(0,0,250,185),(0,0,250,185),(0,5,248,168),(4,28,248,148),
(0,0,250,185),(0,15,220,180),(5,12,239,166),(8,15,248,144),
(0,0,250,185),(0,0,250,185),(0,0,250,185),(0,32,245,158),
(8,14,247,162),(13,32,235,139),(15,5,236,176),(3,0,245,182),
(0,0,250,185),(0,0,250,185),(0,0,250,185),(0,0,250,185),
(25,15,230,185),(23,30,224,180),(50,18,211,185),(46,52,222,148),
(48,43,220,139),(34,34,225,145),(26,39,221,147),(8,34,237,158),
(18,34,246,150),(44,51,216,148),(0,0,250,185),(0,54,122,185),
(0,0,250,185),(0,0,250,180),(0,0,250,185),(0,0,250,185),
(5,59,232,177),(0,0,250,185),(0,0,250,185),(10,2,250,182),
(7,31,239,158),(0,0,250,185),(0,35,250,173),(0,13,250,172),
(45,24,218,174),(0,9,250,180),(0,0,250,185),(0,0,250,185),
(0,0,250,185),(0,0,250,185),(0,0,240,185),(0,0,250,185),
(24,0,236,151)]
if __name__=='__main__':
 audit=json.loads((OUT/'iran_annotation_audit.json').read_text());counts=Counter()
 assert len(audit['rejected'])==len(BOXES)
 for name,b in zip(audit['rejected'],BOXES):
  amount=int(name.split('_')[0]);split='val' if counts[amount]%2==0 else 'test';counts[amount]+=1
  p=ROOT/'data/banknotes/source/test'/name;im=Image.open(p).convert('RGB');w,h=im.size
  box=[b[0]/250*w,b[1]/185*h,b[2]/250*w,b[3]/185*h]
  save(im,[line(AMOUNTS.index(amount),box,w,h)],split,'irr_'+p.stem)
  audit['accepted'].append({'file':str(p.relative_to(ROOT)),'split':split,'box':box,'method':'manual visual coarse bounding box'})
 audit['manual_review']='All 35 SIFT boxes visually inspected; 53 rejected images manually boxed. Some images are cropped close-ups.'
 (OUT/'iran_reviewed_annotations.json').write_text(json.dumps(audit,indent=2))
 print('Reviewed',len(audit['accepted']),'real images')
