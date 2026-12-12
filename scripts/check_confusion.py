"""Release gate for the reported 50k-vs-100k toman confusion."""
import json,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from banknote_yolo.web import Detector,DEFAULT_WEIGHTS
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 d=Detector(DEFAULT_WEIGHTS)
 root=ROOT/'data/multicurrency/images/val'
 groups={'million':sorted(root.glob('million_synth*.jpg')),
         'fifty_thousand':sorted(root.glob('irr_500000_*.jpg')),
         'other':sorted(root.glob('irr_20000_*.jpg'))+sorted(root.glob('irr_2000_*.jpg'))}
 outcomes={}
 for group,files in groups.items():
  count=Counter()
  for p in files:
   result=d.predict(p.read_bytes(),conf=.5)
   names=[x['class_name'] for x in result['detections']]
   count[names[0] if names else 'unknown']+=1
  outcomes[group]={'images':len(files),'predictions':dict(count)}
 passed=(outcomes['million']['predictions'].get('iran_cheque_1000000',0)>=14
         and outcomes['fifty_thousand']['predictions'].get('iran_cheque_500000',0)>=3
         and not any(outcomes['other']['predictions'].get(x,0) for x in ('iran_cheque_500000','iran_cheque_1000000')))
 report={'passed':passed,'assessment':d.assessment,'limitations':['1m scenes are synthetic variants of one source scan.','The 50k and other IRR examples are real photographs.','This cannot establish accuracy on the users webcam.'],'outcomes':outcomes}
 output=DEFAULT_WEIGHTS.parent.parent/'acceptance.json';output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));sys.exit(0 if passed else 1)
