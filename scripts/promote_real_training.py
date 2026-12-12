"""Move a small, class-balanced share of real IRR test photos into training.
Source photographs stay in source/; derived YOLO test images are removed first.
"""
from collections import defaultdict
from pathlib import Path
from PIL import Image,ImageEnhance,ImageFilter
import random,json
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/multicurrency'
if __name__=='__main__':
 groups=defaultdict(list)
 for p in sorted((DATA/'images/test').glob('irr_*.jpg')):
  groups[p.stem.split('_')[1]].append(p)
 moved=[]
 for amount,paths in sorted(groups.items()):
  take=max(0,min(len(paths)-2,round(len(paths)*.45)))
  for p in paths[:take]:
   label=DATA/'labels/test'/(p.stem+'.txt')
   target=DATA/'images/train'/p.name;target.parent.mkdir(parents=True,exist_ok=True)
   p.replace(target);(DATA/'labels/train'/label.name).write_bytes(label.read_bytes());label.unlink()
   base=Image.open(target).convert('RGB');rng=random.Random(p.stem)
   for i in range(8):
    im=ImageEnhance.Brightness(base).enhance(rng.uniform(.55,1.4))
    im=ImageEnhance.Contrast(im).enhance(rng.uniform(.75,1.3))
    if i%3==0:im=im.filter(ImageFilter.GaussianBlur(.55))
    im.thumbnail((768,768))
    stem=f'{p.stem}_realaug_{i}'
    im.save(DATA/'images/train'/f'{stem}.jpg',quality=91)
    (DATA/'labels/train'/f'{stem}.txt').write_bytes((DATA/'labels/train'/label.name).read_bytes())
   moved.append(p.stem)
 audit=DATA/'iran_reviewed_annotations.json'
 if audit.exists():
  data=json.loads(audit.read_text())
  for entry in data['accepted']:
   if 'irr_'+Path(entry['file']).stem in moved:entry['split']='train'
  audit.write_text(json.dumps(data,indent=2))
 print('Moved real photographs into train:',len(moved),'augmented:',len(moved)*8,'remaining test:',sum(len(list((DATA/'images/test').glob('irr_*.jpg'))) for _ in [0]))
