"""Add a balanced USD training subset from the same dataset family as held-out evaluation."""
import json,random,re,hashlib,sys,os
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_multicurrency import ROOT,OUT,fetch,save,line,NAMES
REV='e61907b2767460ff3acaea480f726e30d017fe8e'
BASE=f"{os.getenv('HF_ENDPOINT','https://hf-mirror.com')}/datasets/ebowwa/usd-side-coco-annotations/resolve/{REV}/train/"
if __name__=='__main__':
 data=json.loads((OUT/'source/usd/train.json').read_text())
 categories={c['id']:c['name'] for c in data['categories']};by_image=defaultdict(list)
 for a in data['annotations']:by_image[a['image_id']].append(a)
 reserved=json.loads((ROOT/'configs/usd_evaluation.json').read_text())['images']
 reserved_stems={r['path'].split('/')[-1].split('.rf.')[0] for r in reserved}
 reserved_digests={r['sha256'] for r in reserved}
 counts=Counter();chosen=[];items=list(data['images']);random.Random(2026).shuffle(items)
 for im in items:
  if im['file_name'].split('.rf.')[0] in reserved_stems:continue
  boxes=[]
  for ann in by_image[im['id']]:
   m=re.search(r'(100|50|20|10|5|1)\s*USD',categories[ann['category_id']])
   if not m:boxes=[];break
   boxes.append((NAMES.index('usd_'+m[1]),ann['bbox']))
  if not boxes:continue
  classes={c for c,b in boxes}
  if all(counts[c]>=60 for c in classes):continue
  counts.update(classes);chosen.append((im,boxes))
  if all(counts[i]>=60 for i in range(9,15)):break
 print('Selected images',len(chosen),'boxes',dict(counts),flush=True)
 cache=OUT/'source/usd/train';manifest=[]
 def get(entry):
  im,boxes=entry;p=fetch(BASE+im['file_name'],cache/im['file_name']);return im,boxes,p
 with ThreadPoolExecutor(max_workers=12) as pool:
  futures=[pool.submit(get,x) for x in chosen]
  for i,f in enumerate(as_completed(futures)):
   try:
    im,boxes,p=f.result()
   except Exception as exc:
    print('Skipped unavailable source image:',str(exc)[:160],flush=True)
    continue
   digest=hashlib.sha256(p.read_bytes()).hexdigest()
   if digest in reserved_digests:continue
   image=Image.open(p).convert('RGB');w,h=image.size;labels=[]
   for c,(x,y,bw,bh) in boxes:
    b=(max(0,x),max(0,y),min(w,x+bw),min(h,y+bh))
    if b[2]>b[0] and b[3]>b[1]:labels.append(line(c,b,w,h))
   image.thumbnail((768,768))
   stem='hftrain_'+hashlib.sha256(im['file_name'].encode()).hexdigest()[:18]
   save(image,labels,'train',stem)
   manifest.append({'source':im['file_name'],'sha256':digest,'output':stem})
   if i%25==0:print('Downloaded',i+1,'of',len(chosen),flush=True)
 (OUT/'usd_hf_train_manifest.json').write_text(json.dumps({'repository':'ebowwa/usd-side-coco-annotations','revision':REV,'images':manifest},indent=2))
 print('Finished',len(manifest),flush=True)
