"""Expand the USD validation split without touching the held-out test files."""
import json,sys,random,re,hashlib,os
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_multicurrency import ROOT,OUT,fetch,save,line,NAMES
REV='e61907b2767460ff3acaea480f726e30d017fe8e'
BASE=f"{os.getenv('HF_ENDPOINT','https://hf-mirror.com')}/datasets/ebowwa/usd-side-coco-annotations/resolve/{REV}/valid/"
if __name__=='__main__':
 root=OUT/'labels/val';counts=Counter()
 for p in root.glob('*.txt'):
  if p.stem.startswith('usd_'):
   counts.update({int(row.split()[0]) for row in p.read_text().splitlines() if row.strip()})
 data=json.loads((OUT/'source/usd/valid.json').read_text());cats={x['id']:x['name'] for x in data['categories']};by=defaultdict(list)
 for a in data['annotations']:by[a['image_id']].append(a)
 used={p.name for p in (OUT/'source/usd/valid').glob('*.jpg')}
 selected=[];items=list(data['images']);random.Random(20261115).shuffle(items)
 for item in items:
  if item['file_name'] in used:continue
  boxes=[]
  for a in by[item['id']]:
   m=re.search(r'(100|50|20|10|5|1)\s*USD',cats[a['category_id']])
   if not m:boxes=[];break
   boxes.append((NAMES.index('usd_'+m[1]),a['bbox']))
  if not boxes:continue
  cs={c for c,b in boxes}
  if all(counts[c]>=12 for c in cs):continue
  selected.append((item,boxes));counts.update(cs)
  if all(counts[c]>=12 for c in range(9,15)):break
 print('Additional validation images',len(selected),'target counts',dict(counts),flush=True)
 def get(entry):
  im,boxes=entry;p=fetch(BASE+im['file_name'],OUT/'source/usd/valid'/im['file_name']);return im,boxes,p
 manifest=[]
 with ThreadPoolExecutor(max_workers=12) as pool:
  for i,f in enumerate(as_completed([pool.submit(get,x) for x in selected])):
   try:
    im,boxes,p=f.result()
   except Exception as exc:
    print('Skipped unavailable source image:',str(exc)[:160],flush=True)
    continue
   pic=Image.open(p).convert('RGB');w,h=pic.size;rows=[]
   for c,(x,y,bw,bh) in boxes:
    b=(max(0,x),max(0,y),min(w,x+bw),min(h,y+bh))
    if b[2]>b[0] and b[3]>b[1]:rows.append(line(c,b,w,h))
   pic.thumbnail((768,768));stem='usdval_'+hashlib.sha256(im['file_name'].encode()).hexdigest()[:18];save(pic,rows,'val',stem)
   manifest.append({'source':im['file_name'],'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'output':stem})
   if i%15==0:print('Downloaded',i+1,flush=True)
 (OUT/'usd_val_extra_manifest.json').write_text(json.dumps({'revision':REV,'images':manifest},indent=2))
 print('Added',len(manifest),'validation photos',flush=True)
