"""Use a second independent, human-annotated USD source when HF is unavailable.
VOC images train the model; cached Hugging Face splits remain independent evaluation.
"""
import sys,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
from xml.etree import ElementTree as ET
import random,yaml
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_multicurrency import OUT,ROOT,NAMES,fetch,save,line
REPO='faustogerman/us-currency-recognition'
REV='593de263fa997116f5eb5569e50543869d517818'
BASE=f'https://raw.githubusercontent.com/{REPO}/{REV}/'
MAP={'OneBill':1,'FiveBill':5,'TenBill':10,'TwentyBill':20,'FiftyBill':50,'HundredBill':100}

def main():
 cache=OUT/'source/voc';cache.mkdir(parents=True,exist_ok=True)
 tree=json.loads(fetch(f'https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1',cache/'tree.json').read_text())
 fetch(BASE+'LICENSE',cache/'LICENSE');fetch(BASE+'README.md',cache/'README.md')
 xmls=[x['path'] for x in tree['tree'] if x['path'].startswith('Data/images/Annotations/') and x['path'].endswith('.xml')]
 def get(p):return fetch(BASE+p,cache/'annotations'/Path(p).name)
 with ThreadPoolExecutor(max_workers=12) as pool:
  for i,f in enumerate(as_completed([pool.submit(get,p) for p in xmls])):
   f.result()
   if i%100==0:print('Downloaded VOC annotations',i,flush=True)
 candidates=[]
 for p in sorted((cache/'annotations').glob('*.xml')):
  x=ET.parse(p).getroot();rows=[]
  for obj in x.findall('object'):
   name=obj.findtext('name')
   if name not in MAP:continue
   box=obj.find('bndbox');b=[float(box.findtext(k)) for k in ['xmin','ymin','xmax','ymax']]
   rows.append((NAMES.index('usd_'+str(MAP[name])),b))
  if rows:candidates.append((p.stem+'.jpg',rows))
 random.Random(42).shuffle(candidates);counts=Counter();chosen=[]
 for name,rows in candidates:
  classes=set(c for c,b in rows)
  if all(counts[c]>=75 for c in classes):continue
  chosen.append((name,rows));counts.update(classes)
 print('Selected VOC training',len(chosen),dict(counts),flush=True)
 def get_image(it):
  name,rows=it;p=fetch(BASE+'Data/images/JPEGImages/'+name,cache/'images'/name);return p,rows
 manifest=[];seen=set()
 with ThreadPoolExecutor(max_workers=10) as pool:
  for i,f in enumerate(as_completed([pool.submit(get_image,it) for it in chosen])):
   p,rows=f.result();im=Image.open(p).convert('RGB');w,h=im.size;digest=hashlib.sha256(im.tobytes()).hexdigest()
   if digest in seen:continue
   seen.add(digest);labels=[]
   for c,b in rows:
    b=[max(0,b[0]),max(0,b[1]),min(w,b[2]),min(h,b[3])]
    if b[2]>b[0] and b[3]>b[1]:labels.append(line(c,b,w,h))
   im.thumbnail((768,768));save(im,labels,'train','voc_'+p.stem)
   manifest.append({'source':p.name,'pixel_sha256':digest})
   if i%20==0:print('Converted VOC images',i,flush=True)
 (OUT/'voc_manifest.json').write_text(json.dumps({'repo':REPO,'revision':REV,'license':'Apache-2.0','images':manifest},indent=2))
 (OUT/'data.yaml').write_text(yaml.safe_dump({'path':str(OUT),'train':'images/train','val':'images/val','test':'images/test','names':dict(enumerate(NAMES))},sort_keys=False))
 print('Ready',len(manifest),'VOC training images',flush=True)
if __name__=='__main__':main()
