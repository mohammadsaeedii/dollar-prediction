"""Reproducible public IRR/USD detection dataset; keeps the old dataset intact."""
from __future__ import annotations
import sys, json, hashlib, random, re, time, os
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import requests, cv2, numpy as np, yaml
from PIL import Image, ImageEnhance, ImageFilter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_public_dataset import AMOUNTS, download_sources
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/multicurrency'
HF='ebowwa/usd-side-coco-annotations'
NAMES=[('iran_cheque' if a==500000 else 'rial')+f'_{a}' for a in AMOUNTS]+[f'usd_{a}' for a in (1,5,10,20,50,100)]

def fetch(url, path):
    if path.exists(): return path
    for attempt in range(4):
        try:
            r=requests.get(url,timeout=(12,45));r.raise_for_status()
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(path.suffix+'.part');tmp.write_bytes(r.content);tmp.replace(path)
            return path
        except requests.RequestException:
            if attempt==3: raise
            time.sleep(attempt+1)

def save(im, rows, split, stem):
    im.save(OUT/'images'/split/(stem+'.jpg'),quality=93)
    (OUT/'labels'/split/(stem+'.txt')).write_text('\n'.join(rows)+'\n' if rows else '')

def line(cls, box, w, h):
    x1,y1,x2,y2=box
    return f'{cls} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}'

def iran(synthetic_only=False):
    files=download_sources(ROOT/'data/banknotes')
    refs=[p for p in files if p.parent.name=='train']
    rng=random.Random(42)
    # Each sample has one unobscured banknote; no invalid overlapping boxes.
    for i in range(720):
        cls=i%len(AMOUNTS)
        variants=[p for p in refs if int(p.stem.split('_')[0])==AMOUNTS[cls]]
        p=variants[(i//len(AMOUNTS))%len(variants)]
        im=Image.new('RGB',(512,512),tuple(rng.randint(30,220) for _ in range(3)))
        noise=np.random.default_rng(i).integers(0,45,(512,512,3),dtype=np.uint8)
        im=Image.fromarray(np.clip(np.asarray(im).astype(int)+noise,0,255).astype('uint8'))
        note=Image.open(p).convert('RGBA');note.thumbnail((rng.randint(170,460),300))
        note=ImageEnhance.Brightness(note).enhance(rng.uniform(.55,1.4))
        note=note.rotate(rng.uniform(-85,85),expand=True,resample=Image.Resampling.BICUBIC)
        note.thumbnail((500,500),Image.Resampling.LANCZOS)
        x=rng.randint(0,512-note.width);y=rng.randint(0,512-note.height)
        b=note.getchannel('A').getbbox();im.paste(note,(x,y),note)
        if i%5==0:im=im.filter(ImageFilter.GaussianBlur(rng.uniform(.3,1.2)))
        save(im,[line(cls,(x+b[0],y+b[1],x+b[2],y+b[3]),512,512)],'train',f'irr_synth_{i:04}')
    if synthetic_only: return
    sift=cv2.SIFT_create(nfeatures=3500);matcher=cv2.BFMatcher()
    templates=[]
    for p in refs:
        im=cv2.imread(str(p),0);k,d=sift.detectAndCompute(im,None)
        templates.append((int(p.stem.split('_')[0]),im.shape,k,d))
    accepted=[];rejected=[]
    for p in [p for p in files if p.parent.name=='test']:
        im=cv2.imread(str(p));h,w=im.shape[:2];scale=min(1,1000/max(h,w));im=cv2.resize(im,(round(w*scale),round(h*scale)));h,w=im.shape[:2]
        k,d=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),None);amount=int(p.stem.split('_')[0]);best=None
        if d is None:rejected.append(p.name);continue
        for a,(th,tw),tk,td in templates:
            if a!=amount:continue
            good=[m for pair in matcher.knnMatch(td,d,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.72*n.distance]
            if len(good)<10:continue
            src=np.float32([tk[m.queryIdx].pt for m in good]);dst=np.float32([k[m.trainIdx].pt for m in good])
            H,mask=cv2.findHomography(src,dst,cv2.RANSAC,4)
            if H is None:continue
            n=int(mask.sum());poly=cv2.perspectiveTransform(np.float32([[[0,0],[tw,0],[tw,th],[0,th]]]),H)[0]
            area=abs(cv2.contourArea(poly));b=np.array([*poly.min(0),*poly.max(0)])
            if n<10 or n/len(good)<.45 or not cv2.isContourConvex(poly) or not .035*w*h<area<.98*w*h:continue
            if (b[:2]<-8).any() or b[2]>w+8 or b[3]>h+8:continue
            b=np.clip(b,[0,0,0,0],[w,h,w,h])
            if best is None or n>best[0]:best=(n,b)
        if best:accepted.append((p,amount,im,best[1]))
        else:rejected.append(p.name)
    counts=Counter();audit=[]
    for p,a,im,b in sorted(accepted):
        # All real Iranian images are held out, never used to train.
        split='val' if counts[a]%2==0 else 'test';counts[a]+=1
        h,w=im.shape[:2];save(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)),[line(AMOUNTS.index(a),b,w,h)],split,'irr_'+p.stem)
        audit.append({'file':str(p.relative_to(ROOT)), 'split':split,'box':b.tolist(),'method':'SIFT RANSAC pseudo-label'})
    (OUT/'iran_annotation_audit.json').write_text(json.dumps({'accepted':audit,'rejected':rejected},indent=2))
    print('Iran real accepted',len(accepted),'rejected',len(rejected),flush=True)


def usd():
    cache=OUT/'source/usd';cache.mkdir(parents=True,exist_ok=True)
    meta=fetch('https://huggingface.co/api/datasets/'+HF,cache/'metadata.json')
    revision=json.loads(meta.read_text())['sha'];base=f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}/datasets/{HF}/resolve/{revision}/"
    fetch(base+'README.md',cache/'README.md');fetch(base+'README.roboflow.txt',cache/'README.roboflow.txt')
    seen=set();seen_names=set();manifest=[]
    # Test first: duplicate source filenames and exact images cannot leak into training.
    for source,split,limit in [('test','test',25),('valid','val',30),('train','train',120)]:
        coco=json.loads(fetch(base+source+'/_annotations.coco.json',cache/(source+'.json')).read_text())
        cats={c['id']:c['name'] for c in coco['categories']};ann=defaultdict(list)
        for a in coco['annotations']:ann[a['image_id']].append(a)
        count=Counter();items=list(coco['images']);random.Random(42).shuffle(items);selected=[]
        for item in items:
            aa=ann[item['id']]
            if not aa:continue # removed $2 annotations must not become negatives
            labels=[]
            for a in aa:
                name=cats[a['category_id']];m=re.search(r'(100|50|20|10|5|1)\s*USD',name)
                if not m:break
                labels.append((NAMES.index('usd_'+m.group(1)),a['bbox']))
            else:
                key=item['file_name'].split('.rf.')[0]
                if key in seen_names:continue
                cs=set(c for c,b in labels)
                if all(count[c]>=limit for c in cs):continue
                seen_names.add(key);count.update(cs);selected.append((item,labels))
        def get(it):
            item,labels=it;p=fetch(base+source+'/'+item['file_name'],cache/source/item['file_name']);return item,labels,p
        with ThreadPoolExecutor(max_workers=12) as pool:
            for item,labels,p in pool.map(get,selected):
                im=Image.open(p).convert('RGB');digest=hashlib.sha256(im.tobytes()).hexdigest()
                if digest in seen:continue
                seen.add(digest);w,h=im.size;rows=[]
                for c,(x,y,bw,bh) in labels:
                    b=(max(0,x),max(0,y),min(w,x+bw),min(h,y+bh))
                    if b[2]>b[0] and b[3]>b[1]:rows.append(line(c,b,w,h))
                stem='usd_'+hashlib.sha256(item['file_name'].encode()).hexdigest()[:18]
                im.thumbnail((768,768));save(im,rows,split,stem)
                manifest.append({'source':source+'/'+item['file_name'],'split':split,'sha256_pixels':digest,'output':stem})
        print('USD',split,len(selected),dict(count),flush=True)
    (OUT/'usd_manifest.json').write_text(json.dumps({'repository':HF,'revision':revision,'images':manifest},indent=2))

if __name__=='__main__':
    for s in ['train','val','test']:
        for d in ['images','labels']:(OUT/d/s).mkdir(parents=True,exist_ok=True)
    usd()
    if not (OUT/'iran_annotation_audit.json').exists(): iran()
    (OUT/'data.yaml').write_text(yaml.safe_dump({'path':str(OUT),'train':'images/train','val':'images/val','test':'images/test','names':dict(enumerate(NAMES))},sort_keys=False))
    print('Dataset ready:',OUT,flush=True)
