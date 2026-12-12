"""Rebuild the exact USD evaluation subset used for the shipped model."""
import json,hashlib,os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_multicurrency import ROOT,OUT,fetch,save
if __name__=='__main__':
 manifest=json.loads((ROOT/'configs/usd_evaluation.json').read_text())
 base=f"{os.environ.get('HF_ENDPOINT','https://huggingface.co')}/datasets/{manifest['repository']}/resolve/{manifest['revision']}/"
 def process(row):
  p=fetch(base+row['path'],OUT/'source/usd'/row['path'])
  if hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Source checksum mismatch: '+str(p))
  for d in ['images','labels']:(OUT/d/row['split']).mkdir(parents=True,exist_ok=True)
  im=Image.open(p).convert('RGB');im.thumbnail((768,768));save(im,row['labels'].splitlines(),row['split'],row['stem'])
 with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(process,manifest['images']))
 print('Verified evaluation images:',len(manifest['images']))
