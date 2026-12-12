"""Prototype 1,000,000 rial class from attributed catalogue scans.
The validation scenes are synthetic and do not establish webcam accuracy.
"""
from pathlib import Path
from PIL import Image,ImageEnhance
import random,yaml,json,hashlib
from scripts.prepare_multicurrency import OUT,ROOT,save,line,NAMES,fetch
SOURCE=OUT/'source/iran_million'
URL='https://globenote.net/banknote/iran/iran-1000000-rials-2022-pick-166/'
TRAIN=['IRNW0166o.jpg','IRNW0166r.jpg','IRNWCBIRI2020-1000000o.jpg','IRNWCBIRI2020-1000000r.jpg','IRNWCBIRI2014-1000000o.jpg','IRNWCBIRI2010-1000000o.jpg']
VAL=['iran-1000000-rials-2026-f-768x340.jpg']
SOURCE_SHA256={
 'IRNW0166o.jpg':'0311be17fb3d46a5dfeb721f810ba270a66cc5173013f998e89e786506b1a038',
 'IRNW0166r.jpg':'7609a369464dfaee2897fec7b78f6ee03581734fb8aeeb733182b6107ce5211b',
 'IRNWCBIRI2020-1000000o.jpg':'663b750e64525cb9524824578944a9980af967e6c184c742ffd7e7b541f67de6',
 'IRNWCBIRI2020-1000000r.jpg':'2766334b2f383a89ac45f61fd1caada87949854c96b78c6bb94b195b159311cc',
 'IRNWCBIRI2014-1000000o.jpg':'e0ec620fb8aa26db50f55d0913244ae7a4121d183632c4ab01789deaa12637f0',
 'IRNWCBIRI2010-1000000o.jpg':'54e11c5903c12f35a7c2def2c7bb992ecb98561d77e2deb1bb4ccbbcaebf8646',
 'iran-1000000-rials-2026-f-768x340.jpg':'f7cbf479c3ad072c4464b5f53dab3963e7306753998139b55e2d1f9af3567ac4',
}

def download_sources():
 for name,digest in SOURCE_SHA256.items():
  path=fetch('https://globenote.net/wp-content/uploads/2026/07/'+name,SOURCE/name)
  if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
   raise ValueError(f'Source checksum mismatch: {path}')

def scene(path,rng):
 bg=Image.new('RGB',(512,512),tuple(rng.randint(60,205) for _ in range(3)))
 note=Image.open(path).convert('RGBA');note.thumbnail((rng.randint(250,460),310));note=ImageEnhance.Brightness(note).enhance(rng.uniform(.7,1.3));note=note.rotate(rng.uniform(-55,55),expand=True,resample=Image.Resampling.BICUBIC);note.thumbnail((490,490))
 x=rng.randint(0,512-note.width);y=rng.randint(0,512-note.height);b=note.getchannel('A').getbbox();bg.paste(note,(x,y),note)
 return bg,[line(15,(x+b[0],y+b[1],x+b[2],y+b[3]),512,512)]
if __name__=='__main__':
 download_sources()
 for split,refs,count in [('train',TRAIN,180),('val',VAL,20),('test',VAL,10)]:
  for d in ['images','labels']:(OUT/d/split).mkdir(parents=True,exist_ok=True)
  rng=random.Random({'train':181,'val':272,'test':363}[split])
  for i in range(count):
   im,rows=scene(SOURCE/refs[i%len(refs)],rng);save(im,rows,split,f'million_synth_{i:03}')
 names=NAMES+['iran_cheque_1000000']
 (OUT/'data.yaml').write_text(yaml.safe_dump({'path':str(OUT),'train':'images/train','val':'images/val','test':'images/test','names':dict(enumerate(names))},sort_keys=False))
 (OUT/'million_source.json').write_text(json.dumps({'source':URL,'training_references':TRAIN,'validation_reference':VAL,'limitation':'Synthetic scenes and catalogue scans; no held-out webcam photos. Test shares the validation reference.'},indent=2))
 print('Added 1,000,000-rial prototype class; synthetic evaluation is not a real-world accuracy claim')
