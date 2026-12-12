"""Train and evaluate a joint detector, saving a machine-readable model card."""
import argparse,json,sys,time,csv
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from banknote_yolo.dataset import validate_dataset
from banknote_yolo.reliability import sha256
from ultralytics import YOLO
import torch
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=30);p.add_argument('--batch',type=int,default=16);p.add_argument('--imgsz',type=int,default=416);p.add_argument('--device',default='mps' if torch.backends.mps.is_available() else 'cpu');p.add_argument('--resume',action='store_true');p.add_argument('--model',default=str(ROOT/'yolo26n.pt'));p.add_argument('--output',type=Path,default=ROOT/'runs/multicurrency_release');a=p.parse_args()
 data=ROOT/'data/multicurrency/data.yaml';validate_dataset(data);out=a.output.resolve()
 start=time.time();model=YOLO(str(out/'weights/last.pt') if a.resume else a.model)
 model.train(data=str(data),epochs=a.epochs,imgsz=a.imgsz,batch=a.batch,device=a.device,workers=0,project=str(out.parent),name=out.name,exist_ok=True,seed=42,patience=10,close_mosaic=5,fliplr=0,flipud=0,degrees=25,perspective=.0003,translate=.15,scale=.4,cache=False,plots=True,resume=a.resume)
 best=YOLO(str(out/'weights/best.pt'))
 validation=best.val(data=str(data),split='val',conf=.5,imgsz=a.imgsz,batch=a.batch,device=a.device,workers=0,project=str(out.parent),name='multicurrency_validation',plots=True)
 counts=Counter()
 for label in (data.parent/'labels/val').glob('*.txt'):
  counts.update({int(row.split()[0]) for row in label.read_text().splitlines() if row.strip()})
 evidence=[{'class':best.names[int(c)],'images':counts[int(c)],'precision':float(validation.box.p[i]),'recall':float(validation.box.r[i]),'ap50':float(validation.box.ap50[i])} for i,c in enumerate(validation.box.ap_class_index)]
 metrics=best.val(data=str(data),split='test',imgsz=a.imgsz,batch=a.batch,device=a.device,workers=0,project=str(out.parent),name='multicurrency_test',plots=True)
 card={'weights_sha256':sha256(out/'weights/best.pt'),'epochs_completed':len(list(csv.DictReader((out/'results.csv').open()))),'validation_per_class':evidence,'weights':str(out/'weights/best.pt'),'initial_model':a.model,'epochs_requested':a.epochs,'training_seconds':round(time.time()-start),'test_metrics':metrics.results_dict,'test_per_class':[{'class':best.names[int(c)],'ap50':float(metrics.box.ap50[i]),'ap50_95':float(metrics.box.ap[i])} for i,c in enumerate(metrics.box.ap_class_index)],'classes':best.names,'limitations':['Iranian boxes combine visually reviewed SIFT proposals and manual coarse boxes.','Small Iranian reference set and limited designs; no claim of webcam accuracy.','USD trains on VOC and HF photos. HF validation/test are from the same dataset family, and near duplicates may remain.','1,000,000-rial validation and test scenes are synthetic and share a source scan; no independent webcam accuracy estimate.','No counterfeit detection or currency conversion.']}
 (out/'model_card.json').write_text(json.dumps(card,indent=2));print(json.dumps(card,indent=2))
if __name__=='__main__':main()
