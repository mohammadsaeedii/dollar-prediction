"""Build a fresh dataset if requested, then train a separate candidate model."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--prepare',action='store_true',help='Build data in an empty data/multicurrency directory')
 parser.add_argument('--epochs',type=int,default=30)
 args=parser.parse_args()
 data=ROOT/'data/multicurrency'
 if args.prepare:
  if any((data/'images').glob('*/*.jpg')):
   parser.error('data/multicurrency already has images; use an empty dataset directory for --prepare')
  for script in ['prepare_iran.py','prepare_evaluation.py','prepare_usd_voc.py',
                 'add_million_rial.py','promote_real_training.py',
                 'prepare_usd_hf_train.py','prepare_extra_usd_val.py']:
   print('Starting',script,flush=True)
   subprocess.run([sys.executable,str(ROOT/'scripts'/script)],cwd=ROOT,check=True)
 if not (data/'data.yaml').exists():
  parser.error('Dataset missing; first build it with --prepare')
 output=ROOT/'runs/multicurrency_candidate'
 if output.exists() and any(output.iterdir()):
  parser.error(f'Candidate model already exists: {output}; choose a fresh output in train_multicurrency.py')
 subprocess.run([sys.executable,str(ROOT/'scripts/train_multicurrency.py'),
                 '--epochs',str(args.epochs),'--output',str(output)],cwd=ROOT,check=True)
