"""Build the Iranian training scenes and reviewed real evaluation labels."""
import subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_multicurrency import OUT,ROOT,iran
if __name__=='__main__':
 for d in ['images','labels']:
  for s in ['train','val','test']:(OUT/d/s).mkdir(parents=True,exist_ok=True)
 iran()
 subprocess.run([sys.executable,str(ROOT/'scripts/review_iran_labels.py')],check=True)
