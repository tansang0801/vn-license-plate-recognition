"""B (val_hard) step 1: larger pool of YOLO crops from VNLP detector-VALIDATION frames (reuses ocr_pipeline_probe).
Inference only, no training, no test split, no data modified.
  python scripts/val_hard_pool.py sample
  D:\app\.venv-detection\Scripts\python.exe scripts/val_hard_pool.py detect
Output: artifacts/val-hard-pool-20261115/
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocr_pipeline_probe as p
p.OUT = Path(__file__).resolve().parents[1] / "artifacts" / "val-hard-pool-20261115"
p.N, p.SEED = 2000, 20261115
{"sample": p.sample, "detect": p.detect}[sys.argv[1]]()
