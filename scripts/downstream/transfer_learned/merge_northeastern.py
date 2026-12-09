# scripts/downstream/transfer_learned/merge_northeastern.py
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from src.config import PATHS

results_dir  = Path(PATHS['results_dir']) / 'downstream' / 'transfer_learned' / \
               (sys.argv[1] if len(sys.argv) > 1 else 'on_original') / 'northeastern'
per_cond_dir = results_dir / 'raw' / 'per_condition'

macro_files = sorted(per_cond_dir.glob('macro_metrics_*.csv'))
per_sp_files = sorted(per_cond_dir.glob('per_species_*.csv'))

print(f"Found {len(macro_files)} macro files, {len(per_sp_files)} per-species files")

if not macro_files or not per_sp_files:
    sys.exit(f"No per-condition files in {per_cond_dir}")

pd.concat([pd.read_csv(f) for f in macro_files]).to_csv(
    results_dir / 'macro_metrics.csv', index=False)
print("Saved macro_metrics.csv")

pd.concat([pd.read_csv(f) for f in per_sp_files]).to_csv(
    results_dir / 'per_species.csv', index=False)
print("Saved per_species.csv")