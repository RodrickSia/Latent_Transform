"""Score the first N attacked images of an unfinished VLM retrieval run (gallery = those N images and their captions).

Results go to <run>/eval_first<N>/ ; caption embeddings are cached under a separate dataset name so the
full-dataset caches are not replaced.
Usage: PYTHONPATH=src uv run python scripts/eval_vlm_partial.py --run-dir <run> --n 7927
"""
import argparse, dataclasses, json, logging
from pathlib import Path
from vlm.data import load_eval_set
from vlm.evaluate import evaluate_run, print_table
from vlm.models import VLM_TARGETS

p = argparse.ArgumentParser()
p.add_argument("--run-dir", type=Path, required=True)
p.add_argument("--n", type=int, required=True)
p.add_argument("--device", default="cuda")
a = p.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
run = json.loads((a.run_dir / "run.json").read_text())
es = load_eval_set(run["dataset"], a.n)
es = dataclasses.replace(es, name=f"{run['dataset']}_first{a.n}")
out = a.run_dir / f"eval_first{a.n}"
assert all((out / "images" / f"{s.path.stem}_adversarial.png").exists() for s in es.samples)
print(len(es.samples), "images", len(es.captions), "captions", flush=True)
res = evaluate_run(out, es, list(VLM_TARGETS), a.device, batch_size=64, workers=8)
print_table(res, es.task)
