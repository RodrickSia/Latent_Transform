"""Upload the experiments to Weights & Biases: one W&B run per experiment.

    wandb login                                   # once, in your own terminal
    PYTHONPATH=src .venv/bin/python src/wandb_upload.py --dry-run     # list what would be sent, send nothing
    PYTHONPATH=src .venv/bin/python src/wandb_upload.py --project latent-transform
    PYTHONPATH=src .venv/bin/python src/wandb_upload.py --mode offline --only l2w0.5   # write locally, sync later

Per attack run (outputs/<surrogate>/<run>): settings, per-model ASR (plain and clean-correct), mean transfer,
PSNR / L-inf, the post-hoc eps-clip table, the mean loss per optimization step, insertion/deletion AUC
(raw and Gaussian-smoothed maps) with their curve plots, and 50 sample images (clean | adversarial | |diff| x4).
Per VLM run (outputs/vlm/<task>_<dataset>/<surrogate>/<run>): settings, per-target ASR (zero-shot) or
TR/IR@K (retrieval), PSNR / SSIM / HM / ACD / RCD where computed, the loss curve and sample images. Runs still
being generated (no results yet) are skipped; partially scored retrieval runs are uploaded as incomplete.
Per PHN run: settings, the Pareto front table, the training losses and the front plots.
One extra "figures" run holds the saved comparison figures.

What is NOT uploaded: absolute paths, hostname, git information, system stats and code (disabled in the
W&B settings below). Existing runs (same id) are skipped, so the script can be re-run.
"""

import argparse
import json
import math
import re
import statistics as st
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
EXPL = ROOT / "src" / "explainability" / "results"
DATA = ROOT / "data" / "imagenet_eval"
SURROGATES = ("resnet50", "vit_b_16")
SAMPLE_BYTES = 90_000  # rough size of one composite sample image, for the dry-run estimate


def rid(name: str, suffix: str = "") -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)[: 64 - len(suffix)] + suffix


def read_json(path: Path):
    return json.loads(path.read_text())


def slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", text)[:64]


def attack_runs(only: str | None):
    for surrogate in SURROGATES:
        for d in sorted((OUT / surrogate).iterdir()):
            if (d / "run.json").exists() and (not only or only in d.name):
                yield surrogate, d


def vlm_runs(only: str | None):
    for d in sorted((OUT / "vlm").glob("*/*/*")) if (OUT / "vlm").exists() else []:
        if (d / "run.json").exists() and (not only or only in d.name):
            yield d


def clean_dir_for(meta: dict) -> Path:
    if meta.get("task") == "retrieval":
        return ROOT / "data" / "flickr30k" / "images" if "flickr" in meta["dataset"] else ROOT / "data" / "coco_test"
    return DATA


def phn_runs(only: str | None):
    for d in sorted((OUT / "phn").iterdir()) if (OUT / "phn").exists() else []:
        if (d / "phn_run.json").exists() and (not only or only in d.name):
            yield d


def tags_for(settings: dict, surrogate: str, complete: bool = True) -> list[str]:
    eps = settings.get("linf_eps")
    tags = [surrogate, settings["objective"], f"kappa{settings['kappa']:g}", f"penalty-{settings['penalty_norm']}",
            "unclipped" if eps is None else f"inloop-eps{round(eps * 255)}"]
    if settings.get("ops_neighbors", 0) > 0:
        tags.append("ops-gradient")
    if settings.get("steps") != 150:
        tags.append(f"steps{settings['steps']}")
    if not complete:
        tags.append("incomplete")
    return tags


def summary_metrics(surrogate: str, results: dict, quality: dict | None) -> dict:
    metrics, targets = {}, list(results)
    for t in targets:
        metrics[f"asr/{t}"] = results[t]["asr_pct"]
        metrics[f"asr_clean_correct/{t}"] = results[t]["clean_correct_asr_pct"]
        metrics[f"clean_accuracy/{t}"] = results[t]["clean_accuracy_pct"]
    others = [t for t in targets if t != surrogate]
    metrics["whitebox_asr_clean_correct"] = results[surrogate]["clean_correct_asr_pct"]
    metrics["whitebox_asr"] = results[surrogate]["asr_pct"]
    metrics["transfer_asr_mean"] = st.mean(results[t]["asr_pct"] for t in others)
    metrics["transfer_asr_clean_correct_mean"] = st.mean(results[t]["clean_correct_asr_pct"] for t in others)
    if quality:
        metrics["psnr_db"] = quality["psnr_db"]
        metrics["linf_255"] = quality["linf"] * 255
        metrics["mean_abs_change_255"] = quality["l1_mean_abs_error_255"]
    return metrics


def auc_metrics(run_name: str) -> tuple[dict, list[tuple[str, Path]]]:
    """Insertion/deletion means for the raw map and every smoothed variant that exists."""
    import csv
    metrics, plots = {}, []
    for suffix in ("", "_smooth2", "_smooth4", "_smooth8"):
        d = EXPL / f"{run_name}{suffix}"
        if not (d / "auc.csv").exists():
            continue
        rows = list(csv.DictReader(open(d / "auc.csv")))
        if len(rows) < 1000:
            continue
        key = "raw" if not suffix else suffix[1:]
        for col in ("deletion_map", "deletion_random", "insertion_map", "insertion_random"):
            metrics[f"auc/{key}/{col}"] = float(np.mean([float(r[col]) for r in rows]))
        metrics[f"auc/{key}/ins_minus_del"] = metrics[f"auc/{key}/insertion_map"] - metrics[f"auc/{key}/deletion_map"]
        if (d / "auc_curves.png").exists():
            plots.append((f"auc_curves_{key}", d / "auc_curves.png"))
    return metrics, plots


def loss_curve(run_log: Path) -> dict[int, tuple[float, float]]:
    """Mean loss and mean objective value per logged step (last pass per image wins after resumes)."""
    gen = re.compile(r"Generating image (\d+)/")
    stp = re.compile(r"Step (\d+)/\d+ \(pre-update\) \| loss=(\S+) \| eot_\w+=(\S+)")
    current, per_image = None, {}
    for line in run_log.read_text().splitlines():
        g = gen.search(line)
        if g:
            current = int(g.group(1))
            per_image[current] = {}
            continue
        m = stp.search(line)
        if m and current is not None:
            per_image[current][int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    steps = {}
    for values in per_image.values():
        for s, v in values.items():
            steps.setdefault(s, []).append(v)
    return {s: (st.mean(v[0] for v in vs), st.mean(v[1] for v in vs)) for s, vs in sorted(steps.items()) if len(vs) >= 20}


def eps_clip_rows(surrogate: str, run_dir: Path) -> list[list]:
    rows = []
    targets = None
    for e in sorted((run_dir / "eps_clip").glob("eps*"), key=lambda p: int(p.name[3:])) if (run_dir / "eps_clip").exists() else []:
        if not (e / "results.json").exists():
            continue
        r = read_json(e / "results.json")
        q = read_json(e / "quality.json") if (e / "quality.json").exists() else {}
        others = [t for t in r if t != surrogate]
        rows.append([int(e.name[3:]), q.get("psnr_db"), r[surrogate]["clean_correct_asr_pct"],
                     st.mean(r[t]["clean_correct_asr_pct"] for t in others), st.mean(r[t]["asr_pct"] for t in others)])
    return rows


DECIMALS = 3


def rnd(value):
    """Every number in the W&B tables is rounded to the same number of decimals."""
    return None if value is None else round(float(value), DECIMALS)


def results_table(wandb, results: dict):
    table = wandb.Table(columns=["Model", "Weights", "Clean accuracy (%)", "ASR (%)", "ASR on clean-correct (%)", "Fooled (clean-correct images)"])
    for t, v in results.items():
        table.add_data(t, str(v.get("weights", "")).replace("_Weights.", " ").replace("ImageClassification", ""),
                       rnd(v["clean_accuracy_pct"]), rnd(v["asr_pct"]), rnd(v["clean_correct_asr_pct"]), int(v["successful_attacks_on_clean_correct"]))
    return table


def eps_table(wandb, rows: list[list]):
    return wandb.Table(columns=["Post-hoc clip eps (/255)", "PSNR (dB)", "White-box ASR, clean-correct (%)", "Transfer ASR, clean-correct (%)", "Transfer ASR, plain (%)"],
                       data=[[r[0], rnd(r[1]), rnd(r[2]), rnd(r[3]), rnd(r[4])] for r in rows])


def front_table(wandb, front: list[dict]):
    models = list(front[0]["asr_pct"])
    return wandb.Table(columns=["Ray (attack weight)", "Ray (penalty weight)", "PSNR (dB)", "Linf (/255)", "Mean transfer ASR (%)", *[f"ASR {m} (%)" for m in models]],
                       data=[[rnd(p["ray_attack"]), rnd(p["ray_penalty"]), rnd(p["psnr_db"]), rnd(p["linf_255"]), rnd(p["mean_transfer_asr_pct"]),
                              *[rnd(p["asr_pct"][m]) for m in models]] for p in front])


def sample_names(image_dir: Path, count: int) -> list[str]:
    names = sorted(p.name for p in image_dir.glob("*_adversarial.png"))
    if len(names) <= count:
        return names
    return [names[i] for i in np.linspace(0, len(names) - 1, count).round().astype(int)]


def composite(image_dir: Path, name: str, clean_dir: Path = DATA) -> Image.Image:
    stem = name.replace("_adversarial.png", "")
    clean = Image.open(clean_dir / f"{stem}.png").convert("RGB").resize((256, 256))
    adv = Image.open(image_dir / name).convert("RGB").resize((256, 256))
    diff = np.clip(np.abs(np.asarray(adv, dtype=np.int16) - np.asarray(clean, dtype=np.int16)) * 4, 0, 255).astype(np.uint8)
    sheet = Image.new("RGB", (768, 256))
    for i, im in enumerate((clean, adv, Image.fromarray(diff))):
        sheet.paste(im, (i * 256, 0))
    return sheet


def clean_config(settings: dict, meta: dict) -> dict:
    keep = {k: v for k, v in settings.items() if k not in ("mean", "std")}
    keep.update(surrogate=meta["surrogate"], seed=meta["seed"], vae=meta["vae"], n_images=len(meta["images"]),
                surrogate_weights=meta.get("surrogate_weights"), elapsed_seconds=meta.get("elapsed_seconds"),
                dataset=Path(meta["dataset"]).name)
    return keep


def plan(only: str | None, samples: int) -> list[dict]:
    items = []
    for surrogate, d in attack_runs(only):
        meta = read_json(d / "run.json")
        complete = (d / "results.json").exists()
        results_path = d / ("results.json" if complete else "results_partial.json")
        quality_path = d / ("quality.json" if (d / "quality.json").exists() else "quality_partial.json")
        quality = read_json(quality_path) if quality_path.exists() else None
        generated = len(list((d / "images").glob("*_adversarial.png"))) if (d / "images").exists() else 0
        auc, plots = auc_metrics(d.name)
        items.append(dict(kind="attack", surrogate=surrogate, dir=d, name=f"{surrogate}/{d.name}", meta=meta, quality=quality,
                          results_path=results_path if results_path.exists() else None, complete=complete, generated=generated,
                          auc=auc, plots=plots, n_samples=min(samples, len(list((d / 'images').glob('*_adversarial.png')))),
                          eps_clip=eps_clip_rows(surrogate, d)))
    for d in vlm_runs(only):
        meta = read_json(d / "run.json")
        generated = len(list((d / "images").glob("*_adversarial.png"))) if (d / "images").exists() else 0
        complete = (d / "results.json").exists()
        partial = sorted(d.glob("eval_first*/results.json"))
        results_path = d / "results.json" if complete else (partial[-1] if partial else None)
        if generated == 0 or results_path is None:      # still running, nothing scored yet
            continue
        key = f"{d.parent.name}/{d.name}"
        summary = read_json(d.parent.parent / "summary.json").get(key, {}) if (d.parent.parent / "summary.json").exists() else {}
        conf = read_json(d / "confidence_drop.json") if (d / "confidence_drop.json").exists() else {}
        items.append(dict(kind="vlm", dir=d, name=f"vlm/{d.parent.parent.name}/{key}", meta=meta, complete=complete,
                          results_path=results_path, generated=generated, summary=summary, conf=conf,
                          scored_on=None if complete else int(results_path.parent.name.removeprefix("eval_first")),
                          n_samples=min(samples, generated)))
    for d in phn_runs(only):
        rays = sorted((d / "rays").glob("*/images/*_adversarial.png")) if (d / "rays").exists() else []
        items.append(dict(kind="phn", dir=d, name=f"phn/{d.name}", n_samples=min(samples, len(rays)), rays=rays))
    figures = [p for pat in ("outputs/resnet50/eps_clip_examples/*.png", "outputs/vit_b_16/*.png", "outputs/phn/*.png") for p in ROOT.glob(pat)]
    if figures and not only:
        items.append(dict(kind="figures", name="figures", paths=sorted(figures), n_samples=0))
    return items


def settings_obj(wandb, mode: str):
    base = dict(mode=mode, silent=True, console="off")
    for extra in (dict(disable_git=True, save_code=False, x_disable_meta=True, x_disable_stats=True),
                  dict(disable_git=True, save_code=False)):
        try:
            return wandb.Settings(**base, **extra)
        except Exception:
            continue
    return wandb.Settings(**base)


def upload(item: dict, wandb, args, samples: int) -> None:
    kind = item["kind"]
    config, tags, group = {}, [], kind
    if kind == "attack":
        meta = item["meta"]
        config, tags, group = clean_config(meta["settings"], meta), tags_for(meta["settings"], item["surrogate"], item["complete"]), item["surrogate"]
        config.update(status=meta["status"] if item["complete"] else "incomplete", images_generated=item["generated"])
        if "3.5" in str(meta.get("vae", "")):
            tags.append("vae-sd3.5")
    elif kind == "vlm":
        meta = item["meta"]
        config = {k: v for k, v in meta["settings"].items() if k not in ("mean", "std")}
        config.update(task=meta["task"], dataset=meta["dataset"], surrogate=meta["surrogate"], surrogate_weights=meta["surrogate_weights"],
                      vae=meta["vae"], seed=meta["seed"], n_images=len(meta["images"]), images_generated=item["generated"],
                      elapsed_seconds=meta.get("elapsed_seconds"), status=meta["status"] if item["complete"] else "incomplete")
        tags = ["vlm", meta["task"], *tags_for(meta["settings"], meta["surrogate"], item["complete"])]
        group = f"vlm-{meta['task']}_{meta['dataset']}"
    elif kind == "phn":
        a = read_json(item["dir"] / "phn_run.json")["args"]
        config = {k: (Path(v).name if isinstance(v, str) and v.startswith("/") else v) for k, v in a.items()}
        tags = ["phn", f"solver-{a['solver']}", f"penalty-{a['penalty_norm']}"]
    run = wandb.init(project=args.project, entity=args.entity, name=item["name"], id=rid(item["name"], args.id_suffix), group=group,
                     job_type=kind, config=config, tags=tags, reinit=True, settings=settings_obj(wandb, args.mode))
    if kind == "attack":
        d = item["dir"]
        results = read_json(item["results_path"]) if item["results_path"] else None
        for step, (loss, objective) in loss_curve(d / "run.log").items():   # first: explicit steps must precede auto-stepped logs
            run.log({"attack/mean_loss": loss, "attack/mean_objective": objective, "attack/step": step}, step=step)
        run.summary.update({"images_generated": item["generated"], "complete": item["complete"]})
        if results:
            run.summary.update(summary_metrics(item["surrogate"], results, item["quality"]))
            if not item["complete"]:
                run.summary["scored_on_images"] = item["generated"]
        run.summary.update(item["auc"])
        if results:
            run.log({"results_per_model": results_table(wandb, results)})
        if item["eps_clip"]:
            run.log({"post_hoc_eps_clip": eps_table(wandb, item["eps_clip"])})
        for key, path in item["plots"]:
            run.log({key: wandb.Image(str(path))})
        run.log({"samples": [wandb.Image(composite(d / "images", n), caption=n.replace("_adversarial.png", "") + "  |  clean · adversarial · |diff|×4")
                             for n in sample_names(d / "images", samples)]})
    elif kind == "vlm":
        d, meta, results = item["dir"], item["meta"], read_json(item["results_path"])
        for step, (loss, objective) in loss_curve(d / "run.log").items():
            run.log({"attack/mean_loss": loss, "attack/mean_objective": objective, "attack/step": step}, step=step)
        run.summary.update({"images_generated": item["generated"], "complete": item["complete"]})
        if item["scored_on"]:
            run.summary["scored_on_images"] = item["scored_on"]
        sur, others = meta["surrogate"], [t for t in results if t != meta["surrogate"]]
        if meta["task"] == "zeroshot":
            run.summary.update(summary_metrics(sur, results, None))
            run.log({"results_per_model": results_table(wandb, results)})
        else:
            cols = [k for k in results[sur] if k.endswith("_pct") or k.endswith("queries")]
            for t, v in results.items():
                run.summary.update({f"{k}/{t}": v[k] for k in cols})
            for k in ("tr_asr_pct", "ir_asr_pct", "tr@1_adversarial_pct", "ir@1_adversarial_pct"):
                if k in results[sur]:
                    run.summary[f"transfer_mean/{k}"] = st.mean(results[t][k] for t in others)
            run.log({"results_per_model": wandb.Table(columns=["Model", *cols], data=[[t, *[rnd(v[k]) for k in cols]] for t, v in results.items()])})
        names = {"psnr": "psnr_db", "ssim": "ssim", "l1": "mean_abs_change_255", "linf": "linf_255", "hm": "hm_transfer_ssim",
                 "hm_cc": "hm_transfer_clean_correct_ssim", "acd": "acd_mean", "rcd": "rcd_mean", "hm_acd": "hm_acd", "hm_rcd": "hm_rcd"}
        run.summary.update({v: item["summary"][k] for k, v in names.items() if k in item["summary"]})
        for t, v in item["conf"].items():
            run.summary.update({f"acd/{t}": v["acd"], f"rcd/{t}": v["rcd"]})
        clean_dir = clean_dir_for(meta)
        run.log({"samples": [wandb.Image(composite(d / "images", n, clean_dir), caption=n.replace("_adversarial.png", "") + "  |  clean · adversarial · |diff|×4")
                             for n in sample_names(d / "images", samples)]})
    elif kind == "phn":
        d = item["dir"]
        if (d / "train_log.csv").exists():
            import csv
            for row in csv.DictReader(open(d / "train_log.csv")):
                run.log({k: float(v) for k, v in row.items() if k != "step"}, step=int(row["step"]))
        if (d / "front.json").exists():
            front = read_json(d / "front.json")["front"]
            run.log({"pareto_front": front_table(wandb, front)})
        for png in sorted(OUT.glob(f"phn/front_{d.name}.png")):
            run.log({"front_plot": wandb.Image(str(png))})
        rays = item["rays"]
        if rays:
            pick = [rays[i] for i in np.linspace(0, len(rays) - 1, min(samples, len(rays))).round().astype(int)]
            run.log({"samples": [wandb.Image(str(p), caption=f"{p.parent.parent.name} {p.name}") for p in pick]})
    else:
        for p in item["paths"]:
            im = Image.open(p).convert("RGB")
            im.thumbnail((1800, 1800))
            run.log({f"figures/{p.stem}": wandb.Image(im, caption=str(p.relative_to(ROOT)))})
    run.finish()


def refresh_tables(items: list[dict], wandb, args) -> None:
    """Re-log the per-run tables (rounded, readable headers) into the existing runs; the UI shows the latest version."""
    api = wandb.Api()
    ids = {r.name: r.id for r in api.runs(f"{args.entity or api.default_entity}/{args.project}")}
    for item in items:
        if item["kind"] == "figures" or item["name"] not in ids:
            print("skip:", item["name"])
            continue
        print("refreshing tables:", item["name"], flush=True)
        run = wandb.init(project=args.project, entity=args.entity, id=ids[item["name"]], resume="must", settings=settings_obj(wandb, args.mode))
        if item["kind"] == "attack":
            if item["results_path"]:
                run.log({"results_per_model": results_table(wandb, read_json(item["results_path"]))})
            if item["eps_clip"]:
                run.log({"post_hoc_eps_clip": eps_table(wandb, item["eps_clip"])})
        elif (item["dir"] / "front.json").exists():
            run.log({"pareto_front": front_table(wandb, read_json(item["dir"] / "front.json")["front"])})
        run.finish()


def sync_auc(items: list[dict], wandb, args) -> list[str]:
    """Add insertion/deletion results and curve plots to existing runs that finished their AUC evaluation after upload."""
    api = wandb.Api()
    remote = {r.name: r for r in api.runs(f"{args.entity or api.default_entity}/{args.project}")}
    synced = []
    for item in items:
        if item["kind"] != "attack" or not item["auc"] or item["name"] not in remote:
            continue
        have = {k for k in remote[item["name"]].summary.keys() if k.startswith("auc/")}
        if set(item["auc"]) <= have:
            continue
        print("syncing AUC:", item["name"], flush=True)
        run = wandb.init(project=args.project, entity=args.entity, id=remote[item["name"]].id, resume="must", settings=settings_obj(wandb, args.mode))
        run.summary.update(item["auc"])
        for key, path in item["plots"]:
            run.log({key: wandb.Image(str(path))})
        run.finish()
        synced.append(item["name"])
    return synced


def log_curves(items: list[dict], wandb, args) -> list[str]:
    """Log the mean insertion/deletion curves (257 points, x = fraction of pixels) as data, so W&B line plots work."""
    api = wandb.Api()
    remote = {r.name: r for r in api.runs(f"{args.entity or api.default_entity}/{args.project}")}
    done = []
    for item in items:
        if item["kind"] != "attack" or item["name"] not in remote:
            continue
        variants = {}
        for suffix in ("", "_smooth2", "_smooth4", "_smooth8"):
            f = EXPL / f"{item['dir'].name}{suffix}" / "curves.npz"
            if f.exists():
                z = np.load(f)
                if len(z["deletion_map"]) >= 1000:
                    variants[suffix] = {k: z[k].mean(0) for k in ("deletion_map", "insertion_map", "deletion_random", "insertion_random")}
        r = remote[item["name"]]
        if not variants or r.summary.get("curves_logged"):
            continue
        print("logging curves:", item["name"], f"({len(variants)} variant(s))", flush=True)
        base = int(r.lastHistoryStep) + 1
        run = wandb.init(project=args.project, entity=args.entity, id=r.id, resume="must", settings=settings_obj(wandb, args.mode))
        run.define_metric("curves/fraction")
        run.define_metric("curves/*", step_metric="curves/fraction")
        n = len(next(iter(variants.values()))["deletion_map"])
        for i in range(n):
            row = {"curves/fraction": i / (n - 1)}
            first = next(iter(variants.values()))
            row["curves/deletion_random"], row["curves/insertion_random"] = float(first["deletion_random"][i]), float(first["insertion_random"][i])
            for suffix, c in variants.items():
                row[f"curves/deletion_map{suffix}"], row[f"curves/insertion_map{suffix}"] = float(c["deletion_map"][i]), float(c["insertion_map"][i])
            run.log(row, step=base + i)
        run.summary["curves_logged"] = True
        run.finish()
        done.append(item["name"])
    return done


def log_summary_table(items: list[dict], wandb, args) -> None:
    """One table with a row per attack experiment, for comparing runs side by side."""
    models = ["resnet50", "resnet152", "vgg16", "mobilenet_v2", "inception_v3", "vit_b_16", "pit_b", "visformer_small", "swin_t"]
    columns = ["Experiment", "Surrogate", "Objective", "kappa", "Penalty", "Penalty weight", "Budget", "Steps", "OPS gradient", "Complete",
               "PSNR (dB)", "Linf (/255)", "White-box ASR, clean-correct (%)", "Transfer ASR, plain (%)", "Transfer ASR, clean-correct (%)",
               *[f"ASR clean-correct {m} (%)" for m in models],
               "Deletion AUC (raw map)", "Insertion AUC (raw map)", "Deletion AUC (best sigma)", "Insertion AUC (best sigma)"]
    table = wandb.Table(columns=columns)
    for i in items:
        if i["kind"] != "attack":
            continue
        s, res = i["meta"]["settings"], (read_json(i["results_path"]) if i["results_path"] else None)
        sm = summary_metrics(i["surrogate"], res, i["quality"]) if res else {}
        auc = i["auc"]
        sig = [k.split("/")[1] for k in auc if k.endswith("/insertion_map") and k.split("/")[1] != "raw"]
        best = max(sig, key=lambda k: auc[f"auc/{k}/ins_minus_del"]) if sig else None
        eps = s.get("linf_eps")
        table.add_data(
            i["name"], i["surrogate"], s["objective"], s["kappa"], s["penalty_norm"], s["penalty_weight"] if s["penalty_norm"] != "none" else None,
            "unclipped" if eps is None else f"in-loop eps {round(eps * 255)}", s["steps"], f"{s['ops_neighbors']}x{s['ops_operators']}" if s.get("ops_neighbors", 0) else "off", i["complete"],
            rnd(sm.get("psnr_db")), rnd(sm.get("linf_255")), rnd(sm.get("whitebox_asr_clean_correct")), rnd(sm.get("transfer_asr_mean")), rnd(sm.get("transfer_asr_clean_correct_mean")),
            *[rnd(res[m]["clean_correct_asr_pct"]) if res and m in res else None for m in models],
            rnd(auc.get("auc/raw/deletion_map")), rnd(auc.get("auc/raw/insertion_map")),
            rnd(auc.get(f"auc/{best}/deletion_map")) if best else None, rnd(auc.get(f"auc/{best}/insertion_map")) if best else None)
    run = wandb.init(project=args.project, entity=args.entity, name="summary/all-experiments", id="summary_all_experiments" + args.id_suffix, group="summary",
                     job_type="summary", reinit=True, resume="allow", settings=settings_obj(wandb, args.mode))
    run.log({"all_experiments": table})
    run.finish()
    print("summary table logged:", table.data and len(table.data), "rows")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default="latent-transform-attack")
    p.add_argument("--entity", default=None, help="Defaults to your own W&B account.")
    p.add_argument("--mode", choices=("online", "offline"), default="online")
    p.add_argument("--samples", type=int, default=50, help="Sample images per experiment.")
    p.add_argument("--only", help="Only experiments whose name contains this text.")
    p.add_argument("--dry-run", action="store_true", help="List what would be uploaded; send nothing.")
    p.add_argument("--exclude", help="Skip experiments whose name contains this text.")
    p.add_argument("--names-file", help="Only experiments listed in this file (one name per line).")
    p.add_argument("--id-suffix", default="", help="Appended to every run id (W&B never reuses the id of a deleted run).")
    p.add_argument("--refresh-tables", action="store_true", help="Re-log the per-run tables (rounded, readable) into existing runs.")
    p.add_argument("--sync-auc", action="store_true", help="Add AUC results/plots to existing runs that lack them.")
    p.add_argument("--log-curves", action="store_true", help="Log mean insertion/deletion curves as data (for line plots).")
    p.add_argument("--summary-table", action="store_true", help="Log the cross-experiment comparison table to a 'summary' run.")
    p.add_argument("--no-skip-existing", action="store_true", help="Upload even if a run with the same id exists.")
    args = p.parse_args()

    items = plan(args.only, args.samples)
    if args.exclude:
        items = [i for i in items if args.exclude not in i["name"]]
    if args.names_file:
        wanted = {l.strip() for l in Path(args.names_file).read_text().splitlines() if l.strip()}
        items = [i for i in items if i["name"] in wanted]
    total_images = sum(i["n_samples"] for i in items)
    print(f"{len(items)} experiments, {total_images} sample images (about {total_images * SAMPLE_BYTES / 1e6:.0f} MB)")
    for i in items:
        extra = ""
        if i["kind"] == "attack":
            extra = f" | quality={'yes' if i['quality'] else 'no'} auc={len([k for k in i['auc'] if k.endswith('insertion_map')])} plots={len(i['plots'])} eps_clip={len(i['eps_clip'])}"
        if i["kind"] == "vlm":
            extra = f" | complete={i['complete']} scored_on={i['scored_on'] or 'all'} summary={'yes' if i['summary'] else 'no'} conf_drop={'yes' if i['conf'] else 'no'}"
        print(f"  [{i['kind']:<7}] {i['name']:<70} samples={i['n_samples']:>3}{extra}")
    if args.dry_run:
        return

    import os
    import tempfile
    base = Path(tempfile.gettempdir()) / "wandb-upload"          # neutral dirs: no username in staging paths
    for key in ("WANDB_DIR", "WANDB_DATA_DIR", "WANDB_CACHE_DIR"):
        os.environ[key] = str(base / key.lower())
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    import wandb
    if args.sync_auc:
        print("synced:", len(sync_auc(items, wandb, args)), "runs")
    if args.log_curves:
        print("curves logged for:", len(log_curves(items, wandb, args)), "runs")
    if args.refresh_tables:
        refresh_tables(items, wandb, args)
    if args.summary_table:
        log_summary_table(items, wandb, args)
    if args.refresh_tables or args.summary_table or args.sync_auc or args.log_curves:
        return
    existing = set()
    if args.mode == "online" and not args.no_skip_existing:
        try:
            api = wandb.Api()
            remote = list(api.runs(f"{args.entity or api.default_entity}/{args.project}"))
            existing = {r.id for r in remote} | {r.name for r in remote}   # names too: re-uploads used other id suffixes
        except Exception as exc:  # project does not exist yet
            print("no existing runs found:", type(exc).__name__)
    done = 0
    for item in items:
        if rid(item["name"], args.id_suffix) in existing or item["name"] in existing:
            print("skip (exists):", item["name"])
            continue
        print("uploading:", item["name"], flush=True)
        try:
            upload(item, wandb, args, args.samples)
        except wandb.errors.CommError as exc:
            if "previously created and deleted" not in str(exc):
                raise
            print("skip (deleted on W&B before; re-upload with --id-suffix to restore):", item["name"])
            continue
        done += 1
    print(f"done: {done} uploaded, {len(items) - done} skipped")


if __name__ == "__main__":
    main()
