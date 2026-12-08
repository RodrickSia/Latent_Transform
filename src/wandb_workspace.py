"""Create a saved W&B workspace view whose panels match the data: bar/scatter charts for the single-value
results, line plots for the insertion/deletion curves and the attack loss.

    WANDB_API_KEY=... PYTHONPATH=src .venv/bin/python src/wandb_workspace.py --project latent-transform-attack

The default "Workspace" tab auto-generates one line plot per metric key; result metrics (ASR, PSNR, AUC) exist only as
one final value per run, so those auto panels are empty. This view switches auto-generation off.
"""

import argparse

import wandb
import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--project", default="latent-transform-attack")
    p.add_argument("--entity", default=None)
    p.add_argument("--name", default="Experiment comparison")
    args = p.parse_args()
    entity = args.entity or wandb.Api().default_entity
    many = dict(max_runs_to_show=60, max_bars_to_show=60)
    sections = [
        ws.Section(name="Results across experiments", is_open=True, panels=[
            wr.BarPlot(title="Transfer ASR, clean-correct images (%, mean of the 8 other models)", metrics=["transfer_asr_clean_correct_mean"], orientation="h", **many),
            wr.BarPlot(title="White-box ASR, clean-correct images (%)", metrics=["whitebox_asr_clean_correct"], orientation="h", **many),
            wr.BarPlot(title="PSNR (dB)", metrics=["psnr_db"], orientation="h", **many),
            wr.ScatterPlot(title="PSNR vs transfer ASR (clean-correct)", x="psnr_db", y="transfer_asr_clean_correct_mean"),
            wr.ScatterPlot(title="PSNR vs white-box ASR (clean-correct)", x="psnr_db", y="whitebox_asr_clean_correct"),
        ]),
        ws.Section(name="Transfer ASR per target model (clean-correct %)", is_open=False, panels=[
            wr.BarPlot(title=f"ASR clean-correct: {m}", metrics=[f"asr_clean_correct/{m}"], orientation="h", **many)
            for m in ("resnet50", "resnet152", "vgg16", "mobilenet_v2", "inception_v3", "vit_b_16", "pit_b", "visformer_small", "swin_t")]),
        ws.Section(name="Insertion / deletion curves", is_open=True, panels=[
            wr.LinePlot(title="Deletion curve (lower is better; x = fraction of pixels removed)", x="curves/fraction", y=["curves/deletion_map", "curves/deletion_random"]),
            wr.LinePlot(title="Insertion curve (higher is better; x = fraction of pixels put back)", x="curves/fraction", y=["curves/insertion_map", "curves/insertion_random"]),
            wr.BarPlot(title="Deletion AUC, raw map", metrics=["auc/raw/deletion_map"], orientation="h", **many),
            wr.BarPlot(title="Insertion AUC, raw map", metrics=["auc/raw/insertion_map"], orientation="h", **many),
        ]),
        ws.Section(name="Attack optimization", is_open=True, panels=[
            wr.LinePlot(title="Mean loss over optimization steps (lower is better)", x="Step", y=["attack/mean_loss"]),
            wr.LinePlot(title="Mean attack objective over optimization steps", x="Step", y=["attack/mean_objective"]),
        ]),
    ]
    workspace = ws.Workspace(entity=entity, project=args.project, name=args.name, sections=sections, auto_generate_panels=False)
    workspace.save()
    print("saved view:", args.name, "->", workspace.url)


if __name__ == "__main__":
    main()
