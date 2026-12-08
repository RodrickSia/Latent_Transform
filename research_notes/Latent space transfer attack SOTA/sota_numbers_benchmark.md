# Published SOTA ASR for transfer attacks on the TransferAttack model set (RN-50 surrogate, untargeted, L-inf 16/255), and the gap to the user's latent attack (as of Nov 2026)

Conventions: VERBATIM = parsed from the raw README HTML (raw.githubusercontent.com, downloaded and parsed with a script, not summarized) or from pdftotext of the paper PDF. SNIPPET = from a WebFetch summarizer and not re-checked against the PDF. COMPUTED = my arithmetic on verbatim numbers. Mean-7 = unweighted mean over VGG-16, MN-v2, Inc-v3, ViT, PiT, Visformer, Swin (black-box targets only, RN-50 excluded). CNN-3 = VGG/MN/Inc mean. ViT-4 = ViT/PiT/Visformer/Swin mean.

This file builds on `research_notes/Generative transfer attack SOTA/benchmarks_and_protocols.md` (the generator rows and protocol checklist there are not repeated). The coordinator pointed to `research_notes/benchmarks_and_protocols.md`, but that file does not exist. The real file is in the "Generative transfer attack SOTA" subfolder.

User's numbers for comparison (latent attack + OPS): RN-50 (white-box) 93.2, RN-152 62.1, VGG-16 58.5, MN-v2 71.6, Inc-v3 60.4, ViT-B/16 49.5, PiT-B 39.3, Visformer 47.1, Swin-T 50.0. COMPUTED: Mean-7 = 53.77, CNN-3 = 63.5, ViT-4 = 46.5.

## Q1. What does OPS (CVPR 2025) report, and what do its baselines report in the same table?

### Takeaway
The OPS paper does not use a ResNet-50 surrogate. Its Table 1 uses ResNet-18 and different CNN targets (RN-101, ResNeXt-50, DenseNet-121), with OPS(10,30,30) reaching ViT 76.3 / PiT 82.1 / Visformer 92.6 / Swin 93.6. The RN-50-surrogate OPS numbers come from the TransferAttack README / benchmark paper (arXiv 2602.23117, Table III): VGG 98.8, MN-v2 98.6, Inc-v3 98.7, ViT 90.6, PiT 95.3, Visformer 97.1, Swin 96.3 (white-box RN-50 99.8). That is the strongest published single-RN-50-surrogate row on this model set.

### Cited Findings
- OPS paper setup (VERBATIM): it uses the TransferAttack benchmark; normally trained models are "ResNet-18, ResNet-101, ResNeXt-50, DenseNet-121, ViT, PiT, Visformer, and Swin"; MI defaults "ϵ = 16, T = 10, α = 1.6, µ = 1"; K_list = [1,2,3,4], R_list = [0.5 … 3.0]×ϵ; N_e = N_p = 5 by default; cost is T·(N_p·N_e + 1) gradients; RTX 3090; batch size 32 (L2T batch size 2 because of memory) — [OPS CVPR 2025 PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf), Sec. 4.1, 3.5
- OPS paper Table 1 (VERBATIM), **ResNet-18 surrogate**, columns RN-18* / RN-101 / ResNeXt-50 / DN-121 / ViT / PiT / Visformer / Swin:
  - VMI (2021) 100.0* 62.2 65.7 89.5 28.3 39.4 53.2 59.1
  - GRA (2022) 100.0* 66.2 72.0 94.2 30.7 41.0 54.8 63.6
  - PGN (2023) 100.0* 69.3 71.7 94.9 32.5 43.5 56.7 65.7
  - NCS (2024) 100.0* 78.8 82.2 96.9 43.3 53.7 67.9 74.8
  - SIA (2023) 100.0* 86.4 89.9 99.3 42.5 59.1 77.2 76.7
  - DeCoWA (2024) 100.0* 84.8 88.0 98.7 56.1 65.2 79.8 79.8
  - BSR (2024) 100.0* 85.1 88.4 98.6 41.1 58.1 76.1 75.6
  - L2T (2024) 100.0* 88.6 90.0 98.5 51.6 64.7 79.5 79.9
  - OPS(10,5,5) 99.8* 88.8 90.3 98.6 58.7 68.1 81.4 82.1
  - OPS(10,10,10) 100.0* 94.8 95.6 99.7 71.2 77.1 88.7 89.9
  - OPS(10,30,30) 100.0* 97.1 97.5 99.9 76.3 82.1 92.6 93.6
  — [OPS CVPR 2025 PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf), Table 1. MI/DIM/TIM/SIM/Admix/SSM are not in this table. The paper only mentions DIM/DEM in the text.
- OPS paper Table 2 (VERBATIM, RN-18 surrogate, defenses; columns Inc-v3ens3 / Inc-v4ens4 / IncRes-v2ens / RN-50 fast-2px / RN-50 fast-4px / RN-50 RS / RN-101 HGD / RN-101 NRP): OPS(10,30,30) 97.3 97.8 95.5 61.2 52.2 57.8 97.8 86.4; L2T 86.7 87.1 76.7 44.1 43.0 33.6 87.6 62.2; BSR 77.3 76.7 62.8 36.9 38.6 27.1 78.7 48.2 — [OPS PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf), Table 2
- RN-50-surrogate rows for OPS and the input-transformation baselines (VERBATIM, benchmark Table III, "adversarial examples are generated on RN50"; columns RN-50 / VGG-16 / MN-v2 / Inc-v3 / ViT / PiT / Visformer / Swin | AT HGD RS NRP DiffPure | 13-column Average):
  - DIM 98.7 71.0 66.2 57.1 27.5 39.7 49.5 45.3 | 41.4 42.0 28.8 58.3 19.9 | 49.6
  - TIM 97.8 57.9 46.9 38.9 15.3 16.5 23.2 19.0 | … | 38.8
  - SIM 100.0 70.2 64.4 52.1 24.5 36.9 48.1 43.5 | … | 47.9
  - DEM 99.9 93.1 89.3 91.0 48.2 63.5 78.2 71.4 | … | 68.1
  - Admix 100.0 79.9 77.7 67.7 32.5 49.3 62.5 58.2 | … | 56.6
  - SSM (SSA) 98.0 88.8 86.4 83.1 50.7 68.3 76.3 75.7 | … | 68.7
  - SIA 99.4 94.3 92.7 83.1 50.0 76.7 86.5 83.6 | … | 71.1
  - STM 97.5 90.2 88.9 88.3 56.7 73.0 80.3 77.5 | … | 73.0
  - DeCoWA 92.6 98.7 97.7 94.2 59.8 63.9 82.6 75.6 | … | 74.4
  - L2T 99.5 95.1 94.2 90.7 63.2 80.6 88.0 86.4 | … | 76.4
  - BSR 99.0 96.8 95.6 90.8 54.3 79.9 89.3 84.7 | … | 74.0
  - MFI 95.2 84.6 83.3 83.3 45.0 62.2 72.4 68.4 | … | 67.8
  - OPS 99.8 98.8 98.6 98.7 90.6 95.3 97.1 96.3 | 60.9 98.1 69.4 92.5 88.9 | 91.2
  — [arXiv 2602.23117 PDF](https://arxiv.org/pdf/2602.23117), Table III; identical to the [TransferAttack README](https://github.com/Trustworthy-AI-Group/TransferAttack) (raw README parsed)
- MI-FGSM baseline (VERBATIM, README, RN-50 surrogate): 99.9 57.9 53.4 37.4 14.5 22.5 26.2 28.1 — [TransferAttack README](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/README.md)
- The benchmark's OPS configuration (code, VERBATIM from ops.py): defaults `epsilon=16/255, epoch=10, beta=2., num_sample_neighbor=30, num_sample_operator=30, sample_levels=range(2,5), sample_ratios=np.arange(0.,1.5,0.25)+0.25`, alpha = epsilon/epoch. So the README row is the heavy OPS(10,30,30) setting: (30·30+1) = 901 gradient evaluations per iteration, about 9,010 per image — [ops.py](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/transferattack/input_transformation/ops.py)
- Original BSR and L2T settings. BSR (CVPR 2024) evaluates on 1,000 images against Inc-v3 / Inc-v4 / IncRes / Res-101-family models (TF-style model set), ϵ=16, T=10 — [BSR arXiv 2308.10299](https://arxiv.org/pdf/2308.10299) (pdftotext, Sec. 4.1). L2T (CVPR 2024) crafts on ResNet-18 (also ResNet-101 etc. in Table 3) against ten models (RN-18, RN-101, ResNeXt-50, DN-121, Inc-v3, Inc-v4, ViT, PiT, Visformer, Swin), ϵ=16, T=10, α=1.6, 2 operations, 10 samples — [L2T arXiv 2405.14077](https://arxiv.org/pdf/2405.14077), Sec. 4.1, Tables 2-3. Neither original paper has an RN-50-surrogate row on this model set. The RN-50 numbers for them exist only in the TransferAttack benchmark.

### Inferences
- The "OPS" number the user is chasing (ViT 90.6, PiT 95.3 …) is the benchmark's OPS(10,30,30) on RN-50. It is not a number from the OPS paper. With the light OPS(10,5,5) configuration the paper's RN-18 ViT number is 58.7, against 76.3 for (10,30,30). The per-image gradient budget therefore matters a lot. If the user's "latent + OPS" uses fewer operator/neighbor samples, part of the gap is a compute-budget gap.
- Surrogate quality goes RN-18 (OPS paper) < RN-50 V2 (benchmark). The benchmark's OPS ViT number (90.6) is higher than the paper's RN-18 one (76.3), which fits a stronger, augmentation-trained RN-50 surrogate (see Q5).

### Gaps
- No RN-50-surrogate OPS ablation over (T, N_p, N_e) has been published. I found only the RN-18 one.
- No published number for RN-152 as a target with an RN-50 surrogate in this harness (see Q5).

## Q2. Newest and strongest attacks (2024-2026) on this model set: per-model numbers

### Takeaway
On the RN-50-surrogate TransferAttack harness, OPS (CVPR 2025) is clearly the best single-surrogate attack (Mean-7 96.5). The next tier is DRA (model-related, Mean-7 88.2; needs a fine-tuned surrogate), MEF (gradient, 86.7), L2T (85.5), BSR (84.5), DeCoWA (81.8), SIA (81.0), AWT (2025, 80.9) and BFA (80.7). Feature-level attacks (FIA 39.4, NAA 40.4, ILPD 69.7) and the classic model-related attacks (SGM 47.2, LinBP 48.5, BPA 72.6) are far below. The user's 53.8 sits about at VMI-FGSM / SMI-FGRM level (54.6 / 54.7), above DIM (50.9) and below Admix (61.1).

### Cited Findings
All rows VERBATIM from the raw TransferAttack README (same numbers as arXiv 2602.23117 Tables II-XI where checked). Each row is surrogate RN-50 (torchvision weights="DEFAULT"), ϵ=16/255, T=10, α=1.6/255, MI-FGSM backbone, 1,000 ImageNet-compatible images, ASR over all 1,000 images. Columns: RN-50 | VGG-16 | MN-v2 | Inc-v3 | ViT | PiT | Visformer | Swin || Mean-7 / CNN-3 / ViT-4 (COMPUTED). Year is from the README method list. Source for all rows: [TransferAttack README](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/README.md).

Top single-RN-50-surrogate rows (ranked by Mean-7):

| Method (category, year) | RN-50 | VGG-16 | MN-v2 | Inc-v3 | ViT | PiT | Visf. | Swin | Mean-7 | CNN-3 | ViT-4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OPS (input-trans., Guo et al. 2025, CVPR) | 99.8 | 98.8 | 98.6 | 98.7 | 90.6 | 95.3 | 97.1 | 96.3 | 96.49 | 98.7 | 94.8 |
| DRA (model-related, fine-tuned surrogate) | 94.3 | 96.8 | 97.8 | 95.0 | 75.3 | 77.7 | 88.7 | 86.4 | 88.24 | 96.5 | 82.0 |
| MEF (gradient, Qiu et al. 2024) | 99.3 | 95.3 | 94.1 | 91.4 | 68.4 | 80.8 | 88.7 | 88.3 | 86.71 | 93.6 | 81.5 |
| L2T (input-trans., Zhu et al. 2024, CVPR) | 99.5 | 95.1 | 94.2 | 90.7 | 63.2 | 80.6 | 88.0 | 86.4 | 85.46 | 93.3 | 79.6 |
| BSR (input-trans., Wang et al. 2024, CVPR) | 99.0 | 96.8 | 95.6 | 90.8 | 54.3 | 79.9 | 89.3 | 84.7 | 84.49 | 94.4 | 77.0 |
| DeCoWA (input-trans., Lin et al. 2024, AAAI) | 92.6 | 98.7 | 97.7 | 94.2 | 59.8 | 63.9 | 82.6 | 75.6 | 81.79 | 96.9 | 70.5 |
| SIA (input-trans., 2023, ICCV) | 99.4 | 94.3 | 92.7 | 83.1 | 50.0 | 76.7 | 86.5 | 83.6 | 80.99 | 90.0 | 74.2 |
| AWT (model-related, Chen et al. 2025) | 98.6 | 91.5 | 90.4 | 86.5 | 60.0 | 75.7 | 81.0 | 81.3 | 80.91 | 89.5 | 74.5 |
| BFA (adv. objective, Wang et al. 2024) | 98.4 | 94.1 | 92.3 | 84.8 | 52.7 | 73.2 | 85.8 | 82.3 | 80.74 | 90.4 | 73.5 |
| P2FA (adv. objective, Liu et al. 2025) | 100.0 | 97.9 | 97.6 | 84.0 | 43.7 | 64.9 | 86.0 | 83.2 | 79.61 | 93.2 | 69.5 |
| STM (input-trans.) | 97.5 | 90.2 | 88.9 | 88.3 | 56.7 | 73.0 | 80.3 | 77.5 | 79.27 | 89.1 | 71.9 |
| DEM (input-trans.) | 99.9 | 93.1 | 89.3 | 91.0 | 48.2 | 63.5 | 78.2 | 71.4 | 76.39 | 91.1 | 65.3 |
| PGN (gradient, 2023) | 98.7 | 88.7 | 86.3 | 85.5 | 50.1 | 68.7 | 76.9 | 73.6 | 75.69 | 86.8 | 67.3 |
| SSM/SSA (input-trans.) | 98.0 | 88.8 | 86.4 | 83.1 | 50.7 | 68.3 | 76.3 | 75.7 | 75.61 | 86.1 | 67.8 |
| AITL | 94.5 | 87.2 | 84.9 | 82.8 | 52.7 | 68.0 | 75.3 | 72.7 | 74.80 | 85.0 | 67.2 |
| BPA (model-related) | 96.2 | 96.9 | 94.5 | 84.9 | 41.4 | 50.2 | 75.1 | 65.3 | 72.61 | 92.1 | 58.0 |
| MA (model-related, Ma et al. 2024) | 96.0 | 95.8 | 92.4 | 83.5 | 38.4 | 53.2 | 74.3 | 70.9 | 72.64 | 90.6 | 59.2 |
| GRA (gradient) | 97.5 | 84.6 | 83.5 | 81.9 | 46.3 | 61.9 | 72.9 | 70.9 | 71.71 | 83.3 | 63.0 |
| MFI (input-trans., Qian et al. 2024) | 95.2 | 84.6 | 83.3 | 83.3 | 45.0 | 62.2 | 72.4 | 68.4 | 71.31 | 83.7 | 62.0 |
| ILPD (adv. objective) | 97.9 | 87.4 | 85.8 | 72.2 | 44.6 | 60.7 | 69.3 | 67.6 | 69.66 | 81.8 | 60.6 |
| ANDA (gradient, Fang et al. 2024) | 99.9 | 84.5 | 81.6 | 72.4 | 41.4 | 60.7 | 71.3 | 66.8 | 68.39 | 79.5 | 60.0 |
| BMAT (model-related, Liu et al. 2026) | 100.0 | 95.2 | 90.6 | 81.5 | 31.4 | 49.0 | 63.9 | 61.8 | 67.63 | 89.1 | 51.5 |
| Admix | 100.0 | 79.9 | 77.7 | 67.7 | 32.5 | 49.3 | 62.5 | 58.2 | 61.11 | 75.1 | 50.6 |
| **User: latent + OPS** | 93.2 | 58.5 | 71.6 | 60.4 | 49.5 | 39.3 | 47.1 | 50.0 | 53.77 | 63.5 | 46.5 |
| VMI-FGSM | 99.6 | 70.8 | 66.9 | 57.3 | 31.9 | 47.0 | 54.5 | 53.5 | 54.56 | 65.0 | 46.7 |
| DIM | 98.7 | 71.0 | 66.2 | 57.1 | 27.5 | 39.7 | 49.5 | 45.3 | 50.90 | 64.8 | 40.5 |
| LinBP (model-related) | 100.0 | 87.7 | 81.2 | 47.5 | 18.9 | 22.7 | 44.0 | 37.2 | 48.46 | 72.1 | 30.7 |
| SGM (model-related) | 100.0 | 73.2 | 75.7 | 45.9 | 18.9 | 33.5 | 41.1 | 41.9 | 47.17 | 64.9 | 33.9 |
| NAA (adv. objective) | 84.7 | 61.6 | 58.6 | 38.2 | 19.5 | 29.6 | 36.6 | 39.0 | 40.44 | 52.8 | 31.2 |
| FIA (adv. objective) | 98.0 | 71.2 | 65.8 | 40.2 | 12.6 | 19.9 | 33.2 | 33.1 | 39.43 | 59.1 | 24.7 |
| MI-FGSM | 99.9 | 57.9 | 53.4 | 37.4 | 14.5 | 22.5 | 26.2 | 28.1 | 34.29 | 49.6 | 22.8 |

- Other 2024-2026 rows in the same harness (VERBATIM, same column order RN-50…Swin): FAUG (2025) 95.1 69.5 66.4 56.5 26.1 38.9 47.6 45.6; ANA (2025) 78.5 81.2 76.4 60.2 22.3 30.1 41.3 37.9; MFAA (2025) 95.2 86.5 83.5 72.2 24.4 42.9 59.6 56.7; FDAP (2024) 44.9 78.9 70.7 53.6 64.2 48.2 49.7 59.0; QAA (2024) 76.3 90.7 87.7 72.9 18.1 28.0 42.6 39.8; AGS (2024) 74.1 86.5 85.2 82.6 28.2 24.9 45.2 35.7; MetaSSA (2024) 98.2 85.3 74.7 79.0 37.5 46.7 63.6 52.3 — [TransferAttack README](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/README.md)
- Rows that are NOT RN-50-surrogate even though they sit in the same table. The README says "For PNA-PatchOUt, SAPR, TGR, VDC, and LL2S, we adopt ViT as the surrogate model. For Ensemble attacks, we use four CNNs (ResNet-50, VGG-16, MobileNet-V2, Inception-V3)". Examples: LL2S (Liu et al. 2025, ViT surrogate) 76.8 90.1 91.3 79.1 99.3 80.6 84.1 92.7 (Mean-7 88.2 COMPUTED, but the ViT column is white-box); TGR 57.9 80.3 76.1 61.4 99.8 61.3 69.2 75.1; ATT (2024) 61.1 79.7 76.4 63.0 100.0 68.3 75.0 81.6 and FPR (2025) 56.6 83.6 81.4 70.9 99.5 54.6 66.9 71.0 (both have ViT = ~100, which indicates a ViT surrogate); ensemble MBA 99.8 99.9 99.5 96.5 53.7 60.7 87.3 82.1; SVRE 98.8 100.0 100.0 99.6 31.5 49.7 68.1 67.4 (VGG/MN/Inc are white-box in the ensemble) — [TransferAttack README](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/README.md)
- The benchmark lists method years up to 2026 (e.g. "BMAT (Liu et al., 2026)", "LL2S (Liu et al., 2025)", "AWT (Chen et al., 2025)", "FPR (Ren et al., 2025)", "OPS (Guo et al., 2025)"). Some 2024-2025 methods are listed but have no result row (GI-FGSM, FGSRA, GAA, Foolmix, LI-Boost, MUMODIG, SID, AdaMSI-FGM) — [TransferAttack README](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/README.md), method list
- A newer attack not in the README: FRO ("Frontend Response-Oriented Input Transformation", arXiv 2511.17688 v2, Jul 2026, venue not stated). It uses ϵ=16/255, T=10, α=1.6/255, MI-FGSM, with ResNet-18 / RN-101 / DN-121 / Inc-v3 / ViT-B/16 surrogates (no RN-50 surrogate) and compares against SIA, DeCoWA, OPS, CWT and SID. Its RN-18-surrogate row is RN-50 95.6, ResNeXt-50 94.1, DN-121 99.6, Inc-v3 96.3, Inc-v4 96.8, ViT 69.1, PiT 76.4, Visformer 89.9, Swin 90, CaiT 78.9 — [arXiv 2511.17688v2](https://arxiv.org/html/2511.17688v2) (SNIPPET; the summarizer warned that cells may have merged)
- AFA ("Beyond Deceptive Flatness", arXiv 2511.01240, accepted by Pattern Recognition) compares against six baselines on the ImageNet-compatible set. The abstract gives no surrogate/target list or numbers — [arXiv 2511.01240](https://arxiv.org/abs/2511.01240) (not extracted)

### Inferences
- OPS is about 8 points of Mean-7 above every other RN-50-surrogate row. Its lead is largest on ViT (90.6 vs 75.3 for DRA, 68.4 for MEF, 63.2 for L2T). The ViT-4 column is where OPS is uniquely strong.
- The user's attack is close to SOTA on no target. Relative gaps to OPS (COMPUTED): VGG −40.3, MN-v2 −27.0, Inc-v3 −38.3, ViT −41.1, PiT −56.0, Visformer −50.0, Swin −46.3, white-box −6.6. Gaps to BSR/L2T (the strongest non-OPS input-transformation attacks): VGG −38.3/−36.6, ViT −4.8/−13.7, PiT −40.6/−41.3, Swin −34.7/−36.4. The user's ViT-B/16 49.5 is near SIA (50.0) and BSR (54.3). That is the only target where the user's attack is within ~5 points of a top-10 method.
- Anomaly worth checking: in every RN-50 README row VGG-16 ASR ≥ MN-v2 ASR (e.g. OPS 98.8 vs 98.6, MI 57.9 vs 53.4), but the user's row has VGG 58.5 < MN-v2 71.6. White-box RN-50 is also 93.2 vs ≥ 98.7 for almost all pixel attacks. Both point to a preprocessing/weights/quantization mismatch, or a constraint (VAE decoding, soft L-inf) that stops the attack from saturating even the surrogate. This is my inference; I have not checked it in the user's code.

### Gaps
- No 2026 paper found that reports a full RN-50-surrogate row on exactly this 8-model set besides the benchmark itself. FRO (2511.17688) and AFA (2511.01240) use other surrogates or I could not extract their numbers.
- DRA's and AWT's exact surrogate fine-tuning recipes were not checked; they are "model-related" and modify the RN-50 surrogate's weights, so they are not pure input-space attacks.

## Q3. TransferAttack README: ResNet-18 vs ResNet-50 surrogate, and which numbers are comparable

### Takeaway
The current README (and the 2026 benchmark paper arXiv 2602.23117) uses **ResNet-50** as the default surrogate, with targets RN-50 / VGG-16 / MN-v2 / Inc-v3 / ViT / PiT / Visformer / Swin plus 5 defenses. The README does not mention ResNet-18 anywhere. The older ResNet-18 setting (targets RN-18 / RN-101 / ResNeXt-50 / DN-121 / ViT / PiT / Visformer / Swin) survives in the OPS (CVPR 2025) and L2T (CVPR 2024) papers. Only the RN-50 README rows are comparable to the user's RN-50 setting. RN-18-surrogate numbers are systematically lower on ViTs and use different CNN targets.

### Cited Findings
- README (VERBATIM): "We adopt ϵ=16/255 with the number of iterations T=10. The base attack for other types of attack is MI-FGSM. The defaut surrogate model is ResNet-50. For YAILA, we adopt ResNet-50 … For PNA-PatchOUt, SAPR, TGR, VDC, and LL2S, we adopt ViT as the surrogate model. For Ensemble attacks, we use four CNNs (ResNet-50, VGG-16, MobileNet-V2, Inception-V3)". Targeted: "ϵ=16/255, α=2/255 … T=300. The default surrogate model is ResNet-50" — [TransferAttack README](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/README.md)
- Code (VERBATIM): `main.py` default `--model resnet50`, `--eps 16/255`, `--alpha 1.6/255`. In `utils.py`: `cnn_model_paper = ['resnet50','vgg16','mobilenet_v2','inception_v3']`, `vit_model_paper = ['vit_base_patch16_224','pit_b_224','visformer_small','swin_tiny_patch4_window7_224']`; torchvision models loaded with `weights="DEFAULT"` (the `IMAGENET1K_V1` line is commented out); images resized to 224×224; Inception-v3 is fed at Resize = 299 — [main.py](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/main.py), [utils.py](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/transferattack/utils.py)
- ASR definition (VERBATIM code): untargeted `asr = (1 - correct / total) * 100` over all images in the folder. Images the target already misclassifies when clean count as successes. There is no filter for correctly classified images — [main.py](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/main.py), `eval()`
- Benchmark paper: "Recent updates to the torchvision ResNet family incorporate stronger data augmentation and exhibit improved robustness. To ensure reliable evaluation, we recommend using the updated pretrained weights (i.e., setting weights="DEFAULT")"; also recommends saving adversarial examples as PNG/JPG before evaluation — [arXiv 2602.23117 PDF](https://arxiv.org/pdf/2602.23117), Sec. V
- Same RN-18-vs-RN-50 contrast for BSR/L2T: RN-18 setting (OPS Table 1) BSR ViT 41.1 / Swin 75.6, L2T ViT 51.6 / Swin 79.9; RN-50 setting (README) BSR ViT 54.3 / Swin 84.7, L2T ViT 63.2 / Swin 86.4 — [OPS PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf) Table 1; [README](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/README.md)

### Inferences
- The user's 9-model list is the README's 8 models plus RN-152. The ViT/PiT/Visformer/Swin timm names match `vit_base_patch16_224`, `pit_b_224`, `visformer_small` and `swin_tiny_patch4_window7_224`. If the user loads torchvision RN-50/VGG/MN/Inc with V1 weights rather than "DEFAULT", the surrogate and the targets differ from the benchmark's. For RN-50, DEFAULT = IMAGENET1K_V2, a more robust, augmentation-trained network, which per the benchmark changes transfer numbers. This needs checking before claiming a gap.
- The RN-18-era numbers (OPS paper Table 1, L2T paper Tables 2-3, the older README version) should not be put in the user's comparison table except as a "different surrogate" reference.

### Gaps
- I did not retrieve the historical (ResNet-18 era) README version from git history, so I cannot quote the old README's RN-18 rows directly. Only the OPS/L2T paper tables are given here.
- The repo's torchvision version is not pinned in what I read, so which weights "DEFAULT" resolved to for each reported row is not documented (for VGG-16/MN-v2/Inc-v3, DEFAULT is IMAGENET1K_V1 in torchvision; for MobileNet-V2 and ResNet-50 it is IMAGENET1K_V2 — my knowledge, not verified from a source here).

## Q4. Unrestricted / generative / diffusion-latent attacks on this model set

### Takeaway
The only unrestricted/diffusion-style row on exactly this harness is DiffAttack in the TransferAttack README (RN-50 surrogate, Mean-7 45.2, ViT-4 41.6), which the user's attack already beats on every black-box target except PiT (39.3 vs 44.3). The diffusion-attack papers themselves (DiffAttack, TRAIL) use different target lists, report top-1 accuracy or ASR without an L-inf budget, and report FID/SSIM rather than ϵ. TRAIL (2025) reports RN-50-surrogate RN-152 86.7 and Swin-B 67.1, but under an unrestricted budget. A 2026 preprint "Latent Transfer Attack (LTA)" (arXiv 2603.06311) optimizes in the SD-VAE latent with a soft L-inf budget. It appears to be the method this repository implements, so it is not an independent SOTA reference.

### Cited Findings
- TransferAttack generation-based DiffAttack row (VERBATIM, "generated on RN50" harness): RN-50 92.3, VGG-16 51.3, MN-v2 51.3, Inc-v3 47.1, ViT 30.7, PiT 44.3, Visformer 44.5, Swin 47.1 | AT 45.7 HGD 39.0 RS 39.7 NRP 59.2 DiffPure 34.3 — [README](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/README.md). Other generator rows (LTP Mean-7 87.5, CDTP 76.7, DSVA 68.9, …) and their checkpoint-provenance caveats are in the earlier notes file (`Generative transfer attack SOTA/benchmarks_and_protocols.md`).
- DiffAttack original paper (arXiv 2305.08192, later IEEE TPAMI per search results): ImageNet-compatible 1,000 images resized 299→224, Res-50 surrogate, metric **top-1 accuracy (lower = stronger)** plus FID. Table 1 Res-50 rows, columns Res-50 / VGG-19 / Mob-v2 / Inc-v3 / ConvNeXt / ViT-B / Swin-B / DeiT-B / DeiT-S / Mix-B / Mix-L / AVG(w/o self) / FID: Clean 92.7 88.7 86.9 80.5 97.0 93.7 95.9 94.5 94.0 82.5 76.5 | 89.4 | 57.8; MI-FGSM 0 19.9 20.2 28.9 57.8 67.3 67.0 72.4 67.0 52.2 45.4 | 49.8 | 81.2; DI-FGSM 0 21.2 20.5 34.5 71.6 82.0 75.3 80.5 76.0 61.3 56.8 | 58.0 | 85.3; S2I-FGSM 0 9.2 6.6 18.6 44.1 63.9 52.0 65.9 59.0 45.6 44.3 | 40.9 | 79.8; NCF 11.3 30.5 30.3 52.6 78.3 65.7 76.8 75.1 67.0 53.7 47.6 | 57.8 | 70.9; DiffAttack 3.7 24.4 22.9 31.0 41.0 48.8 43.8 49.5 45.0 42.9 42.2 | 39.2 | 62.6 — [arXiv 2305.08192v2](https://arxiv.org/html/2305.08192v2) (SNIPPET-level: summarizer extraction; the pixel baselines' ϵ was not confirmed in the extract)
- TRAIL (arXiv 2505.16166, May 2025, no venue listed): unrestricted (no norm bound), Stable Diffusion v2.0 with test-time U-Net fine-tuning (N=100 iters, T=80 steps, t*=8), 1,000 ImageNet-compatible images at 299; SSIM only in an ablation, no FID/LPIPS. Table 1 RN-50 surrogate rows (ASR %), columns Mn-v2 / Inc-v3 / RN-50* / Den-161 / RN-152 / EF-b7 / ViT-b-32 / Swin-B / Transfer Avg: DiffAttack 77.0 70.6 96.6* 78.9 80.7 63.4 44.9 55.6 | 67.3; ACA 71.3 68.9 90.0* 62.0 65.3 62.3 59.3 53.8 | 63.3; NCF 70.4 48.7 90.3* 48.2 59.7 39.9 50.3 25.0 | 48.9; TRAIL 87.3 78.0 99.0* 85.7 86.7 72.4 48.4 67.1 | 75.1 — [arXiv 2505.16166v1](https://arxiv.org/html/2505.16166v1) (SNIPPET-level)
- LTA (arXiv 2603.06311, 6 Mar 2026, arXiv only): "optimizes adversarial perturbations in the latent space of a pretrained Stable Diffusion VAE … softly enforcing a pixel-space L∞ budget after decoding … Expectation Over Transformations with randomized resizing, interpolation, and cropping, plus periodic latent Gaussian smoothing"; the abstract has no numbers — [arXiv 2603.06311](https://arxiv.org/abs/2603.06311)

### Inferences
- DiffAttack's own paper and TRAIL report much higher ASR for DiffAttack (e.g. TRAIL's RN-50→Mn-v2 77.0) than the TransferAttack harness does (MN-v2 51.3). The likely reasons are different target weights/resolution (TRAIL uses 299 inputs, ViT-b-32 and Swin-B rather than ViT-B/16 and Swin-T), different DiffAttack hyperparameters, and PNG saving. Diffusion-attack numbers from their own papers are not comparable to the README harness.
- Within the README harness, the user's latent attack (Mean-7 53.8) beats DiffAttack (45.2) and FAP (40.8), but is below LTP (87.5), CDTP (76.7) and DSVA (68.9). It is well below every top-10 pixel-space method.
- Fair framing for a latent-space attack: report (i) the strict L-inf 16/255 ASR on the README harness, alongside OPS/BSR/L2T, (ii) the actual L-inf/L2 of the decoded perturbation when the budget is soft, and (iii) FID/LPIPS. DiffAttack and TRAIL report quality, not ϵ, so they can only be compared on quality-matched axes.

### Gaps
- No paper found that reports an RN-152 target, the full ViT-B/16 / PiT-B / Visformer-small / Swin-T set, *and* an unrestricted or latent attack together.
- LTA's own result table was not read (it appears to be the user's own work; numbers would just be the user's).
- ACA (content-based unrestricted attack, NeurIPS 2023), AdvDiff, SD-NAE and other diffusion attacks: protocols and numbers on this model set not retrieved in this session.

## Q5. Setting differences that break comparability

### Takeaway
To compare with the README rows the user must match: RN-50 with torchvision weights="DEFAULT" (V2), the same 4 timm ViTs, 1,000 ImageNet-compatible images resized to 224 (Inc-v3 at 299), strict L-inf 16/255 on the saved PNG, T=10 MI-FGSM-style budget (or a disclosed larger gradient budget), and ASR over all 1,000 images. RN-152 is not in the harness, so the user's RN-152 number has no published counterpart.

### Cited Findings
- Harness parameters: ϵ=16/255, α=1.6/255, T=10 untargeted, T=300 targeted, MI-FGSM backbone, 1,000 images 299×299 resized to 224×224, ASR = misclassification rate (Eq. 2) — [arXiv 2602.23117 PDF](https://arxiv.org/pdf/2602.23117), Sec. II-C
- Weights: torchvision DEFAULT recommended because newer ResNet weights "incorporate stronger data augmentation and exhibit improved robustness" — [arXiv 2602.23117 PDF](https://arxiv.org/pdf/2602.23117), Sec. V; code uses `weights="DEFAULT"` — [utils.py](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/transferattack/utils.py)
- Saving: recommends PNG/JPG before evaluating (float examples overstate ASR) — [arXiv 2602.23117 PDF](https://arxiv.org/pdf/2602.23117), Sec. V
- Compute: the benchmark notes "Many recent attacks improve transferability by evaluating gradients over multiple augmented or replicated samples … at the expense of increased computational cost" and recommends reporting it — [arXiv 2602.23117 PDF](https://arxiv.org/pdf/2602.23117), Sec. V. The OPS default in the harness is 30×30 samples, 901 gradients per iteration — [ops.py](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/transferattack/input_transformation/ops.py). The OPS paper's own table shows ViT ASR going 58.7 → 71.2 → 76.3 as (N_p, N_e) goes 5 → 10 → 30 (RN-18 surrogate) — [OPS PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf), Table 1
- Different-protocol sources: OPS paper / L2T paper use an RN-18 surrogate with different CNN targets; BSR's original paper uses Inc-v3-family TF models; DiffAttack reports top-1 accuracy on VGG-19/ConvNeXt/ViT-B/Swin-B/DeiT/Mixer; TRAIL reports unrestricted ASR on ViT-b-32/Swin-B with 299 inputs — sources as cited in Q1 and Q4.

### Inferences
- Comparability ratings for the user's table:
  - A (directly comparable): README/benchmark RN-50 rows for VGG-16, MN-v2, Inc-v3, ViT, PiT, Visformer and Swin, provided the user uses DEFAULT weights, PNG saving, a hard L-inf of 16/255, and ASR over all images.
  - B: the same rows if the user's perturbation budget is soft (L-inf exceeded on some pixels), clipped after decoding, or uses more than ~10×(per-iteration samples) gradients.
  - C: RN-18-surrogate rows from the OPS/L2T papers.
  - D: DiffAttack/TRAIL own-paper rows.
- RN-152 target: no published RN-50→RN-152 number on this harness. The closest is TRAIL's unrestricted RN-50→RN-152 (DiffAttack 80.7, TRAIL 86.7), which is not comparable. For RN-152 the user should run OPS/BSR/L2T themselves with the TransferAttack code (I am not aware of a published row).
- White-box 93.2 (vs 99.8 for OPS and ≥ 97.5 for most pixel attacks) indicates the latent attack does not reach the full 16/255 L-inf capacity, or that evaluation differs (e.g. ASR restricted to correctly classified images, different RN-50 weights). Fixing this is likely the first step before attributing the gap to transferability.

### Gaps
- Whether the published README numbers were produced with float or PNG adversarial examples for every row is not stated per row. The benchmark recommends PNG and `main.py` saves images, so PNG is likely.
- Run-to-run variance (random transforms in OPS/BSR/L2T) is not reported. The binomial s.e. at n = 1,000 and p ≈ 0.5 is about ±1.6 points (my arithmetic), so differences of 1-3 points between top methods are within noise.
