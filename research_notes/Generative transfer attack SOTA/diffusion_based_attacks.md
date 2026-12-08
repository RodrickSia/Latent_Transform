# Diffusion / latent-diffusion adversarial attacks for black-box transfer (ImageNet-1k, ResNet surrogate), state as of Nov 2026

Provenance convention: [TABLE] = number read by me from the actual paper text (PDF via pdftotext or full HTML). [SNIPPET] = only in a search-result snippet or a fetch-tool summary, not checked in a table. I did NOT read arxiv.org/abs/2603.06311 (a search result listed it; ignored).

Local copies of the PDFs I parsed were in a scratch dir; URLs below are the arXiv PDFs.

## 1. Which methods belong to the family (venue, mechanism, budget, runtime)

### Takeaway
The family splits into (a) unrestricted, semantic-change attacks that optimise the SD latent/text/U-Net and enforce no norm (DiffAttack, ACA, NatADiff, TRAIL, VENOM, DiffAdvMAP, IDATA), and (b) norm-bounded or perturbation-minimising ones that use the diffusion process as a vehicle (Diff-PGD with eps=16/255, AdvAD with xi=8/255 and tiny l2). Per-image cost is 7-125 s on a single GPU versus under 1 s for MI-FGSM. DeDiAttack could not be found anywhere (see Gaps).

### Cited Findings
- **DiffAttack** (Chen et al., arXiv 2305.08192; the TransferAttack repo cites it as IEEE 2024, likely TPAMI). Mechanism: Stable Diffusion, DDIM inversion of the clean image (5 inversion steps of a 20-step sampler), then AdamW optimisation (lr 1e-2, 30 iters) of the latent x_t with loss = attack loss + cross-attention "transfer" loss (to divert attention, an implicit CLIP-like ensemble) + self-attention structure loss; weights 10 / 10000 / 100; guidance 0 in inversion, 2.5 in denoising. No norm budget (unrestricted); imperceptibility via structure loss and FID/LPIPS. Runtime 29.9 s/image, 14083 MB on RTX 3090 (vs MI-FGSM 0.2 s, 302 MB, BIA generator 0.01 s) [TABLE: App. M, Table 16] — [PDF](https://arxiv.org/pdf/2305.08192). NatADiff measured 14.2 s/sample for DiffAttack [TABLE 11] — [PDF](https://arxiv.org/pdf/2505.20934).
- **ACA / Content-based Unrestricted Adversarial Attack** (Chen, Li et al., arXiv 2305.10665, 2023; venue not confirmed in my sources, I believe NeurIPS 2023 but did not verify). Mechanism: SD v1.4, Image Latent Mapping (null-text/DDIM-style) then Adversarial Latent Optimisation along the natural-image manifold with momentum, prompts from BLIP-2, DDIM 50 steps, 10 mapping + 10 attack iterations. Unrestricted. Runtime 60.0 + 65.33 = 125.33 s per image on A100 vs NCF 10.45 s [TABLE 4] — [PDF](https://arxiv.org/pdf/2305.10665). NatADiff measured 96.8 s [TABLE 11].
- **Diff-PGD** (arXiv 2305.16494, NeurIPS 2023 per my recollection, not verified in the PDF). Mechanism: PGD whose gradient is taken through a DDIM-purification/denoise step (SDEdit-style) so the perturbation lies on the image manifold. Budget enforced: eps=16/255, eta=2/255, n=10 iterations, ImageNet val (250 images for some plots). About 7 s/sample on RTX A6000 (n=10, Ks=2); accelerated "v2" about 4 s; v2 ResNet-50 success rate 99.6% at 16/255 and 98.8% at 8/255 (white-box) [TABLE: App. D, Table 4] — [PDF](https://arxiv.org/pdf/2305.16494). I did not extract a black-box transfer table from it; its focus is stealthiness and anti-purification (ResNet-50 attacks vs purifiers, Table 2).
- **AdvAD** (Li et al., NeurIPS 2024, vol. 37 pp. 52323-52353; arXiv 2503.09124). "Non-parametric diffusion": no extra network, the attacked model's gradient is injected as guidance at each of T steps (Attacked Model Guidance), with a pixel-level constraint (PC) that keeps the running perturbation inside an l-inf ball xi (8/255 default, T=1000). Imperceptibility-first (restricted but tiny perturbation), not a transfer method; authors admit transfer is weaker than attacks designed for it [TABLE text, Sec. limitation] — [PDF](https://arxiv.org/pdf/2503.09124), [NeurIPS page](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5de11e930c1bbfda5d4fc9d2b0924032-Abstract.html). Runtime is reported in the paper (RTX 3090) as slower than AdvDrop/SSAH but faster than the diffusion unrestricted attacks [SNIPPET, summary only; no seconds extracted].
- **AdvDiffuser** (Chen et al., ICCV 2023): perturbs predicted images to push latents toward the classifier's adversarial region; evaluated on CIFAR-10, CelebA, ImageNet, aimed at robust models — [ICCV paper](https://openaccess.thecvf.com/content/ICCV2023/html/Chen_AdvDiffuser_Natural_Adversarial_Example_Synthesis_with_Diffusion_Models_ICCV_2023_paper.html) [SNIPPET]. No transfer table obtained.
- **AdvDiff** (Dai et al., ECCV 2024, arXiv 2307.12499): adversarial guidance during conditional diffusion sampling (generates fresh images; basis of "AdvClass" baseline in NatADiff) — [arXiv](https://arxiv.org/pdf/2307.12499) [SNIPPET]. Runtime 13.5 s/sample [TABLE 11 of NatADiff].
- **DiffAdvMAP** (Pan, Chen, Zhang, ICML 2025): Bayesian posterior sampling, combining diffusion prior + adversarial constraint + reconstruction constraint; unrestricted — [PMLR](https://proceedings.mlr.press/v267/pan25b.html) [SNIPPET]. Its transfer numbers appear in IDATA Table 1 (below).
- **VENOM** (Kuurila-Zhang, Chen, Zhao, arXiv 2501.07922, Jan 2025): text-driven, fuses content generation and adversarial synthesis in one reverse process, adaptive adversarial guidance with momentum; generates from noise — [arXiv](https://arxiv.org/pdf/2501.07922) [SNIPPET].
- **NatADiff** (Collins, Vice et al., ICLR 2026; arXiv 2505.20934): guides diffusion toward the decision boundary between true and adversarial class ("adversarial boundary guidance"); fully unrestricted, can synthesise new images. Runtime 103.1 s/sample [TABLE 11] — [PDF](https://arxiv.org/pdf/2505.20934).
- **TRAIL** (Xue et al., arXiv 2505.16166, May 2025): test-time adaptation of the SD v2.0 U-Net weights (100 iterations, lr 1e-5, T=80, t*=8) with adversarial + perceptual losses, then noise-injection/denoise generation; no norm budget; no runtime reported — [HTML](https://arxiv.org/html/2505.16166) [read via fetch summary of Table 1; I could not parse the PDF table myself].
- **IDATA** (Pan, Huang, Liu, Chen, Liu, Zhao; ACM MM '26, Rio, Nov 10-14 2026; arXiv 2608.08734, 9 Aug 2026): Invertible Diffusion Module (reconstruct intermediate states on demand, constant memory instead of storing the denoising chain: peak GPU 37.9 GB to 13.1 GB) + Low-Frequency Constraint Module (Haar DWT on the latents at step tau=20, perturb only the low-frequency band). SD v2.0, DDIM T=50, tau=20, 20 iterations, step 0.01, momentum 1, lambda 2; unrestricted (LPIPS kept below 0.14 empirically, not a norm). Runtime not reported in the text I read — [PDF](https://arxiv.org/pdf/2608.08734) [TABLE/text].
- **JAD** (Li, Wang et al., "Latent Danger Zone", arXiv 2509.19044, accepted IEEE TDSC 2026 per a university record): trained latent-diffusion generator guided by CNN+ViT attention distillation; **L-inf eps=16/255 enforced**; but evaluated as a query-based black-box attack (up to 1000 queries, ~1-3 queries on average), mini-ImageNet 224x224, VGG-16/ViT-base shadow models, not a pure zero-query transfer protocol, so not comparable with the tables below — [PDF](https://arxiv.org/pdf/2509.19044) [TABLE III there: ResNet-50 untargeted ASR 100.00% at 3.29 avg queries].
- ScoreAdv (arXiv 2507.06078) was surfaced by search as a newer diffusion attack on ImageNet/CelebA claiming gains over prior diffusion attacks; I did not read it — [arXiv](https://web3.arxiv.org/pdf/2507.06078) [SNIPPET only].
- Name-clash warning: arXiv 2607.28936 "DiffAttack: Evasion Attacks Against Face Recognition via Latent Diffusion Models" and 2311.16124 "DiffAttack: Evasion Attacks Against Diffusion-Based Adversarial Purification" are unrelated to 2305.08192.

### Inferences
- Only Diff-PGD (16/255) and AdvAD (8/255, tiny actual perturbation) enforce an L-inf budget on ImageNet classification; all the semantic latent-diffusion methods (DiffAttack, ACA, TRAIL, IDATA, DiffAdvMAP, NatADiff) are unrestricted, so "same budget" comparisons with MI-FGSM are not strictly apples-to-apples.
- Runtime ordering from the sources: Diff-PGD about 4-7 s < DiffAttack 14-30 s (depending on paper/GPU) < NatADiff about 103 s < ACA 97-125 s. IDATA's contribution is memory, not time.

### Gaps
- DeDiAttack (Sensors 2026): three separate searches found no paper by that name. I could not verify its existence, mechanism or numbers. Also the user-provided "AdvAD (NeurIPS 2024)" is verified; "IDATA arXiv 2608.08734" is verified (ACM MM 2026).
- AdvAD runtime in seconds, Diff-PGD black-box transfer numbers, VENOM / DiffAdvMAP / AdvDiffuser own-paper tables: not extracted.

## 2. Reported transfer numbers (ResNet-50 surrogate) and image-quality metrics

### Takeaway
Three different protocols exist and numbers are not interchangeable: (i) the DiffAttack/IDATA protocol (ImageNet-Compatible 1000 images resized 224x224, 11 targets, FID vs ImageNet val); (ii) ACA/TRAIL protocol (ImageNet-Compatible, SD-friendly resolution, 10 targets); (iii) NatADiff (ImageNet, includes adversarially-trained and ViT-H targets, fully generative). Under protocol (i) with ResNet-50 surrogate, IDATA (avg 62.7% ASR over 10 targets, FID 59.8, LPIPS 0.133) is best among diffusion methods, with DiffAdvMAP and DiffAttack tied at 60.9 and ACA 60.5. The differences between top methods are 1-2 points, i.e. within what could be run-to-run variation (no confidence intervals reported).

### Cited Findings

**A. DiffAttack protocol: DiffAttack's own Table 1, ResNet-50 surrogate (values are target-model top-1 ACCURACY %, lower = stronger attack; ASR = 100 - acc)** [TABLE] — [PDF](https://arxiv.org/pdf/2305.08192)

| Attack | Res-50 | VGG-19 | Mob-v2 | Inc-v3 | ConvNeXt | ViT-B | Swin-B | DeiT-B | DeiT-S | Mix-B | Mix-L | AVG(w/o self) | FID |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Clean | 92.7 | 88.7 | 86.9 | 80.5 | 97.0 | 93.7 | 95.9 | 94.5 | 94.0 | 82.5 | 76.5 | 89.4 | 57.8 |
| MI-FGSM | 0 | 19.9 | 20.2 | 28.9 | 57.8 | 67.3 | 67.0 | 72.4 | 67.0 | 52.2 | 45.4 | 49.8 | 81.2 |
| DI-FGSM | 0 | 21.2 | 20.5 | 34.5 | 71.6 | 82.0 | 75.3 | 80.5 | 76.0 | 61.3 | 56.8 | 58.0 | 85.3 |
| TI-FGSM | 0 | 42.4 | 37.1 | 46.0 | 83.6 | 81.6 | 83.7 | 84.5 | 79.0 | 66.0 | 61.7 | 66.6 | 66.0 |
| PI-FGSM | 0 | 14.1 | 15.0 | 24.0 | 72.5 | 65.3 | 77.5 | 76.7 | 65.0 | 50.5 | 43.8 | 50.5 | 97.9 |
| S2I-FGSM | 0 | 9.2 | 6.6 | 18.6 | 44.1 | 63.9 | 52.0 | 65.9 | 59.0 | 45.6 | 44.3 | 40.9 | 79.8 |
| PerC-AL | 6.5 | 83.1 | 80.2 | 76.4 | 96.0 | 93.9 | 94.8 | 94.4 | 93.0 | 81.6 | 75.1 | 86.8 | 58.2 |
| NCF | 11.3 | 30.5 | 30.3 | 52.6 | 78.3 | 65.7 | 76.8 | 75.1 | 67.0 | 53.7 | 47.6 | 57.8 | 70.9 |
| DiffAttack | 3.7 | 24.4 | 22.9 | 31.0 | 41.0 | 48.8 | 43.8 | 49.5 | 45.0 | 42.9 | 42.2 | 39.2 | 62.6 |

Protocol: ImageNet-Compatible dev set (1000 images, 299x299 originally) resized to 224x224; the I-FGSM family is L-inf with 10 steps, max perturbation 16 (of 255), step 1.6; MI decay 1.0, DI p 0.5, TI kernel 7, PI amplification 10; PerC-AL 1000 iters; DiffAttack uses 20 DDIM steps, 5 inversions [TABLE: Sec. 4.1, App. F]. LPIPS (ResNet-50 surrogate): PI-FGSM 0.356, S2I-FGSM 0.157, NCF 0.383, DiffAttack 0.137 [TABLE 10]; Table 12 gives DiffAttack ResNet-50 surrogate LPIPS 0.137, FID 62.6. Note: DiffAttack beats pixel attacks on average, but loses to MI/PI-FGSM on Inc-v3 and loses at some single targets with ResNet-50 as surrogate (e.g. VGG-19: S2I 9.2 vs DiffAttack 24.4 accuracy). The DiffAttack row's white-box accuracy is 3.7% (96.3% ASR), not 0.

**B. IDATA's Table 1 (ASR %, higher = stronger), ResNet-50 surrogate; same protocol (ImageNet-Compatible, 224x224); baselines ran "official or default" settings** [TABLE] — [PDF](https://arxiv.org/pdf/2608.08734)

| Attack | Res-50 (white) | VGG-19 | Mob-v2 | Inc-v3 | ConvNeXt | ViT-B | Swin-B | DeiT-B | DeiT-S | Mix-B | Mix-L | AVG(w/o self) | FID | LPIPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Clean (error) | 7.3 | 11.3 | 13.1 | 19.5 | 3 | 6.3 | 4.1 | 5.5 | 6 | 17.5 | 23.5 | 10.6 | 57.8 | - |
| DI-FGSM | 100 | 75.8 | 75.5 | 65.5 | 26.4 | 18.4 | 17.7 | 19.5 | 24.0 | 38.7 | 43.2 | 40.5 | 85.3 | 0.143 |
| PI-FGSM | 100 | 75.9 | 75.0 | 76.0 | 27.5 | 34.7 | 22.5 | 34.3 | 35.0 | 49.7 | 56.2 | 48.7 | 97.9 | 0.136 |
| ReColorAdv | 99.2 | 57.6 | 63.8 | 47.9 | 28.6 | 31.7 | 28.1 | 26.8 | 32.3 | 36.5 | 40.8 | 39.4 | 63.4 | 0.154 |
| cAdv | 97.6 | 48.2 | 57.5 | 46.8 | 21.0 | 36.9 | 24.7 | 31.7 | 37.7 | 48.3 | 56.0 | 40.9 | 65.7 | 0.156 |
| VENOM | 100 | 42.6 | 43.3 | 35.9 | 68.8 | 68.5 | 62.3 | 67.8 | 66.0 | 55.1 | 45.8 | 55.6 | 80.2 | 0.169 |
| ACA | 88.0 | 67.7 | 71.5 | 69.4 | 53.0 | 57.0 | 54.9 | 54.8 | 55.1 | 60.4 | 60.8 | 60.5 | 76.6 | 0.378 |
| DiffAttack | 96.8 | 75.6 | 77.1 | 69.0 | 59.0 | 51.2 | 56.2 | 50.5 | 55.0 | 57.1 | 57.8 | 60.9 | 62.6 | 0.137 |
| DiffAdvMAP | 100 | 77.7 | 82.7 | 67.1 | 62.1 | 48.6 | 57.9 | 49.1 | 53.4 | 54.4 | 55.5 | 60.9 | 60.2 | 0.136 |
| **IDATA** | 97.7 | 78.8 | 80.6 | 71.3 | 62.2 | 53.7 | 59.3 | 50.9 | 56.0 | 55.9 | 58.4 | **62.7** | **59.8** | **0.133** |

Other IDATA surrogates (AVG w/o self / FID / LPIPS) [TABLE]: Inc-v3: DiffAttack 39.3 / 62.3 / 0.130, DiffAdvMAP 42.1 / 63.2 / 0.137, ACA 41.8, VENOM 41.9, IDATA 43.0 / 61.8 / 0.129. Swin-B: DiffAttack 61.2, DiffAdvMAP 62.2, ACA 64.2, PI-FGSM 55.1, IDATA 65.0 / 63.8 / 0.128. Mix-B: DiffAttack 53.1, DiffAdvMAP 50.7, ACA 55.2, VENOM 52.1, IDATA 56.6 / 64.3 / 0.138. Note on ACA: ACA's LPIPS is 0.378-0.390 (worst) in every surrogate; it and VENOM "occasionally yield competitive scores ... but severely compromise visual quality" (authors' words). Note on internal consistency: IDATA's DiffAttack row equals 100 minus DiffAttack's own Table 1 accuracy (e.g. VGG-19 75.6 = 100-24.4), confirming IDATA copied/re-derived the DiffAttack numbers; the DI/PI-FGSM rows' FID (85.3/97.9) also equal DiffAttack's table, so the pixel baselines probably also come from the same runs. IDATA's own table caption says "top-1 accuracy" but values are ASR (caption error). IDATA also states it beats DiffAttack and DiffAdvMAP by 3.5% and 5.9% on the Mix-B surrogate [TABLE text]. Defences (Table 2, ASR, from Mix-B?/ResNet surrogate not stated clearly): IDATA AVG 62.78 over Adv-Inc-v3/Inc-v3ens3/Inc-v3ens4/IncRes-v2ens vs DiffAttack 47.50, DiffAdvMAP 42.08, ACA 60.95, VENOM 57.80 [TABLE; surrogate for Table 2 is ambiguous in my read, probably the Mix-B surrogate because the "mixer-bnormal" column is the white-box entry]. Under DiffPure ASR drops: IDATA -6.8, DiffAttack -13.9, DiffAdvMAP -12.4 [TABLE]. IDATA ablation: LFCM lowers LPIPS 0.162 to 0.143; full model LPIPS 0.138, AVG 65.0 [fetch summary].

**C. ACA's own Table 1, ResNet-50 surrogate (ASR %, ImageNet-Compatible 1000 images; targets MN-v2, Inc-v3, RN-50*, Dense-161, RN-152, EF-b7, MobViT-s, ViT-B, Swin-B, PVT-v2)** [TABLE] — [PDF](https://arxiv.org/pdf/2305.10665)

| Attack | MN-v2 | Inc-v3 | RN-50* | Dense-161 | RN-152 | EF-b7 | MobViT-s | ViT-B | Swin-B | PVT-v2 | Avg ASR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SAE | 63.2 | 25.9 | 88.0* | 41.9 | 46.5 | 28.8 | 45.9 | 35.3 | 20.3 | 19.6 | 36.38 |
| cAdv | 44.2 | 25.3 | 97.2* | 36.8 | 37.0 | 34.9 | 40.1 | 30.6 | 19.3 | 20.2 | 32.04 |
| NCF | 71.2 | 33.6 | 91.4* | 48.5 | 60.5 | 32.4 | 52.6 | 36.8 | 19.8 | 21.7 | 41.90 |
| ACA | 69.3 | 61.6 | 88.3* | 61.9 | 61.7 | 60.3 | 62.6 | 52.9 | 51.9 | 53.2 | 59.49 |

Image quality (NIMA-AVA / HyperIQA / MUSIQ-AVA / MUSIQ-KonIQ / TReS): clean 5.15/0.667/4.07/52.66/82.01; ACA 5.54/0.691/4.37/56.08/85.11 (best), NCF 4.96/0.634/3.87/50.33/74.10 [TABLE 3]. Settings: SD v1.4, DDIM 50 steps, A100.

**D. TRAIL's Table 1, ResNet-50 surrogate (ASR %, ImageNet-Compatible 1000 images at 299; targets include DenseNet-161, RN-152, EfficientNet-B7, ViT-B-32, Swin-B)** [read via fetch summary of the HTML table; the PDF text did not expose it] — [HTML](https://arxiv.org/html/2505.16166)

| Method | Mn-v2 | Inc-v3 | RN-50* | Den-161 | RN-152 | EF-b7 | ViT-b-32 | Swin-B | Transfer Avg |
|---|---|---|---|---|---|---|---|---|---|
| NCF | 70.4 | 48.7 | 90.3* | 48.2 | 59.7 | 39.9 | 50.3 | 25.0 | 48.9 |
| ACA | 71.3 | 68.9 | 90.0* | 62.0 | 65.3 | 62.3 | 59.3 | 53.8 | 63.3 |
| DiffAttack | 77.0 | 70.6 | 96.6* | 78.9 | 80.7 | 63.4 | 44.9 | 55.6 | 67.3 |
| TRAIL | 87.3 | 78.0 | 99.0* | 85.7 | 86.7 | 72.4 | 48.4 | 67.1 | 75.1 |

TRAIL is weakest on ViT-B-32 (48.4 vs ACA 59.3). Its numbers use a different target set from IDATA, so they cannot be placed in the same table. Caveat: TRAIL (May 2025) is not compared in IDATA's table, and IDATA is not compared in TRAIL, so no paper in my set compares IDATA vs TRAIL. TRAIL's DiffAttack average (67.3) differs from IDATA's DiffAttack average (60.9) because targets differ.

**E. NatADiff's Table 1, ResNet-50 surrogate (ASR %, ICLR 2026; targets RN-50, Inc-v3, RN-152, AdvRes, AdvInc, ViT-H, Max-ViT, Swin-B, DeiT; includes adversarially trained targets and ViT-H)** [TABLE] — [PDF](https://arxiv.org/pdf/2505.20934)

| Attack | RN-50* | Inc-v3 | RN-152 | AdvRes | AdvInc | ViT-H | Max-ViT | Swin-B | DeiT | Avg ASR | IS | FID-Val | FID-A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Clean | 5.3 | 7.6 | 2.9 | 3.0 | 5.8 | 10.9 | 3.8 | 4.5 | 7.4 | 5.7 | 55.0 | 58.0 | 94.7 |
| PGD | 99.4 | 11.8 | 5.2 | 4.9 | 8.1 | 10.5 | 4.4 | 5.5 | 8.2 | 17.6 | - | - | - |
| AutoAttack | 100 | 13.3 | 10.0 | 3.9 | 8.8 | 10.5 | 5.4 | 5.6 | 8.0 | 18.4 | - | - | - |
| NCF | 74.8 | 33.4 | 37.3 | 28.2 | 31.2 | 17.2 | 24.0 | 31.7 | 37.2 | 35.0 | 30.4 | 69.7 | 85.5 |
| DiffAttack | 92.5 | 47.1 | 52.5 | 35.3 | 43.3 | 28.4 | 44.6 | 42.4 | 38.9 | 47.2 | 26.8 | 64.1 | 76.8 |
| ACA | 78.8 | 53.3 | 52.7 | 49.8 | 53.1 | 41.8 | 46.4 | 49.3 | 50.6 | 52.9 | 23.9 | 65.0 | 77.9 |
| AdvClass (untargeted, "U") | 99.9 | 42.5 | 44.3 | 38.7 | 41.1 | 29.7 | 37.6 | 38.4 | 39.1 | 45.7 | 38.5 | 50.2 | 92.7 |
| NatADiff-T | 96.9 | 60.1 | 56.5 | 55.3 | 58.9 | 36.8 | 45.3 | 49.0 | 52.3 | 56.8 | 26.0 | 66.5 | 77.3 |
| **NatADiff-U** | 99.3 | 68.3 | 72.1 | 65.3 | 66.8 | 45.3 | 64.1 | 65.2 | 67.0 | 68.2 | 43.2 | 51.4 | 95.9 |

NatADiff-U has the highest ASR but its FID-A (95.9) is the highest in the group, i.e. the output stays far from the source and approaches ImageNet-A-like natural-adversarial content; PGD/AA transfer to only 17.6/18.4% avg here. NatADiff's constrained PGD uses a far weaker setting than the TransferAttack/MI-FGSM runs (no momentum/input diversity, and budget not shown in my excerpt) so it is not a good measure of L-inf transfer.

**F. AdvAD (restricted imperceptible attack, ResNet-50 white-box surrogate, ImageNet-Compatible 1000 images at 224x224)** [TABLE 4] — [PDF](https://arxiv.org/pdf/2503.09124). Columns: ASR on Res-50* (white-box), Mob-V2, Inc-V3, VGG-19, then l2, PSNR, SSIM, FID, LPIPS.

| Attack | Res-50* | Mob-V2 | Inc-V3 | VGG-19 | l2 | PSNR | SSIM | FID | LPIPS |
|---|---|---|---|---|---|---|---|---|---|
| SSAH | 99.7 | 15.5 | 20.4 | 12.7 | 2.65 | 43.73 | 0.9911 | 4.48 | 0.0021 |
| AdvAD (T=1000) | 99.7 | 18.3 | 22.6 | 15.1 | 1.06 | 51.84 | 0.9980 | 2.42 | 0.0005 |
| AdvDrop | 96.8 | 17.3 | 23.1 | 15.8 | 3.17 | 41.91 | 0.9872 | 5.57 | 0.0061 |
| PerC-AL | 98.8 | 22.4 | 23.8 | 17.4 | 2.05 | 46.35 | 0.9894 | 8.62 | 0.0029 |
| AdvAD (T=100) | 100.0 | 23.5 | 24.9 | 19.9 | 1.97 | 46.04 | 0.9912 | 7.15 | 0.0026 |
| PGD | 98.6 | 41.4 | 36.7 | 36.0 | 8.17 | 33.53 | 0.8830 | 35.25 | 0.0517 |
| AdvAD (T=10) | 100.0 | 44.3 | 37.6 | 42.9 | 7.21 | 34.63 | 0.9015 | 30.84 | 0.0547 |

AdvAD's transfer ASR is only 15-44%, far below the diffusion unrestricted attacks (60%+ average). Abstract averages across the 4 white-box models: ~99.9% ASR, l2 1.34, PSNR 49.74, SSIM 0.9971 [SNIPPET/abstract]. Important: AdvAD-T=1000 uses a PSNR of ~52 dB with the xi=8/255 projection, so it is "imperceptible" by classical pixel metrics (PSNR/SSIM/l2) whereas the semantic methods have PSNR typically about 20-30 dB (their FID/LPIPS is the metric used; PSNR/SSIM tables for DiffAttack/IDATA were not given in the papers I read, so I have no PSNR/SSIM for them — a Gap).

**G. Generative-network attacks versus DiffAttack (DiffAttack paper, App. J, Table 12; ResNet-50-trained generators, max perturbation 10 for the GAN attacks, "we also tried 16, but it will massively distort the image and lead to quite high FID")** [TABLE] — [PDF](https://arxiv.org/pdf/2305.08192). Top-1 accuracy % (lower is better), crafted on Res-50:

| Attack | Res-50 | VGG-19 | Mob-v2 | Inc-v3 | ConvNeXt | ViT-B | Swin-B | DeiT-B | DeiT-S | Mix-B | Mix-L | AVG(w/o self) | FID | LPIPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GAP (universal) | 35.6 | 34.0 | 34.3 | 55.3 | 88.8 | 87.0 | 91.9 | 91.4 | 85.8 | 64.7 | 57.4 | 69.1 | 89.7 | 0.248 |
| GAP (image dep.) | 42.9 | 21.7 | 25.4 | 55.6 | 87.1 | 88.5 | 89.5 | 88.1 | 84.4 | 62.3 | 55.8 | 65.8 | 102.6 | 0.147 |
| TSAA (dense) | 15.4 | 16.4 | 22.2 | 52.0 | 74.3 | 87.4 | 89.2 | 90.4 | 86.3 | 66.6 | 61.8 | 64.7 | 105.6 | 0.261 |
| DiffAttack | 3.7 | 24.4 | 22.9 | 31.0 | 41.0 | 48.8 | 43.8 | 49.5 | 45.0 | 42.9 | 42.2 | 39.2 | 62.6 | 0.137 |

(Table 12's VGG-19-trained rows for CDA, BIA, BIA+DA, BIA+RN: AVG(w/o self) 58.8 / 55.7 / 53.1 / 50.2 vs DiffAttack 38.2.) These are the authors' own comparison, with pretrained generators; the weak GAN results come with a smaller budget (10) than the 16 used for MI-FGSM.

### Inferences
- Best transfer among **diffusion attacks that preserve the source image** (DiffAttack protocol, ResNet-50 surrogate): IDATA (62.7 avg ASR, FID 59.8, LPIPS 0.133), about 1.8 points above DiffAttack/DiffAdvMAP (60.9); this is the newest (Aug 2026) and is the only one reporting the best FID and LPIPS simultaneously. Its win over DiffAttack is small, and I found no independent reproduction.
- Best raw transfer among all diffusion-based attacks in any table: NatADiff-U (68.2 avg over a harder target set including ViT-H and adversarially-trained models, but with FID-A 95.9 = the images are no longer anchored to the source). TRAIL (75.1 avg, different target list) is the best among the source-preserving semantic ones on its own protocol.
- Best imperceptibility: AdvAD (PSNR 51.8, SSIM 0.998, FID 2.4) by a wide margin, but with transfer 15-23% to a handful of CNNs, similar to or just above the clean-error level of the target models.
- Trade-off: within AdvAD itself T=1000 -> 100 -> 10 moves transfer to Mob-V2 18.3 -> 23.5 -> 44.3 while PSNR drops 51.8 -> 46.0 -> 34.6 [TABLE 4]. Across families: pixel L-inf baselines are strong on CNN targets but noisy (FID 80-98), DiffAttack/IDATA trade a little CNN transfer for much better FID (60-63) and much better ViT/Mixer/ConvNeXt transfer; ACA/VENOM buy transfer by degrading quality (LPIPS 0.38 / 0.17).

### Gaps
- PSNR/SSIM for DiffAttack, ACA, TRAIL, IDATA, DiffAdvMAP were not reported in the tables I read (they use FID and LPIPS), so a PSNR/SSIM comparison across the whole family is not available.
- TRAIL's table was read through a fetch summary, not PDF text; NatADiff and IDATA tables were read as text from the PDFs; the TRAIL-vs-IDATA comparison does not exist in any source.
- Runtime and budget for IDATA are not stated in what I read.

## 3. SOTA for transfer vs imperceptibility; the trade-off

### Takeaway
As of Nov 2026: transfer SOTA among source-preserving diffusion attacks is IDATA (MM 2026) on the DiffAttack/ImageNet-Compatible protocol, with TRAIL (2025) and NatADiff (ICLR 2026) reporting higher absolute numbers on their own different target sets; imperceptibility SOTA is AdvAD (NeurIPS 2024), with a transfer that is much lower. The two goals are inversely related in every paper that measures both.

### Cited Findings
- IDATA claims the highest AVG across its four surrogates (Res-50 62.7, Inc-v3 43.0, Swin-B 65.0, Mix-B 56.6) and the best FID/LPIPS across surrogates — [IDATA](https://arxiv.org/pdf/2608.08734) [TABLE]. In its Res-50 table ACA has comparable avg (60.5) but LPIPS 0.378.
- TRAIL claims "at least 7.8% and 4.1% higher" than DiffAttack with CNN and ViT surrogates, resp. (search-result snippet) — [TRAIL](https://arxiv.org/pdf/2505.16166) [SNIPPET]; its Table 1 shows 75.1 vs DiffAttack 67.3 for ResNet-50 (+7.8) [fetch summary].
- NatADiff reports "comparable white-box ASR ... but vastly superior transferability across all experiments", and explicitly admits it can synthesise images beyond the source semantic class, with a human study to verify the class is preserved at guidance strength mu = 0.2 — [NatADiff](https://arxiv.org/pdf/2505.20934) [TABLE/text].
- AdvAD: smaller T -> better transfer, worse imperceptibility; "all the other comparison methods are located to the lower left of the curve of AdvAD" in the transferability-imperceptibility plane (restricted imperceptible class only) — [AdvAD](https://arxiv.org/pdf/2503.09124) [text, Fig. 4].
- DiffAttack's own text: PerC-AL has the best FID but "hardly deceives other black-box models" (avg acc 86.8 vs clean 89.4); MI-/PI-FGSM beat DiffAttack on Inc-v3 but have FID 20 or more points worse — [DiffAttack](https://arxiv.org/pdf/2305.08192) [TABLE/text].

### Inferences
- A defensible one-line summary: AdvAD sits at the imperceptible/low-transfer corner, MI-FGSM-type attacks at the high-noise/CNN-transfer corner, and DiffAttack -> IDATA at a middle point with good ViT/Mixer transfer and FID about 60.
- All "transfer SOTA" claims are by the proposing authors, in-house reproductions of baselines, ~1000 images, no seeds/CIs; margins between the best diffusion methods are 1-3 points.

### Gaps
- No independent benchmark (third party) of IDATA/TRAIL/NatADiff exists in my sources.

## 4. Comparison with iterative L-inf attacks at eps=16/255 and with generator-network attacks

### Takeaway
Only DiffAttack's paper (and IDATA, partly) compares diffusion attacks to 16/255 pixel baselines in the same table, using weak baselines (MI/DI/TI/PI/S2I-FGSM, 10 steps). The TransferAttack benchmark (eps=16/255, T=10, ResNet-50 surrogate, 8 CNN/ViT targets) includes DiffAttack as one entry, where it is far below the modern L-inf methods on CNN targets (51.3% VGG-16) but within the range on ViTs; I found no paper that compares IDATA/TRAIL/ACA against modern strong L-inf attacks (PGN, BSR, SIA, L2T, ...), so the "diffusion is SOTA" claim holds only against 2018-2022 baselines.

### Cited Findings
- TransferAttack benchmark (Trustworthy-AI-Group), untargeted: eps=16/255, T=10 iterations, base attack MI-FGSM, default surrogate ResNet-50; targets ResNet-50, VGG-16, MobileNet-v2, Inception-v3, ViT, PiT, Visformer, Swin, plus defenses AT/HGD/RS/NRP/DiffPure — [README](https://github.com/Trustworthy-AI-Group/TransferAttack) [TABLE, parsed from the README HTML]. ASR % (column order: ResNet-50 white-box | VGG-16 | MobileNet-v2 | Inception-v3 | ViT | PiT | Visformer | Swin):

| Attack | RN-50* | VGG-16 | MobV2 | Inc-v3 | ViT | PiT | Visformer | Swin |
|---|---|---|---|---|---|---|---|---|
| FGSM | 49.2 | 54.6 | 48.2 | 32.8 | 11.9 | 14.1 | 18.7 | 19.4 |
| I-FGSM | 99.6 | 36.5 | 33.6 | 17.7 | 7.5 | 11.7 | 14.4 | 15.7 |
| MI-FGSM | 99.9 | 57.9 | 53.4 | 37.4 | 14.5 | 22.5 | 26.2 | 28.1 |
| NI-FGSM | 100.0 | 66.5 | 59.3 | 38.9 | 15.4 | 23.4 | 30.1 | 29.7 |
| PI-FGSM | 98.8 | 74.9 | 59.2 | 57.9 | 16.3 | 16.9 | 25.3 | 20.6 |
| VMI-FGSM | 99.6 | 70.8 | 66.9 | 57.3 | 31.9 | 47.0 | 54.5 | 53.5 |
| DIM | 98.7 | 71.0 | 66.2 | 57.1 | 27.5 | 39.7 | 49.5 | 45.3 |
| TIM | 97.8 | 57.9 | 46.9 | 38.9 | 15.3 | 16.5 | 23.2 | 19.0 |
| Admix | 100.0 | 79.9 | 77.7 | 67.7 | 32.5 | 49.3 | 62.5 | 58.2 |
| RAP | 99.9 | 87.8 | 85.9 | 63.0 | 23.8 | 40.8 | 54.1 | 53.7 |
| PGN | 98.7 | 88.7 | 86.3 | 85.5 | 50.1 | 68.7 | 76.9 | 73.6 |
| GRA | 97.5 | 84.6 | 83.5 | 81.9 | 46.3 | 61.9 | 72.9 | 70.9 |
| SIA | 99.4 | 94.3 | 92.7 | 83.1 | 50.0 | 76.7 | 86.5 | 83.6 |
| BSR | 99.0 | 96.8 | 95.6 | 90.8 | 54.3 | 79.9 | 89.3 | 84.7 |
| L2T | 99.5 | 95.1 | 94.2 | 90.7 | 63.2 | 80.6 | 88.0 | 86.4 |
| MEF | 99.3 | 95.3 | 94.1 | 91.4 | 68.4 | 80.8 | 88.7 | 88.3 |
| OPS | 99.8 | 98.8 | 98.6 | 98.7 | 90.6 | 95.3 | 97.1 | 96.3 |
| **DiffAttack (generation-based, in-repo)** | 92.3 | 51.3 | 51.3 | 47.1 | 30.7 | 44.3 | 44.5 | 47.1 |
| GE-ADVGAN (generator) | 68.1 | 90.1 | 90.3 | 79.8 | 18.1 | 12.1 | 37.8 | 27.0 |
| ADA (generator) | 71.7 | 89.4 | 80.6 | 75.9 | 18.1 | 20.4 | 50.9 | 39.5 |
| FAP | 87.0 | 68.4 | 63.5 | 46.4 | 16.0 | 26.6 | 32.4 | 32.6 |
| DSVA | 68.0 | 90.3 | 90.5 | 89.3 | 56.3 | 36.5 | 66.1 | 53.1 |

  DiffAttack's other columns in that README: AT 45.7, HGD 39.0, RS 39.7, NRP 59.2, DiffPure 34.3 [TABLE]. The README does not state input resolution or the image set for these numbers (my read; no statement seen); the numbers are the repo maintainers' runs, not the paper's. The README lists DiffAttack (ResNet-50 white-box ASR 92.3) beneath "Generation-based" along with CDTP/TTP-type generators.
  (OPS, MEF, BSR, L2T etc. are 2023-2025 L-inf methods; ENS/ensemble rows use four CNNs as surrogates so I left them out. The generator "GE-ADVGAN"/"ADA" rows are trained GAN-style generators evaluated under the same eps=16/255 [TABLE].)
- DiffAttack paper, same-protocol comparison to eps=16 MI-FGSM-family: ResNet-50 surrogate avg(w/o self) accuracy MI-FGSM 49.8, DI-FGSM 58.0, TI-FGSM 66.6, PI-FGSM 50.5, S2I-FGSM 40.9, DiffAttack 39.2 (equivalent ASR 50.2 / 42.0 / 33.4 / 49.5 / 59.1 / 60.8) — see Section 2.A [TABLE]. Averages in IDATA's ASR terms: DI-FGSM 40.5, PI-FGSM 48.7 vs IDATA 62.7 (Section 2.B), but those pixel baselines look like they were run at the DiffAttack-paper settings (same FID), i.e., 10-step 16/255 with weak transforms.
- DiffAttack paper's own appendix concedes the ensemble L-inf baseline: "Our original DiffAttack cannot surpass the performance achieved by the combination of multiple attack approaches (S2I-SI-TI-DIM)" unless the structural control is removed to match FID — [DiffAttack App. G](https://arxiv.org/pdf/2305.08192) [TABLE/text].
- Diff-PGD is the only diffusion method in the family built on the same eps=16/255 / 10-iteration PGD setting as TransferAttack (eta=2/255); it reports white-box/anti-purifier success and stealthiness, not black-box transfer in the tables I read — [Diff-PGD](https://arxiv.org/pdf/2305.16494) [TABLE: App. D]. AdvAD sets xi=8/255 and also reports PGD under the same T-sweep (Section 2.F: PGD ASR to Mob-V2/Inc-V3/VGG-19 = 41.4/36.7/36.0, l2 8.17, FID 35.25) — so AdvAD(T=10) beats PGD by 3-7 points at the same strength [TABLE 4].
- Generator-network attacks (GAP, CDA, BIA, TSAA) at eps=10 (not 16): DiffAttack avg(w/o self) accuracy 38.2-39.2 vs 50.2-71.8 for the generator attacks (Section 2.G) [TABLE]. Different budgets: the authors say 16 made GAP/CDA-type outputs too distorted (high FID). Generator attacks have far lower cost: BIA 0.01 s/image, 242 MB vs DiffAttack 29.9 s, 14083 MB [TABLE 16].
- TransferAttack's table shows learned generators GE-ADVGAN / ADA / DSVA transfer well to VGG/MobileNet/Inception (~76-90%) but poorly to ViT (12-56%); DiffAttack is the reverse (lower on CNNs, 31-47% on ViT/PiT/Visformer/Swin) — [README](https://github.com/Trustworthy-AI-Group/TransferAttack) [TABLE].

### Inferences
- The numbers cannot be pooled: DiffAttack-paper tables (11 targets incl. ConvNeXt/Mixer/DeiT, 224x224, 10-step 16/255 weak baselines) and the TransferAttack README (8 targets, ViT/PiT/Visformer/Swin, 16/255, T=10, modern baselines) use different target sets and the DiffAttack row differs from the paper (README Swin 47.1% ASR vs DiffAttack paper Swin-B 56.2%; README VGG-16 51.3% vs paper VGG-19 75.6%). These differences suggest the in-repo DiffAttack is a reproduction with a possibly different image set/resolution.
- Against strong modern L-inf attacks (BSR, L2T, SIA, MEF, OPS at 94-99% on CNN targets and 54-90% on ViT), published diffusion attacks (about 51% VGG-16, 31-47% ViT-family in TransferAttack; avg 61-63% ASR in their own papers) are NOT stronger on raw ASR. Their selling point is FID/LPIPS at no norm budget, i.e., a different threat model. The claim "diffusion beats iterative transfer attacks" only holds against MI/DI/TI/PI/S2I-FGSM.
- Fair comparison would need either (a) a strong L-inf attack run on the DiffAttack/IDATA 11-target protocol, or (b) IDATA/TRAIL/ACA run through the TransferAttack harness. I found neither.

### Gaps
- No paper in my set compares IDATA, TRAIL, ACA, NatADiff or DiffAdvMAP with modern L-inf attacks (PGN/BSR/SIA/L2T/etc.) under the same budget and protocol.
- TransferAttack README does not say image set/resolution for the DiffAttack row; I did not check the repo's code or labels (`labels.csv`) beyond the README.
- Whether DeDiAttack (Sensors 2026) does such a comparison is unknown, since I could not locate it.
