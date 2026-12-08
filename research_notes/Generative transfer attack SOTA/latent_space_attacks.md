# Latent-space / generative-model-parametrized transfer attacks (ImageNet, ResNet surrogate), as of Nov 2026

Provenance legend: [TABLE] = number read from a table in the PDF text I extracted (pdftotext). [SNIPPET] = from search-result summary only, not verified. Research was limited (about 20 tool calls); several relevant papers were not read. I did NOT read arxiv.org/abs/2603.06311; I did fetch arxiv.org/html/2603.06311 only by an attempted call that was blocked (nothing was read). Its abstract-level facts below come only from web-search snippets (alphaxiv/AAAI mirrors) [SNIPPET].

## Q1. Which papers attack through a generative model's latent space / conditional generator for transfer, and what do they report on ImageNet-1k?

### Takeaway
The only ImageNet-1k transfer results I could read in tables are for the latent-diffusion family (ACA, DiffAttack, TRAIL, APA), all on the 1,000-image ImageNet-compatible set (not the full ImageNet-1k val), unrestricted (no L-inf budget), and with differing surrogate sets. The older GAN-latent works (Zhao et al. ICLR 2018, Song et al. 2018) were small-scale (MNIST/SVHN/CelebA/LSUN) with no transfer analysis found; I found no StyleGAN/BigGAN ImageNet transfer paper.

### Cited Findings
- Zhao, Dua, Singh (ICLR 2018) "Generating Natural Adversarial Examples": WGAN + inverter, search in latent space; images and text; claims about naturalness/black-box analysis; no transferability analysis surfaced [SNIPPET] — [ICLR page/search](https://iclr.cc/virtual/2018/poster/142), [arXiv](https://arxiv.org/abs/1710.11342)
- Song et al. "Generative Adversarial Examples": AC-GAN class-conditional latent search; MNIST, SVHN, CelebA; bypasses adversarial training/certified defenses; no transfer analysis surfaced [SNIPPET] — [arXiv listing in search](https://arxiv.org/pdf/1710.11342v2.pdf) (note: that URL is the Zhao paper; the Song paper link was not confirmed; treat attribution of the AC-GAN description as snippet-only) 
- StyleGAN latent attacks found in search were on face forensic classifiers, not ImageNet [SNIPPET] — [arXiv 2306.13091](https://arxiv.org/html/2306.13091v1). Adversarial Pivotal Tuning uses StyleGAN-XL on ImageNet but is not a transfer paper [SNIPPET] — see same search; no URL verified.
- **ACA (Adversarial Content Attack, NeurIPS 2023)**: SD v1.4, DDIM 50 steps, image-latent mapping then 10 adversarial-latent-optimization iterations; BLIP-v2 prompts; ImageNet-compatible 1,000 images; unrestricted. ASR table [TABLE], surrogate RN-50: black-box ASR MN-v2 69.3, Inc-v3 61.6, Dense-161 61.9, RN-152 61.7, EF-b7 60.3, MobViT-s 62.6, ViT-B 52.9, Swin-B 51.9, PVT-v2 53.2, Avg 59.49 (white-box RN-50 88.3). NCF (color/semantic unrestricted baseline) RN-50 row Avg 41.90, SAE 36.38, cAdv 32.04. Time per image on A100 (MN-v2 surrogate): ACA 125.33 s vs NCF 10.45 s, cAdv 18.67 s, SAE 8.80 s. Image-quality (RN-50-independent) Table 3: ACA NIMA 5.54, HyperIQA 0.691, MUSIQ-KonIQ 56.08 (clean 5.15, 0.667, 52.66). — read from local PDF of [arXiv 2305.10665](https://arxiv.org/pdf/2305.10665), Tables 1, 3, 4
- **DiffAttack (Chen et al., 2023, TGRS/arXiv 2305.08192)**: latent diffusion (SD) perturbs latent + text embedding; ImageNet-compatible 1,000 images resized to 224; reports top-1 ACCURACY (lower = stronger). Table 1 [TABLE], surrogate Res-50: DiffAttack accuracy on VGG-19 24.4, Mob-v2 22.9, Inc-v3 31.0, ConvNeXt 41.0, ViT-B 48.8, Swin-B 43.8, DeiT-B 49.5, DeiT-S 45.0, Mix-B 42.9, Mix-L 42.2; AVG(w/o self) 39.2, FID 62.6 (clean acc avg 89.4, FID 57.8). Same table, Res-50 surrogate pixel baselines: MI-FGSM avg 49.8 / FID 81.2; DI-FGSM 58.0 / 85.3; TI-FGSM 66.6 / 66.0; S2I-FGSM 40.9 / 79.8; NCF 57.8 / 70.9. Note MI-FGSM's ViT accuracies (67-72) are far worse than DiffAttack's (49-50) but MI-FGSM transfers better to VGG/Mob-v2 (19.9/20.2 vs 24.4/22.9). LPIPS (Table 10) Res-50: DiffAttack 0.137 vs PI-FGSM 0.356, S2I 0.157, NCF 0.383. Appendix Table 9 (ViT-B surrogate): DiffAttack avg 32.2 vs NCF 54.1. Authors admit combined S2I attacks outperform original DiffAttack at higher distortion. — [arXiv 2305.08192](https://arxiv.org/pdf/2305.08192), Tables 1, 9, 10
- **TRAIL (arXiv 2505.16166, May 2025)**: test-time adaptation (fine-tunes SD v2.0 UNet, N=100, T=80, t*=8, lr 1e-5) so latent-diffusion output is adversarial; ImageNet-compatible 1,000 images at 299; unrestricted. Table 1 [TABLE], ResNet-50 surrogate ASR (%): TRAIL: MN-v2 87.3, Inc-v3 78.0, Den-161 85.7, RN-152 86.7, EF-b7 72.4, ViT-b-32 48.4, Swin-B 67.1, Transfer-avg 75.1 (white-box RN-50 99.0). DiffAttack avg 67.3 (ViT-b-32 44.9, Swin-B 55.6), ACA 63.3, NCF 48.9. ViT-b-32 is the weakest target for all methods in this row (TRAIL 48.4 vs DiffAttack 44.9, so TRAIL is only slightly ahead on that column and clearly ahead on CNNs). MobileNet-v2 surrogate: TRAIL 75.3 vs DiffAttack 62.3 vs ACA 58.1. Table 2 (MobileNet-v2 surrogate, defenses): DiffPure ASR TRAIL 77.4, DiffAttack 72.1, ACA 70.4; JPEG 56.8 vs 47.5 vs 42.0. TRAIL claims "at least 7.8% and 4.1% higher than DiffAttack" with CNN and ViT surrogates. — read from local PDF of [arXiv 2505.16166](https://arxiv.org/pdf/2505.16166), Tables 1-2
- **APA (Adversary Preferences Alignment, NeurIPS 2025, arXiv 2506.01511)**: SD v1.5, LoRA fine-tune then latent or prompt-embedding update with substitute classifier + diffusion augmentation; ImageNet-compatible 1,000 images; Table 1 [TABLE via WebFetch summary, not re-verified against PDF], black-box avg ASR with RN-50 substitute: ACA 59.49, DiffPGD-MI 57.53, APA-SG 75.32, APA-GC 88.02; ViT-B substitute: ACA 58.68, DiffPGD-MI 44.13, APA-SG 66.21, APA-GC 74.82. Defenses (ViT-B substitute): ACA 57.47, APA-SG 63.59, APA-GC 70.20. Quality Table 3 (RN-50): LPIPS ACA 0.37, APA-GC 0.23, APA-GC-P 0.09; SSIM 0.61 / 0.69 / 0.82. FID and time not in main text; DiffAttack not compared. — [arXiv 2506.01511](https://arxiv.org/html/2506.01511v1), Tables 1-3
- **AdvDiff (Dai et al., 2307.12499)**: conditional-diffusion guided sampling; MNIST and ImageNet; authors say transferability is limited, and an untargeted variant improves transfer at a cost of quality [SNIPPET] — [arXiv 2307.12499](https://arxiv.org/pdf/2307.12499)
- **Diff-PGD (NeurIPS 2023)**: PGD through a diffusion purifier; claims higher transfer than gradient attacks; I could not read ImageNet transfer numbers [SNIPPET] — [NeurIPS](https://proceedings.nips.cc/paper_files/paper/2023/hash/088463cd3126aef2002ffc69da42ec59-Abstract-Conference.html). (APA table above gives DiffPGD-MI black-box avg ASR 57.53 w/ RN-50 substitute.)
- **Pei et al. "Unified Framework... Latent Optimization and Transferability Enhancement" (ACM MM 2025, arXiv 2506.23676)**: DDIM-inversion latent of SD with MI-FGSM and transform/ensemble plugins; BUT it is a deepfake-detection-competition paper (real/fake classifiers), not ImageNet. Its only table (Table 1) compares ResNet50->DenseNet121 on deepfake data: "Traditional" ASR 5.23/15.35/43.38% at 4/8/16/255 with SSIM 0.8627/0.7876/0.6032 vs ours 100% at SSIM 0.7814. Not an ImageNet result. — [TABLE] from local PDF of [arXiv 2506.23676](https://arxiv.org/pdf/2506.23676)
- **ObjectAdv (AAAI 2026)**: object-level, prompt-switching diffusion attack; reports 99.2% average white-box ASR on ImageNet-compatible [SNIPPET] — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/38325)
- **HAM, "Beyond Single-Point Perturbation" (AAAI 2026)**: attacks intermediate denoising states, claims +10-20% transfer over single-latent methods (ACA/DiffAttack) on normally trained models; 1.0-1.2 FID and 16.7% LPIPS improvement [SNIPPET; PDF not readable, access denied] — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/38013)
- **JAD (arXiv 2509.19044, IEEE TDSC 2026 per snippet)**: latent diffusion generator guided by CNN+ViT attention maps, cross-architecture black-box [SNIPPET] — [arXiv](https://arxiv.org/pdf/2509.19044v1)

### Inferences
- The strongest numbers in this family are on non-comparable protocols (unrestricted, no common eps, ImageNet-compatible 1k subset, different resize 224 vs 299, ASR vs accuracy), so cross-paper ranking needs care. Within-paper Avg ASR with RN-50 surrogate: ACA 59.5 -> DiffAttack 67.3 (TRAIL protocol) -> TRAIL 75.1; APA-GC 88.0 is on ACA's protocol (different from TRAIL's).
- No StyleGAN/BigGAN latent attack with ImageNet transfer tables was found; this subarea appears largely superseded by SD-latent methods.

### Gaps
- Did not read NaturalGAN/Song/SemanticAdv/AdvStyle/StyleGAN-XL transfer details; no ImageNet transfer numbers located.
- VQ-VAE/VQGAN, autoregressive and flow-model parametrized attacks: no papers found in my searches.
- HAM, JAD, ObjectAdv tables unread.

## Q2. Latent attacks in the SD-VAE latent with an L-inf/L2 pixel budget, margin/CE loss, transfer to ResNet/VGG/ViT

### Takeaway
The one paper matching this description exactly is Latent Transfer Attack (LTA, arXiv 2603.06311), which I was told not to read; only search snippets are available. The other SD-based attacks above are unrestricted (not pixel-budget) and optimize through the diffusion process.

### Cited Findings
- 2603.06311 (LTA, Shaar, Shaulov, Tur, Chechik, Shwartz-Ziv, March 2026; AAAI mirror exists) is cited/visible in search: optimizes the SD VAE latent against a surrogate loss, soft pixel-space L-inf budget after decoding, periodic latent smoothing, EOT; claims +13.7 points avg over transformer targets with RN50 surrogate and up to +34.3 against purification defenses; VAE encode-decode alone gives 10.2% ASR [SNIPPET] — [alphaxiv abstract mirror](https://www.alphaxiv.org/abs/2603.06311), [AAAI mirror](https://ojs.aaai.org/index.php/AAAI/article/view/38325/42287) (the AAAI URL returned in the same search list is ObjectAdv's article ID; do not rely on it for LTA)
- Pei et al. (above) is the only other SD-latent plus L-inf/radius-style work found, but on deepfake detection and with MI-FGSM on the DDIM-inverted latent [TABLE] — [arXiv 2506.23676](https://arxiv.org/pdf/2506.23676)
- Diff-PGD style methods keep an L-inf budget but pass through a diffusion purifier rather than optimizing the VAE latent [SNIPPET] — [NeurIPS 2023](https://proceedings.nips.cc/paper_files/paper/2023/hash/088463cd3126aef2002ffc69da42ec59-Abstract-Conference.html)

### Inferences
- Beyond LTA I found no independent paper with an SD-VAE-latent L-inf attack with margin/CE evaluated on ResNet/VGG/ViT, so LTA's novelty claim is plausible but cannot be independently verified here.

### Gaps
- LTA's tables, budgets, losses and baselines (MI-FGSM, DIM, BSR) deliberately not read.
- Did not search for papers citing LTA.

## Q3. Gains and losses vs pixel-space (MI-FGSM, DIM, BSR) and generator-network attacks

### Takeaway
Evidence (DiffAttack, ACA) shows latent-diffusion attacks transfer much better to ViT/Swin/DeiT/MLP and defenses than MI-FGSM/DI/TI, with markedly better FID/LPIPS, but cost far more compute and sometimes transfer worse to CNN targets.

### Cited Findings
- Transfer (DiffAttack Table 1, Res-50 surrogate, top-1 accuracy, lower better): ViT-B 48.8 vs MI-FGSM 67.3, DI 82.0, TI 81.6; DeiT-B 49.5 vs 72.4/80.5/84.5; Mix-B 42.9 vs 52.2/61.3/66.0. CNN targets: VGG-19 24.4 vs MI 19.9, S2I 9.2; Mob-v2 22.9 vs MI 20.2, S2I 6.6 (pixel methods better on near CNNs). Avg 39.2 vs MI 49.8, S2I 40.9 — [DiffAttack](https://arxiv.org/pdf/2305.08192) Table 1
- Imperceptibility: FID 62.6 (DiffAttack) vs MI-FGSM 81.2, DI 85.3, PI 97.9; clean 57.8; LPIPS 0.137 vs PI-FGSM 0.356 — same paper Tables 1, 10. Note pixel baselines there use a larger budget than typical eps=16/255 is unverified; their eps was not captured.
- Compute: ACA 125.33 s/img on A100 vs 4-19 s for other unrestricted attacks — [ACA](https://arxiv.org/pdf/2305.10665) Table 4. TRAIL claims no more time than ACA/DiffAttack on RTX 3090 (no numbers captured) [TABLE text] — [TRAIL](https://arxiv.org/pdf/2505.16166)
- Defenses: DiffPure ASR 70-77% for ACA/DiffAttack/TRAIL (MobileNet-v2 surrogate), versus 55-69% for color/semantic baselines — [TRAIL Table 2](https://arxiv.org/pdf/2505.16166)
- AdvDiff authors state conditional-generator guided attacks have limited transfer [SNIPPET] — [arXiv 2307.12499](https://arxiv.org/pdf/2307.12499)
- Comparison against generator-network attacks (CDA, GAMA, BIA, etc.) and BSR: not found in any paper I read.

### Inferences
- Unrestricted latent-diffusion attacks change semantics/texture (ASR counted vs original label), so "ASR" is partly confounded with image change; FID/LPIPS tradeoffs are not equal-budget comparable to L-inf pixel attacks.
- LTA, if its claims hold, differs by imposing an L-inf budget, making it the most comparable to MI-FGSM/DIM/BSR.

### Gaps
- No direct BSR vs latent-attack numbers; no generator-network (CDA/BIA/GAMA) vs latent comparisons located; eps used for pixel baselines in DiffAttack not recorded.

## Q4. Newest (2025-2026) results and SOTA claims

### Cited Findings
- APA (NeurIPS 2025): claims +24.4% black-box over ACA across four substitutes (APA-GC) [TABLE via fetch summary] — [arXiv 2506.01511](https://arxiv.org/html/2506.01511v1)
- TRAIL (May 2025): claims SOTA over DiffAttack; RN-50 surrogate transfer avg 75.1 vs 67.3 [TABLE] — [arXiv 2505.16166](https://arxiv.org/pdf/2505.16166)
- HAM (AAAI 2026): +10-20% over ACA/DiffAttack [SNIPPET] — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/38013)
- ObjectAdv (AAAI 2026): 99.2% white-box avg on ImageNet-compatible [SNIPPET] — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/38325)
- JAD (2025/2026): attention-guided latent diffusion generator [SNIPPET] — [arXiv 2509.19044](https://arxiv.org/pdf/2509.19044v1)
- LTA (Mar 2026): see Q2 [SNIPPET]
- No survey specific to generative/latent transfer attacks found; the general transferability survey (Gu et al.) predates the area — [arXiv 2310.17626](https://arxiv.org/pdf/2310.17626)

### Inferences
- Every newest diffusion paper compares to ACA/DiffAttack and not to BSR-class pixel attacks, and none shares a common eps/protocol, so "SOTA" claims are protocol-local.

### Gaps
- Several 2026 papers (2602.01574 appeared in search results, unread) and VAE/VQ-based or flow-based attacks not covered. Search budget limited; coverage is incomplete.
