# Evaluation protocols of attack-path / adversarial-example attribution methods (AGI, BIG, MFABA, AttEXplore(+/++), ISA, LA, FAMPE)

Source abbreviations used below:
- AGI paper: [Pan et al., IJCAI 2021](https://www.ijcai.org/proceedings/2021/0396.pdf). AGI code: [pd90506/AGI](https://github.com/pd90506/AGI), specifically [evaluation.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/evaluation.py), [evaluator.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/evaluator.py), [AGI_quantitive.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/AGI_quantitive.py) and [utils.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/utils.py).
- BIG paper: [Wang, Fredrikson, Datta, ICML 2022 (arXiv 2103.11257, ar5iv)](https://ar5iv.labs.arxiv.org/html/2103.11257) and [PMLR 162:22625-22651](https://proceedings.mlr.press/v162/wang22e.html). BIG code: [zifanw/boundary](https://github.com/zifanw/boundary).
- MFABA paper: [Zhu et al., AAAI 2024, arXiv 2312.13630](https://arxiv.org/html/2312.13630). MFABA code: [LMBTough/MFABA](https://github.com/LMBTough/MFABA), specifically [eval.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/eval.py) and [utils.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/utils.py).
- AttEXplore paper: [Zhu et al., ICLR 2024 PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf). AttEXplore code: [LMBTough/ATTEXPLORE](https://github.com/LMBTough/ATTEXPLORE), specifically [eval.py](https://raw.githubusercontent.com/LMBTough/ATTEXPLORE/HEAD/eval.py).
- AttEXplore+/++ paper: [arXiv 2412.19523](https://arxiv.org/html/2412.19523v1).
- ISA paper: [Zhu et al., ICML 2024, PMLR 235](https://proceedings.mlr.press/v235/zhu24a.html). I read the PDF from the [PMLR asset repo](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhu24a/zhu24a.pdf). ISA code: [LMBTough/ISA](https://github.com/LMBTough/ISA).
- LA paper: [Zhu et al., ACM MM 2024, arXiv 2408.07736](https://arxiv.org/html/2408.07736). LA code: [LMBTough/LA](https://github.com/LMBTough/LA), specifically [eval.py](https://raw.githubusercontent.com/LMBTough/LA/HEAD/eval.py) and [evaluation.py](https://raw.githubusercontent.com/LMBTough/LA/HEAD/evaluation.py).
- FAMPE paper: [arXiv 2510.03245](https://arxiv.org/html/2510.03245).

## Q1. How is each map built, and which metrics does each paper report?

### Takeaway
There are two lineages.
- **The AGI/LMBTough lineage** (AGI → MFABA → AttEXplore → ISA → LA → AttEXplore++ → FAMPE) reports almost only Insertion and Deletion AUC on 1,000 ImageNet images.
  - INFD (infidelity), FPS/runtime and, recently, pointing game or energy are sometimes added.
  - AGI itself also ran sanity checks, but only qualitatively.
- **BIG (Wang et al.)** reports no insertion or deletion. It uses only bounding-box localization metrics (Loc., Energy Game, Positive Percentage, Concentration) on 1,500 ImageNette images.

### Cited Findings

**AGI (Pan et al., IJCAI 2021)**
- **How the map is built:** gradients are integrated along a steepest-ascent path toward adversarial examples of false classes, and the per-class paths are summed. The path generator is "inspired from the PGD attack algorithm." The settings are step size ε = 0.05, a class subsampling size of 20 for ImageNet, and a max of 20 ascent steps on InceptionV3. — [AGI paper](https://www.ijcai.org/proceedings/2021/0396.pdf)
- **Code details:**
  - `pgd_step` performs a targeted attack on the softmax probability of the target class. It also uses the gradient of the original-label probability.
  - It stops as soon as `pred == targeted`, then accumulates `c_delta`.
  - Defaults are `--eps 0.05`, `--iter 20` and `--topk 1`.
  - The false classes are `random.sample(range(0,999), topk)`, so they are chosen at random, not by top confidence. If a sampled class equals the predicted class, it is replaced with l±1.
  - — [AGI_quantitive.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/AGI_quantitive.py), [utils.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/utils.py)
- **Metrics:**
  - Quantitative: Insertion and Deletion scores (Petsiuk et al. 2018), reported as "the average scores over 1000 test examples in ImageNet by InceptionV3 and ResNet152."
  - Also qualitative heatmaps, a class-subsampling ablation, and sanity checks. The sanity checks (model randomization and label randomization) are shown qualitatively, in Fig. 8, against Guided Backprop.
  - Runtime: about 15 s per 224×224 image on a GTX 1080 with 20 steps × 20 classes, or under 1 s when parallelized.
  - — [AGI paper](https://www.ijcai.org/proceedings/2021/0396.pdf)
- **Headline numbers (Table 1)** — [AGI paper](https://www.ijcai.org/proceedings/2021/0396.pdf):

  | Model | Metric | IG | SM | AGI-1 | AGI-5 | AGI-10 | AGI-20 |
  |---|---|---|---|---|---|---|---|
  | InceptionV3 | Deletion | 0.032 | 0.036 | 0.043 | 0.043 | 0.046 | 0.048 |
  | InceptionV3 | Insertion | 0.294 | 0.537 | 0.408 | 0.503 | 0.532 | 0.561 |
  | ResNet152 | Deletion | 0.030 | 0.056 | 0.044 | 0.052 | 0.056 | 0.060 |
  | ResNet152 | Insertion | 0.262 | 0.407 | 0.405 | 0.475 | 0.489 | 0.503 |

  - AGI has worse (higher) deletion than IG. The authors dismiss this: "deletion score become less indicative when getting extremely small due to the existence of adversarial effects."
- **Visualization post-processing (applied to all methods):** values are clipped to the 80th–99th percentile and then normalized to [0, 1]. — [AGI paper](https://www.ijcai.org/proceedings/2021/0396.pdf)

**BIG / BSM (Wang, Fredrikson, Datta, ICML 2022)**
- **How the map is built:**
  - The boundary point is the closest adversarial example found by an ensemble of PGD, CW and AutoPGD (apgd-ce and apgd-dlr).
  - BIG is IG from that boundary point to the input, with 20 interpolation points and the Riemann trapezoid rule.
  - PGD ε for ImageNet is [36/255, 64/255, 0.3, 0.5, 0.7, 0.9, 1.1] for standard models and [1.0 … 6.0] for robust models, with 100 max steps and adaptive step size. CIFAR-10 PGD uses step size 5e-3.
  - If no adversarial example is found, the last PGD iterate is used.
  - — [BIG paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2103.11257)
- **Metrics:** all are bounding-box based.
  - Loc. (Chattopadhyay et al.)
  - Energy Game (share of positive attribution inside the box)
  - Positive Percentage
  - Concentration
  - No insertion/deletion and no pointing game.
  - — [BIG paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2103.11257)
- **Data and models:**
  - 1,500 correctly classified ImageNette images whose bounding box covers less than 80% of the image.
  - CIFAR-10: 5,000 correctly classified images. There are no boxes, so no localization metrics there.
  - Models: standard ResNet-50 and robust ResNet-50 (ℓ2 ε = 3.0, Engstrom et al.).
  - — [BIG paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2103.11257)
- **Baselines:** SM, SG, IG, Grad×Input, DeepLIFT, AGI, BSM. — [BIG paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2103.11257)
- **Headline numbers (Loc / EG / PP / Con)** — [BIG paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2103.11257):

  | Model | Method | Loc | EG | PP | Con |
  |---|---|---|---|---|---|
  | Standard ResNet-50 | BIG | 0.38 | 0.54 | 0.87 | 4.35 |
  | Standard ResNet-50 | IG | 0.34 | 0.50 | 0.51 | 3.97 |
  | Standard ResNet-50 | SG | 0.34 | 0.55 | 0.50 | 4.06 |
  | Robust ResNet-50 | BIG | 0.39 | 0.74 | 0.92 | 5.03 |
  | Robust ResNet-50 | AGI | 0.39 | 0.64 | 0.88 | 4.32 |

  - These values were extracted by a fetch summarizer. Verify them against the PDF before quoting.

**MFABA (Zhu et al., AAAI 2024)**
- **How the map is built:**
  - Gradient ascent with sign steps (Eq. 1/2) produces x_0 … x_n. The learning rate is 0.01 and there are at most 50 steps; typically 3–10 steps are needed before the label flips (early stop).
  - The attribution is the trapezoid sum ½(∇L(x_j) + ∇L(x_{j+1}))·(x_{j+1} − x_j) on the softmax output.
  - Variants: smooth uses the sign of the gradient; sharp uses grad/‖grad‖₂.
  - — [MFABA arXiv](https://arxiv.org/html/2312.13630)
- **Metrics:**
  - "Error rate" (completeness gap: |Σattr / (L(x_n) − L(x_0))|)
  - Insertion and Deletion
  - "AUC" (an accuracy-information curve citing Kapishnikov et al./XRAI; underspecified)
  - FPS
  - — [MFABA arXiv](https://arxiv.org/html/2312.13630)
- **Headline numbers (ImageNet, Insertion / Deletion / AUC)** — [MFABA arXiv](https://arxiv.org/html/2312.13630):

  | Model | Method | Insertion | Deletion | AUC |
  |---|---|---|---|---|
  | Inception-v3 | MFABA-sharp | 0.5407 | 0.0627 | 0.5367 |
  | Inception-v3 | BIG | 0.4840 | 0.0557 | 0.5200 |
  | Inception-v3 | AGI | 0.4629 | 0.0590 | 0.5178 |
  | ResNet-50 | MFABA-sharp | 0.3237 | 0.0566 | — |
  | ResNet-50 | AGI | 0.3695 | 0.0383 | — |
  | ResNet-50 | IG | 0.1467 | 0.0302 | — |
  | VGG16 | MFABA-sharp | 0.2856 | 0.0410 | — |
  | VGG16 | AGI | 0.2910 | 0.0320 | — |

  - On ResNet-50 and VGG16, AGI beats MFABA on insertion. MFABA is never best on deletion.
- **FPS:** ImageNet/ResNet-50 is BIG 0.3704, IG 6.7568, AGI 0.2846, MFABA 51.58. The hardware is an RTX 3090. — [MFABA arXiv](https://arxiv.org/html/2312.13630)

**AttEXplore (Zhu et al., ICLR 2024)**
- **How the map is built:**
  - Attribution A = Σ_t Δx_t ⊙ g(x_t) along a path made by a frequency-domain transferable attack. "Model parameter exploration" averages gradients over N spectrum-perturbed copies, in an SSA-style attack.
  - Parameters: momentum 1.0, mask control ρ = 0.5, N = 20, Gaussian σ = 16, ε = 48/255, num steps = 10.
  - — [AttEXplore PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)
- **Metrics:**
  - Insertion and Deletion, "adhere to the evaluation metrics … (Pan et al., 2021)". The paper says explicitly that "the importance of the Insertion Score outweighs that of the Deletion Score" because deletion is unreliable under adversarial effects.
  - INFD (Yeh et al. 2019; lower is better)
  - FPS
  - — [AttEXplore PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)
- **Data and models:** "a selection of 1000 samples from ImageNet, guided by … NAA, SSA, and AGI." Models are Inception-v3, ResNet-50, VGG16, and ViT-B/16 (appendix). Hardware is an RTX 6000 Ada. — [AttEXplore PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)
- **Baselines:** AGI, BIG, DeepLIFT, GIG, EG, Fast-IG, IG, SM, SG, Grad-CAM. — [AttEXplore PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)
- **Headline numbers (Table 1, Insertion / Deletion)** — [AttEXplore PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf):

  | Model | AttEXplore | AGI | Grad-CAM | BIG | IG | SG |
  |---|---|---|---|---|---|---|
  | Inception-v3 | 0.4732 / 0.0297 | 0.4243 / 0.0439 | 0.4496 / 0.1084 | 0.3563 / 0.0379 | 0.2268 / 0.0284 | 0.301 / 0.023 |
  | ResNet-50 | 0.4197 / 0.0293 | 0.3796 / 0.0465 | 0.2541 / 0.0942 | — | — | — |
  | VGG16 | 0.3186 / 0.0226 | 0.2585 / 0.0319 | 0.3169 / 0.0841 | — | — | — |

  - ViT-B/16 (Table 7): AttEXplore 0.470 / 0.062, AGI 0.425 / 0.069, SG 0.428 / 0.035, BIG 0.422 / 0.093.
- **INFD (Table 8; Inception-v3 / ResNet-50 / VGG16)** — [AttEXplore PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf):

  | Method | Inception-v3 | ResNet-50 | VGG16 |
  |---|---|---|---|
  | AttEXplore | 3.728 | 0.671 | 0.6 |
  | AGI | 3.839 | 1.003 | 0.88 |
  | BIG | 3.928 | 0.708 | 0.498 |
  | SM | 4.078 | 0.696 | 0.499 |
  | IG | 66.509 | 85.834 | 124.474 |
  | SG | 63.659 | 42.504 | 72.912 |
  | GIG | 37.67 | 39.659 | 47.988 |

  - On VGG16, BIG and SM have better INFD than AttEXplore.
- **FPS (Table 2):** BIG 3.38, AGI 0.88, IG 19.75, SG 19.49, GIG 2.28, AttEXplore 47.28. — [AttEXplore PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)

**AttEXplore+ / AttEXplore++ (arXiv 2412.19523, Dec 2024)**
- **How the map is built:**
  - The AttEXplore path is swapped for transferable attacks: BIM, PGD, MIM, DIM, SIA, SI-NIM, TIM, MIG and GRA are evaluated.
  - "++" picks the best attack per model: MIG for Inception-v3 and ViT-B/16, GRA for ResNet-50, VGG16 and MaxViT-T.
  - Parameters: β = 4.0, ρ = 0.5, ε = 16, DP = 0.5. Iteration counts are not stated in the parts I read.
  - — [arXiv 2412.19523](https://arxiv.org/html/2412.19523v1)
- **Metrics:** Insertion (primary) and Deletion (auxiliary), with 3 random seeds. — [arXiv 2412.19523](https://arxiv.org/html/2412.19523v1)
- **Data and models:** 1,000 ImageNet images; Inception-v3, ResNet-50, VGG16, MaxViT-T, ViT-B/16. — [arXiv 2412.19523](https://arxiv.org/html/2412.19523v1)
- **Baselines:** BIG, DeepLIFT, EG, FIG, GIG, IG, MFABA, SG, SM, AGI, AttEXplore. — [arXiv 2412.19523](https://arxiv.org/html/2412.19523v1)
- **Headline numbers (Insertion / Deletion)** — [arXiv 2412.19523](https://arxiv.org/html/2412.19523v1):

  | Model | AttEXplore++ | AttEXplore |
  |---|---|---|
  | Inception-v3 | 0.5335 / 0.0496 | 0.4614 / 0.0288 |
  | ResNet-50 | 0.4377 / 0.0353 | 0.4116 / 0.0310 |
  | MaxViT-T | 0.6368 / 0.1750 | 0.5882 / 0.1293 |

  - AttEXplore++ has worse deletion than AttEXplore on 3 of 5 models.
  - SG gets 0.6432 insertion on MaxViT-T, beating AttEXplore++.
  - The paper claims +7.57% over AttEXplore on average.
- **Code:** an anonymous repo, https://anonymous.4open.science/r/ATTEXPLOREP-8435/. — [arXiv 2412.19523](https://arxiv.org/html/2412.19523v1)

**ISA (Zhu et al., ICML 2024)**
- **How the map is built:** iterative gradient ascent (T1 = 8) plus gradient descent (T2 = 8).
  - It attributes k = 5000 features per round over about ⌈n/k⌉ ≈ 30 rounds, with n = 224×224×3.
  - It removes the least important features first and offsets each round's normalized scores by γ, with scale S. The main setting is learning rate 0.002 and S = 1.1.
  - — [ISA PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhu24a/zhu24a.pdf)
- **Metrics:**
  - Insertion and Deletion, following AGI. Both a per-curve **mean** and a trapezoid **AUC** column are reported.
  - INFD
  - Complexity, counted as forward/backward passes.
  - — [ISA PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhu24a/zhu24a.pdf)
- **Data, models and baselines:** "randomly select 1000 samples from ImageNet" on Inception-v3, ResNet-50 and VGG16. Baselines are IG, Fast-IG, Guided-IG, BIG, SM and AGI. — [ISA PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhu24a/zhu24a.pdf)
- **Headline numbers (Insertion AUC)** — [ISA PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhu24a/zhu24a.pdf):

  | Model | ISA | AGI | BIG | IG |
  |---|---|---|---|---|
  | Inception-v3 | 0.7346 | 0.6256 | 0.4840 | 0.3208 |
  | ResNet-50 | 0.6065 | 0.5136 | — | — |
  | VGG16 | 0.5082 | 0.4304 | — | — |

  - Deletion (mean, Inception-v3): ISA 0.0542 vs GIG 0.0363 and IG 0.0445. ISA is not best on deletion.
- **INFD:** the extracted INFD table lists 139.72, 301.12, 94.65, 17.34, 19.09, 3.36 and **0.56 (ISA)** for one model, in the column order IG, FIG, GIG, BIG, SM, AGI, ISA. A second row lists 87.73 … 0.83. The model-to-row mapping is unclear from the text extraction. — [ISA PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhu24a/zhu24a.pdf)

**LA, Local Attribution (Zhu et al., ACM MM 2024, arXiv 2408.07736)**
- **How the map is built:**
  - Untargeted plus targeted sign-gradient exploration with ε/2 steps, restricted to a local space ε_i = x_i/s with spatial range s = 20.
  - 20 samples are used (30 for MaxViT-T).
  - Code defaults: `--spatial_range 20 --max_iter 20 --samples_number 20`.
  - — [LA arXiv](https://arxiv.org/html/2408.07736), [LA eval.py](https://raw.githubusercontent.com/LMBTough/LA/HEAD/eval.py)
- **Metrics:** Insertion and Deletion only. — [LA arXiv](https://arxiv.org/html/2408.07736)
- **Data and models:** 1,000 random ImageNet images; Inception-v3, ResNet-50, VGG16, MaxViT-T. — [LA arXiv](https://arxiv.org/html/2408.07736)
- **Baselines (11):** AGI, AttEXplore, BIG, DeepLIFT, EG, FIG, GIG, IG, MFABA, SG, SM. — [LA arXiv](https://arxiv.org/html/2408.07736)
- **Headline numbers (Insertion / Deletion)** — [LA arXiv](https://arxiv.org/html/2408.07736):

  | Model | LA | Best baseline |
  |---|---|---|
  | Inception-v3 | 0.5442 / 0.0737 | AttEXplore 0.4432 / 0.0806 |
  | ResNet-50 | 0.5196 / 0.0486 | AGI 0.4148 / 0.0622 |
  | VGG16 | 0.4207 / 0.0432 | AGI 0.3286 / 0.0544 |
  | MaxViT-T | 0.6715 / 0.2333 | AGI 0.5212 / 0.2449 |

  - The abstract claims +38.21% average insertion.
  - Appendix G re-runs under "replicated protocols" and gets different numbers, e.g., LA Inception-v3 insertion 0.646.

**FAMPE (arXiv 2510.03245)**
- **How the map is built:**
  - The AttEXplore integral is used, with frequency-aware perturbations: an FFT, then a low/high-frequency Gaussian mask mixed by α with N(1, σ) modulation.
  - The cutoff radius captures τ = 0.9 of spectral energy.
  - Parameters: η = 0.05, N = 20, σ = 16/255, ε = 48, 10 iterations.
  - α is either fixed per model, or selected per image by a cheap probe that scores 11 α values with a truncated insertion score.
  - — [FAMPE arXiv](https://arxiv.org/html/2510.03245)
- **Metrics:**
  - Insertion (primary) and Deletion (secondary), on a 101-point insertion-fraction grid.
  - Pointing game (peak |attribution| inside any GT box)
  - Energy ratio (attribution mass inside boxes)
  - Paired bootstrap with 10,000 resamples and 95% CIs
  - Cost in forward/backward passes and seconds per image
  - — [FAMPE arXiv](https://arxiv.org/html/2510.03245)
- **Data and models:** 1,000 ImageNet images per architecture; Inception-v3, ResNet-50, VGG-16, MaxViT-T, ViT-B/16. — [FAMPE arXiv](https://arxiv.org/html/2510.03245)
- **Baselines:** IG, DeepLIFT, GIG, AGI, AttEXplore. — [FAMPE arXiv](https://arxiv.org/html/2510.03245)
- **Headline numbers (mean over 5 models, Insertion / Deletion)** — [FAMPE arXiv](https://arxiv.org/html/2510.03245):

  | Method | Mean Insertion | Mean Deletion |
  |---|---|---|
  | AttEXplore | 0.4031 | 0.1411 |
  | FAMPE (fixed α) | 0.4249 | 0.1287 |
  | FAMPE (selected α) | 0.4600 | 0.1231 |
  | AGI | 0.3341 | 0.1558 |
  | IG | 0.2219 | 0.1853 |

  - Pointing game: AttEXplore 0.7536, FAMPE (selected α) 0.7744, random 0.4952.
  - Seconds per image on VGG-16: AGI 1.073, AttEXplore 0.292, FAMPE (fixed α) 0.300.
  - Code: "will be made publicly available upon acceptance."

### Inferences
- Insertion and Deletion AUC on 1,000 ImageNet images is the de facto standard in this family. Any new adversarial-path saliency method would be expected to report at least these, on Inception-v3, ResNet-50 and VGG16, plus a ViT or MaxViT.
- INFD, FPS and pointing game are optional extras.
- All of these papers say Insertion is the primary metric and Deletion is unreliable (Petsiuk et al.). This is convenient for attack-based maps, which often lose on deletion to IG or GIG.

### Gaps
- I did not read ISA's or AttEXplore++'s code. ISA's INFD row-to-model mapping is uncertain.
- MFABA's "AUC" metric and its number of evaluation images are not stated in the paper.

## Q2. What is the exact deletion/insertion protocol (from the code)?

### Takeaway
Every LMBTough repo (MFABA, AttEXplore, LA; ISA follows AGI) and the AGI repo use the same RISE-derived `CausalMetric`:
- **Substrate:** `torch.zeros_like` on [0, 1] images before ImageNet normalization, so removed pixels become **black** and insertion **starts from a black image**. No blur is used, despite the RISE default.
- **Step:** 224 pixels per step, so 224 steps plus the initial point on 224×224 images.
- **Pixel ranking:** by individual pixels sorted by attribution.
- **Tracked output:** the **softmax probability of the model's original predicted (top-1) class**.
- **AUC:** a trapezoid AUC normalized by the number of steps.

### Cited Findings

**MFABA and AttEXplore (`eval.py`)**
- The model is wrapped as `nn.Sequential(Normalize(mean,std), model, Softmax)`. The scripts create `CausalMetric(model, 'del', 224, substrate_fn=torch.zeros_like)` and the same for `'ins'`, evaluated with batch size 100. — [MFABA eval.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/eval.py), [AttEXplore eval.py](https://raw.githubusercontent.com/LMBTough/ATTEXPLORE/HEAD/eval.py)
- Because normalization sits inside the model, the zero substrate means a black image in pixel space. This is my inference from the code.
- The images are a fixed tensor, `data/img_batch.pt`, with labels in `data/label_batch.pt`. Attributions are generated w.r.t. `target_batch`, the label file, but scored on `top = argmax(predictions)`, the model's prediction. — [MFABA eval.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/eval.py), [MFABA generate_attributions.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/generate_attributions.py), [MFABA utils.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/utils.py)
- `HW = 224*224` and `n_steps = (HW + step - 1)//step`, which is 224 with step = 224, so there are 225 evaluations. — [MFABA utils.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/utils.py)
- `auc(arr) = (arr.sum() - arr[0]/2 - arr[-1]/2)/(len(arr)-1)`, applied to the per-step mean over images. — [MFABA utils.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/utils.py)
- **Ranking quirk (MFABA/AttEXplore `evaluate`):**
  - The code sorts the 3×HW attribution **per channel separately**: `exp_batch.reshape(n_samples,3,HW)`, with each channel's own top-224 locations replaced.
  - So each step changes 224 values per channel, but not necessarily at the same spatial pixels.
  - — [MFABA utils.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/utils.py)

**LA (`evaluation.py`)**
- LA flattens all 3×HW values into one ranking and changes 3×224 values per step. The paper says this fixes the earlier per-channel ranking: "the actual evaluation process should treat each input dimension equivalently." — [LA evaluation.py](https://raw.githubusercontent.com/LMBTough/LA/HEAD/evaluation.py), [LA arXiv](https://arxiv.org/html/2408.07736)
- LA again uses `torch.zeros_like`, step 224, the predicted class and softmax, and returns the trapezoid AUC. — [LA eval.py](https://raw.githubusercontent.com/LMBTough/LA/HEAD/eval.py)
- The LA paper's own appendix shows that numbers shift under the different ("replicated") protocols, e.g., LA Inception-v3 insertion 0.544 vs 0.646. — [LA arXiv](https://arxiv.org/html/2408.07736)

**AGI (`evaluator.py`, `evaluation.py`)**
- AGI uses `CausalMetric(model,'del',224, substrate_fn=torch.zeros_like)` and `'ins'` via `single_run`. — [AGI evaluator.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/evaluator.py)
- `single_run` ranks the HW map from `explanation.reshape(-1,HW)` and replaces all 3 channels at the top pixels. — [AGI evaluation.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/evaluation.py)
- The per-image score is **`h.mean()`**, the plain mean of the curve, not the trapezoid `auc()`. The two differ by about the endpoints/(n−1). ISA reports both "mean" and "AUC" columns, which differ by about 0.001–0.002. — [AGI evaluator.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/evaluator.py), [ISA PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhu24a/zhu24a.pdf)
- The tracked class is `c = argmax(pred)` on the clean image, i.e., the softmax probability of the predicted class. — [AGI evaluation.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/evaluation.py)
- A `gkern` blur kernel is defined (from RISE) but not used in the evaluator. — [AGI evaluation.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/evaluation.py)

**What the papers themselves say**
- The AGI paper: "Starting from a blank image, the insertion game successively inserts pixels from highest to lowest attribution scores … the area under the curve (AUC) is then defined as the insertion score." — [AGI paper](https://www.ijcai.org/proceedings/2021/0396.pdf)
- The LA paper says the baseline is "typically" all-black or all-white. — [LA arXiv](https://arxiv.org/html/2408.07736)
- AttEXplore++ and FAMPE do not specify the substrate. FAMPE mentions a 101-point grid, which differs from the 225-point code protocol of earlier works. — [arXiv 2412.19523](https://arxiv.org/html/2412.19523v1), [FAMPE arXiv](https://arxiv.org/html/2510.03245)
- None of the LMBTough or AGI papers state that only correctly classified images are kept. BIG does restrict to correctly classified images, but it does not use insertion/deletion. — [BIG paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2103.11257)

### Inferences
- Numbers in this family are only comparable within the same code protocol. The same method, AGI on Inception-v3, gets very different insertion scores across papers:

  | Paper | AGI insertion, Inception-v3 |
  |---|---|
  | AGI | 0.561 |
  | MFABA | 0.4629 |
  | AttEXplore | 0.4243 |
  | AttEXplore++ | 0.4230 |
  | ISA | 0.6256 |

  Likely causes are different image subsets, the per-channel vs per-pixel ranking, mean vs AUC, and hyperparameters. To compare, re-run baselines under one protocol.
- The black substrate favours methods that highlight bright or high-contrast regions, and it puts out-of-distribution inputs early in the insertion curve.
- Attack-based maps are signed and channel-wise, so whether you use abs, sum or a per-channel ranking materially changes the scores.

### Gaps
- I could not verify how `data/img_batch.pt` (the 1,000 images) was sampled: whether from the validation set, and whether filtered for correct predictions. The repos ship the tensor without a sampling script, as far as I saw.
- I did not verify INFD implementation details (perturbation distribution, number of samples) in the code.

## Q3. Models, datasets, attack hyperparameters and baselines (summary)

### Takeaway
- **Models:** Inception-v3, ResNet-50 and VGG16 (torchvision-pretrained) form the canonical trio, with ViT-B/16 and MaxViT-T added since 2024. AGI used InceptionV3, ResNet152 and VGG19. BIG used standard and robust ResNet-50.
- **Attack budgets:**

  | Method | Budget |
  |---|---|
  | AGI | step 0.05, 20 iterations, 20 classes |
  | MFABA | lr 0.01, ≤50 steps |
  | AttEXplore | ε = 48/255, 10 steps, N = 20 |
  | ISA | 8 + 8 steps, lr 0.002, k = 5000 |
  | LA | s = 20, 20 samples |
  | FAMPE | η = 0.05, ε = 48, 10 steps, N = 20 |
  | BIG | PGD/CW/AutoPGD ensemble, ε up to 1.1 (ℓ2) for standard models, 100 steps |

### Cited Findings
- AGI: InceptionV3, ResNet152, VGG19; baselines SM and IG with a black reference; Guided Backprop in sanity checks. — [AGI paper](https://www.ijcai.org/proceedings/2021/0396.pdf)
- MFABA: ResNet-50, EfficientNet, Inception-v3, VGG16 on CIFAR-10, CIFAR-100 and ImageNet. Baselines are IG, SM, SG, DeepLIFT, BIG and AGI. — [MFABA arXiv](https://arxiv.org/html/2312.13630)
- The MFABA repo evaluates the methods big, mfaba_*, agi, ig, sm and sg on resnet50, inception_v3 and vgg16 (`eval_all.sh`). The seed is 3407. — [MFABA eval.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/eval.py)
- AttEXplore's eval script also supports guided_ig, fast_ig, eg and MFABA variants built on other attacks (pgd, difgsm, tifgsm, mifgsm, sinifgsm, naa, ssa). This foreshadows AttEXplore+/++. — [AttEXplore eval.py](https://raw.githubusercontent.com/LMBTough/ATTEXPLORE/HEAD/eval.py)
- The per-paper models and baselines are listed in Q1. — [AttEXplore PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf), [LA arXiv](https://arxiv.org/html/2408.07736), [FAMPE arXiv](https://arxiv.org/html/2510.03245), [ISA PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhu24a/zhu24a.pdf)

### Inferences
- Grad-CAM is a baseline only in AttEXplore, and it is strong there: 0.4496 insertion on Inception-v3 and 0.3169 on VGG16, nearly matching AttEXplore on VGG16. Later papers drop it.
- Guided IG appears in AttEXplore (as GIG), ISA, LA and FAMPE. It typically has very low deletion but low insertion.

### Gaps
- Exact torchvision weight versions are not stated (the code uses `pretrained=True`, i.e. V1 weights).

## Q4. Code availability and what the code reveals

### Takeaway
Code is public for AGI, BIG, MFABA, AttEXplore, ISA and LA. AttEXplore++ has an anonymous repo; FAMPE has none yet. The code reveals four things the papers omit:
- the black (zero) substrate
- the 224-pixel step
- predicted-class softmax tracking
- the per-channel vs flattened ranking inconsistency, plus the mean-vs-AUC difference

### Cited Findings
- AGI: https://github.com/pd90506/AGI. — [AGI paper](https://www.ijcai.org/proceedings/2021/0396.pdf)
- BIG: https://github.com/zifanw/boundary (library: boundary/attributions.py, core.py, with example notebooks). — [BIG arXiv abs](https://arxiv.org/abs/2103.11257)
- MFABA: https://github.com/LMBTough/MFABA. — [MFABA arXiv](https://arxiv.org/html/2312.13630)
- AttEXplore: https://github.com/LMBTough/ATTEXPLORE. — [AttEXplore PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)
- ISA: https://github.com/LMBTough/ISA. — [ISA PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhu24a/zhu24a.pdf)
- LA: https://github.com/LMBTough/LA. — [LA arXiv](https://arxiv.org/html/2408.07736)
- AttEXplore++: https://anonymous.4open.science/r/ATTEXPLOREP-8435/. — [arXiv 2412.19523](https://arxiv.org/html/2412.19523v1)
- FAMPE: no code; "will be made publicly available upon acceptance." — [FAMPE arXiv](https://arxiv.org/html/2510.03245)
- Protocol details revealed by the code are cited in Q2. — [MFABA utils.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/utils.py), [LA evaluation.py](https://raw.githubusercontent.com/LMBTough/LA/HEAD/evaluation.py), [AGI evaluator.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/evaluator.py)

### Inferences
- The simplest way to be comparable with this literature is to reuse LMBTough's `CausalMetric`: zero substrate, step 224, predicted-class softmax, trapezoid AUC. Then state explicitly whether ranking is per-pixel (summed or abs over channels) or flattened over 3×HW.

### Gaps
- I did not inspect BIG's repo for evaluation scripts. It appears to be a library without a localization-metric evaluation script, but this is unverified.

## Q5. Papers using the raw adversarial perturbation |x_adv − x| (or an accumulated perturbation) as the saliency map

### Takeaway
- AGI's reference implementation effectively accumulates per-step deltas along the attack path. Its `pgd_step` returns `c_delta`, the cumulative delta, which is summed over target classes as the heatmap. AGI thus sits very close to "perturbation as saliency."
- Elliott et al. (CVPR 2021, "Perceptual Ball") explicitly use regularized adversarial perturbations as explanations. They evaluate with weak localization, insertion/deletion and pointing game.
- I found no paper in this family that evaluates plain |x_adv − x| from an unregularized PGD attack as a baseline.

### Cited Findings
- In the AGI code, `pgd_step` accumulates `c_delta += delta`, the step returned by `fgsm_step` using gradients of the target-class and original-class probabilities. `test()` sums these deltas over the chosen false classes into `adv_ex`, which is saved as the saliency `sal`. — [AGI_quantitive.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/AGI_quantitive.py), [AGI utils.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/utils.py)
  - The delta from `fgsm_step` is presumably gradient-weighted, per the AGI integral. I did not read `fgsm_step`'s body, so this is uncertain.
- "Explaining Classifiers using Adversarial Perturbations on the Perceptual Ball" (Elliott, Law, Russell; CVPR 2021) regularizes adversarial perturbations with a perceptual loss. This gives "semi-sparse alterations that highlight objects and regions of interest while leaving the background unaltered." It is evaluated on weak localization, insertion/deletion and pointing game. — [arXiv 1912.09405](https://arxiv.org/abs/1912.09405)
- Related but inverse use: Nieradzik et al. (arXiv 2411.14946) use adversarial perturbations to **evaluate** attribution maps instead of pixel insertion/deletion, arguing that insertion/deletion suffers from distribution shift. They find SmoothGrad best among 16 maps. — [arXiv 2411.14946](https://arxiv.org/html/2411.14946v1); details only from search snippets, not verified

### Inferences
- If you evaluate |x_adv − x| from a latent/PGD attack as saliency, the natural comparators are AGI (accumulated attack-path deltas), BIG, MFABA and AttEXplore under the AGI/LMBTough `CausalMetric` protocol.
- Bounding-box metrics (BIG's Loc/EG, or pointing game as in FAMPE and Elliott et al.) complement insertion/deletion.

### Gaps
- I did not fetch the Perceptual Ball full text, so its datasets, models and numbers are missing.
- I did not find DeepFool-based saliency papers in this search budget.
- Guided IG (Kapishnikov et al., CVPR 2021) is not attack-based, so it is covered only as a baseline.
