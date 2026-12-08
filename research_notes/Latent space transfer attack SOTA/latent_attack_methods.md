# Latent-space / latent-transformation transfer attacks: re-implementation catalogue (ImageNet, as of Nov 2026)

Scope note: this extends `research_notes/Generative transfer attack SOTA/latent_space_attacks.md` and `diffusion_based_attacks.md`. The paths given in the assignment (`research_notes/latent_space_attacks.md`, `research_notes/diffusion_based_attacks.md`) do not exist; I read the copies in the `Generative transfer attack SOTA/` subfolder. Headline numbers (ASR tables, FID, runtimes) already recorded there are not repeated unless needed. New here: (a) full hyperparameters read from the paper PDFs, (b) the published **LTA paper (arXiv 2603.06311)**, which the earlier notes skipped and which is the closest prior art to the user's method, (c) Latent Magic, SD-NAE, DiffAttack-X, ScoreAdv.

Provenance: [PDF] = read by me from arXiv PDF text (pdftotext). [REPO] = read from a GitHub README. [SNIPPET] = search-result text only. Greek symbols were lost in some PDF extractions (TRAIL), so some loss weights are missing; those are listed under Gaps.

## Q1. Which papers optimize or transform a generative latent for transferable adversarial images, and what exactly do they do (pipeline, hyperparameters, cost, code)?

### Takeaway
The family has three latent types: (1) the **SD-VAE latent optimized directly**, with no diffusion U-Net (LTA 2026, Latent Magic 2023). This is the user's setting, and LTA reports by far the highest transfer numbers in the family (RN-50 surrogate, 9-target average ASR 89.9). (2) The **DDIM-inverted diffusion latent x_t / z_T** optimized through the denoiser (DiffAttack, ACA, APA, IDATA, DiffAttack-X; TRAIL additionally fine-tunes the U-Net). (3) **Condition embeddings** such as text tokens (SD-NAE, optional in APA). DiffAttack reports that this route transfers poorly. Only LTA and Latent Magic avoid the U-Net, so they cost 38 s/image or less. The diffusion-latent methods cost 30-125 s/image.

### Cited Findings

**A. LTA, Latent Transfer Attack (Shaar, Shaulov, Tur, Chechik, Shwartz-Ziv; arXiv 2603.06311, 6 Mar 2026).** This is the closest prior art to the user's project, which uses the same name. [PDF] — [arXiv](https://arxiv.org/abs/2603.06311)
- Pipeline: z0 = Enc(x). Optimize z with Adam. x_adv = Dec(z). The loss minimized is L(z) = −E_{t∼T} CE(f(t(Dec(z))), y) + λ_ε · (1/|x|) Σ_i ReLU(|x_adv,i − x_i| − ε). This is a **soft** pixel L-inf penalty that compares against the clean x, not against Dec(z0). There is no projection. The authors argue that "clipping in pixel space and re-encoding would not preserve the latent structure" — [arXiv 2603.06311](https://arxiv.org/pdf/2603.06311)
- Hyperparameters (Sec 4.1): ε=16/255. Adam lr 0.1. T=150 steps. EOT with K=4 transforms per step: random resize in [224, 288], random interpolation kernel, near-center crop with up to 8 px jitter. λ_ε=10.0. Every N=10 steps a Gaussian smoothing is applied to Δz=z−z0 (3×3 depthwise kernel, σ=0.5), then z ← z0 + G∗Δz. Encode/decode at 256×256 with the **SD v1.5 VAE**. Loss is **CE** (not CW). One fixed seed. — [arXiv 2603.06311](https://arxiv.org/pdf/2603.06311)
- Data and models: an "ImageNet-compatible" set of 1,000 PNGs from ImageNet val. Surrogates RN50, RN152, VGG16. Targets RN50, RN152, VGG16, MNv2, IncV3, ViT-B/16, PiT-B, Visformer-S, Swin-T. Defenses AT, HGD, RS, NRP, DiffPure (the same target and defense list as the TransferAttack benchmark). Baselines: P2FA, BFA, MFAA, ANDA, GI-FGSM, ILPD, DiffAttack, run with official code. — [arXiv 2603.06311](https://arxiv.org/pdf/2603.06311)
- Transfer results, RN-50 surrogate, Table 1 (ASR; order RN50*/RN152/VGG16/MNv2/IncV3/ViT-B/PiT-B/Visf-S/Swin-T/Avg):
  - LTA: 100.0/96.3/92.8/91.4/82.9/71.3/91.1/92.1/91.4/**89.9**
  - P2FA (best baseline): 100.0/98.8/98.2/97.8/83.1/39.4/65.5/85.1/82.5/83.4
  - BFA: ViT 49.5, avg 82.7
  - DiffAttack: 92.7/51.0/50.6/51.5/47.0/29.4/43.7/46.6/47.7/51.1
  - Averages with other surrogates: RN152 → LTA 92.4 vs P2FA 90.6; VGG16 → LTA 98.4 vs ILPD 79.3.
  - Defense averages: LTA 70.8 / 74.0 / 87.5 vs best baseline 47.9 / 53.5 / 53.2. With RN-50, LTA scores HGD 91.3, NRP 77.3, DiffPure 63.9.
  - Note that P2FA beats LTA on all CNN targets. LTA's average advantage comes from the ViT-family targets.
  — [arXiv 2603.06311](https://arxiv.org/pdf/2603.06311)
- Image quality, ablation Table 3 (RN-50; Avg ASR / PSNR / SSIM / LPIPS / FID):
  - VAE enc→dec only: 10.2 / 25.98 / 0.8425 / 0.118 / 34.6
  - Z-Opt: 96.8 / 19.87 / 0.614 / 0.369 / 122.1
  - Z-Opt+ε: 96.5 / 20.24 / 0.624 / 0.363 / 119.9
  - Z-Opt+E: 98.1 / 19.31 / 0.589 / 0.387 / 129.9
  - Z-Opt+S: 82.0 / 22.98 / 0.767 / 0.204 / 85.0
  - Z-Opt+E+S: 90.3 / 22.06 / 0.739 / 0.237 / 97.7
  - Z-Opt+E+ε: 98.2 / 19.76 / 0.601 / 0.381 / 128.0
  - Full LTA (E+ε+S): 89.9 / 22.26 / 0.7415 / 0.2346 / 96.9
  - Sweeps: steps 50→200 gives ASR 79.5→~92.6 while LPIPS rises 0.197→0.241. Smoothing σ 0.3→1.2 gives ASR 97.8→82.3. ε from 4/255 to 32/255 leaves ASR almost flat (about 89-90) — [arXiv 2603.06311](https://arxiv.org/pdf/2603.06311) (Table 3; Figs 5, 7, 8)
- Runtime (V100-32GB, batch 1, s/image): GI-FGSM 0.53, ANDA 1.59, MFAA 1.80, BFA 2.15, ILPD 4.89, P2FA 22.71, **LTA 38.14**, DiffAttack 68.42 — [arXiv 2603.06311](https://arxiv.org/pdf/2603.06311) (Table 5)
- User study (8 participants, 50 images per method; fooling rate = fraction judged "original"): clean 91.5%, DiffAttack 57.0%, GI-FGSM 19.2%, LTA 19.0%, P2FA 11.5% — [arXiv 2603.06311](https://arxiv.org/pdf/2603.06311)
- The PDF text contains no code URL (my grep for "github" found only reference entries).

**B. Latent Magic (Zheng et al., arXiv 2305.12906, May 2023).** A plain SD-VAE latent attack. [PDF] — [arXiv](https://arxiv.org/abs/2305.12906)
- SD **v2.0** VAE. z=E(x), then gradient ascent z ← z + lr·∇_z CE(F(D(z))). There is no budget, no EOT and no smoothing. 30 iterations, lr=5e-3, on 1,000 random ImageNet-1k val images. Surrogates and targets: ConvNeXt-B, ResNet-101, FocalNet-B, ViT-B. Pixel baselines (PGD 50 iterations, FGSM) used L-inf < 10. Proposes an SSIM-based "SDM" metric. Results are given as top-1 accuracy. A weak workshop-style paper, but it is the earliest SD-VAE-latent attack — [arXiv 2305.12906](https://arxiv.org/pdf/2305.12906)

**C. DiffAttack (Chen et al.; TPAMI 47(2):961-977, 2024 per LTA's reference list; arXiv 2305.08192).** [PDF] — [arXiv](https://arxiv.org/pdf/2305.08192). Code: [github.com/WindVChen/DiffAttack](https://github.com/WindVChen/DiffAttack)
- Pipeline: SD (the repo default is `stabilityai/stable-diffusion-2-base`, per the DiffAttack-X README, which copies DiffAttack's config — [REPO](https://github.com/Achestnut00/Diffattack-X)). DDIM sampler with 20 steps. 5 DDIM-inversion steps of the clean image, so the inversion sits "at the back of the denoising process". Null-text optimization of the unconditional embeddings (Mokady et al.) for an accurate initial reconstruction. The optimized variable is the inverted latent x_t. The output is x' = Denoise∘…∘Denoise(x_t), and gradients flow through all 5 denoise steps.
- Loss: L = α·L_attack + β·L_transfer + γ·L_structure, with α=10, β=10000, γ=100.
  - L_attack = −CE(G(x'), y).
  - L_transfer = Var(mean of cross-attention maps between pixels and the caption C over all denoising steps). C is the ground-truth class name, or the surrogate's prediction. Minimizing the variance spreads attention evenly, which "deceives" SD, acting as an implicit ensemble.
  - L_structure = ||S_t − S_t(fix)||², where S are self-attention maps, matched to a fixed unperturbed copy at every denoising step.
- Settings: guidance scale 0 in inversion and 2.5 in denoising. AdamW with lr 1e-2 for 30 iterations. Resolution 224×224. One RTX 3090.
- Ablations: prompt guidance matters for transfer. DDIM step count "impacts a lot both transferability and imperceptibility". Raising α beyond 10 gives negligible gain. Perturbing the text embedding instead of the latent "would be hard to work on the other black-box models" (App. C).
— [arXiv 2305.08192](https://arxiv.org/pdf/2305.08192) (Sec 3, Sec 4.1, App. O)

**D. ACA, Content-based Unrestricted Adversarial Attack (Chen, Li, Wu, Jiang et al., arXiv 2305.10665; NeurIPS 2023 venue not re-verified).** [PDF] — [arXiv](https://arxiv.org/pdf/2305.10665)
- SD v1.4. DDIM with T=50. BLIP-2 auto-prompts.
- Image Latent Mapping: null-text inversion. For each t, update the unconditional embedding ∅_t ← ∅_t − ζ∇||z*_{t−1} − z_{t−1}(z̄_t, t, C, ∅_t)||², with N_i=10 iterations per step, ζ=0.01, CFG w=7.5.
- Adversarial Latent Optimization: perturb the noise latent z̄_T by δ, with ||δ||∞ ≤ κ=0.1 **in latent space** (not pixel space). MI-FGSM in latent space: g_k = μ g_{k−1} + ∇/||∇||₁ with μ=1, then δ_k = Π_κ(δ_{k−1} + η·sign(g_k)) with η=0.04, for N_a=10 iterations.
- Skip gradient: instead of backpropagating through 50 denoising steps, set ∂z0/∂z_T ≈ constant ρ = 1/√ᾱ_T ≈ 14.58, so ∇_{z_T} L ≈ ρ·∂L/∂z̄0. This costs one VAE-decoder plus classifier backward per iteration.
- Differentiable boundary processing ϱ(x): x inside [0,1]; tanh(1000x)/10000 below 0; tanh(1000(x−1))/10000 above 1 (the extracted text prints 10001 in the second denominator).
- β=0.1 (the role was not captured in my extract). A100. Cost 125 s/image, of which ILM and ALO are each about 50%.
— [arXiv 2305.10665](https://arxiv.org/pdf/2305.10665) (Alg. 1, Eqs 9-13, Sec 4.1)

**E. APA, Adversary Preferences Alignment (Jiang, Chen et al., NeurIPS 2025 per earlier notes; arXiv 2506.01511).** Code: [github.com/deep-kaixun/APA](https://github.com/deep-kaixun/APA). [PDF] — [arXiv](https://arxiv.org/pdf/2506.01511)
- SD v1.5. Stage 1, visual-consistency alignment: fine-tune LoRA Δθ on the single image with the reward R_s = E_{t,ε}[−||ε − ε_{θ+Δθ}(z_t,t,c)||²] (the standard denoising loss on that image), so that noise added to z_T still reproduces the image.
- Stage 2, attack: DDIM-invert to z_T. The trajectory-level attack is m_tr = m_tr + g_tr/||g_tr||₁ and z_T = Π_{z_T0+ε_a}(z_T + μ·sgn(m_tr)), with **ε_a=0.4 (latent L-inf ball)**, μ=0.04, N=10 iterations. The gradient comes from a skip gradient (APA-SG, T=50) or full gradient checkpointing (APA-GC, T=10).
- Step-level guidance in the last T_a=10 steps: ε̂ = ε − √(1−ᾱ_t)·∇_{z_t}R_a, with step-level momentum. The classifier input is a blend z_in = √(1−ᾱ_t)·z0 + (1−√(1−ᾱ_t))·z0_t, which weights the clean latent more at large t.
- "Diffusion augmentation": x_t0 = ϱ((D(z0_t) + D(z̄0))/2), where ϱ is random padding, resizing and brightness. g_tr is averaged over all T steps.
- R_a = CE loss. The authors chose CE over logit or margin losses, citing reward hacking.
- The paper states that stronger transforms (**SIA**, Wang et al. ICCV 2023) "can further boost performance".
— [arXiv 2506.01511](https://arxiv.org/pdf/2506.01511) (Sec 3-4.1)

**F. TRAIL (Xue et al., arXiv 2505.16166, May 2025).** [PDF] — [arXiv](https://arxiv.org/pdf/2505.16166)
- SD v2.0. Test-time adaptation: fine-tune **U-Net weights** for N=100 iterations at lr 1e-5, with loss λ·L_adv(DM(x), y) + μ·L_dis. L_adv = −CE and L_dis = (1/N)||x − DM(x)||_F (MSE). The weight values were lost in extraction.
- Generation: add noise to z0 for t*=8 of T=80 steps (SDEdit-style), then denoise with the adapted U-Net plus classifier guidance G_t on the one-step x̂0 prediction at each step.
- One-step backprop trick: denoise without gradients down to a random t_r, then predict z0 in one step and backpropagate only through that step.
- RTX 3090. No code URL found.
— [arXiv 2505.16166](https://arxiv.org/pdf/2505.16166) (Sec 3.2-3.4, Implementation Details)

**G. IDATA (Pan, Huang et al., ACM MM 2026; arXiv 2608.08734).** Code: [github.com/colourful-pan/IDATA](https://github.com/colourful-pan/IDATA). The settings below come from the earlier notes, re-checked against the PDF text.
- SD v2.0, DDIM T=50. Perturbation injected at τ=20.
- The perturbation is added only to the **Haar-DWT low-frequency band** of the latent (LFCM).
- An invertible coupling makes backpropagation through the denoising chain constant-memory (37.9 → 13.1 GB).
- 20 iterations, step 0.01, momentum 1, λ=2.
— [arXiv 2608.08734](https://arxiv.org/pdf/2608.08734)

**H. DiffAttack-X (Applied Intelligence, 2025).** Code: [github.com/Achestnut00/Diffattack-X](https://github.com/Achestnut00/Diffattack-X). [REPO]
- Built on DiffAttack with SD 2.0 base. Adds bi-level routing attention and a **focal loss** (emphasizes small objects), plus group squeeze-and-excitation and self-attention structure preservation and an "adaptive MSE" loss.
- The README gives no hyperparameter values. The paper itself was not read (the Springer page redirected to a login).
- Abstract claims: +5.4% across 11 black-box scenarios and +10.3% on 4 adversarially trained models over prior methods.
— [README](https://github.com/Achestnut00/Diffattack-X); [Springer](https://link.springer.com/article/10.1007/s10489-025-06957-6)

**I. Diff-PGD (Xue et al., NeurIPS 2023; arXiv 2305.16494).** Code: [github.com/xavihart/Diff-PGD](https://github.com/xavihart/Diff-PGD). [PDF]
- A **pixel**-space variable with a pixel-diffusion purifier; not a latent attack.
- Each PGD iteration: noise x_t to step K (K = 0.1-0.3T; with DDIM, T=1000, K=100, Ts=40, Ks=4, or Ks=2 in the runs), run the SDEdit reverse steps R, take the gradient of l(f(x_0^t)) through the denoiser, then x ← Π_{x,ε}(x + η·sign(g)).
- ε=16/255, η=2/255, n=10 iterations. Returns both x_n and the purified x_n0. About 7 s/image on an A6000.
— [arXiv 2305.16494](https://arxiv.org/pdf/2305.16494) (Alg. 1, App. D)

**J. SD-NAE (Lin et al., ICLR 2024 Tiny Paper; arXiv 2311.12981).** Code: [github.com/linyueqian/SD-NAE](https://github.com/linyueqian/SD-NAE). [PDF]
- Generates new images rather than attacking a source image. Optimizes only the **class token embedding** of the prompt in SD, guided by the ResNet-50 loss, with a constraint on the size of the embedding perturbation.
- Fooling rate 43.5% (white-box ResNet-50) over 200 optimizations, vs 14.0% for the Song et al. 2018 AC-GAN latent baseline. Not a transfer paper.
— [arXiv 2311.12981](https://arxiv.org/pdf/2311.12981)

**K. Others seen (pipeline only, less relevant).**
- ScoreAdv (arXiv 2507.06078): a **targeted** attack using pixel Guided Diffusion (ADM), T=1000. Adversarial guidance at each step plus a ScoreCAM-saliency reference-image blend. 1,000 ImageNet val images, 10 targets — [arXiv 2507.06078](https://arxiv.org/pdf/2507.06078)
- VENOM (arXiv 2501.07922): text-driven generation with adaptive adversarial guidance and momentum (best FID at momentum 0.5). Reports FID, SSIM, LPIPS, IS, TReS, CLIP — [arXiv 2501.07922](https://arxiv.org/pdf/2501.07922)
- AdvAD (NeurIPS 2024): code at [github.com/XianguiKang/AdvAD](https://github.com/XianguiKang/AdvAD) — [arXiv 2503.09124](https://arxiv.org/pdf/2503.09124)
- HAM (AAAI-26, Wang, Wang, Wen, Wang, pp. 10421-10429): refines the adversarial latent across all intermediate denoising states rather than one fixed latent. Its PDF download returned an HTML page to my client; no details were extracted — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/38013)

### Inferences
- For the user's comparison table, LTA (2603.06311) is the must-have baseline. It shares the model (SD-1.5 VAE), optimizer (Adam lr 0.1, 150 steps), ε=16/255, smoothing every 10 steps, target list and defenses. The user's code looks like a variant of it with these differences: CW margin instead of CE; a hard tanh re-parametrization anchored on Dec(z0) instead of a soft ReLU penalty anchored on x; OPS gradient averaging instead of a resize/interp/crop EOT.
- The strongest *diffusion-latent* methods by reported transfer are TRAIL (75.1), APA-GC (88.0 on ACA's protocol) and IDATA (62.7 on DiffAttack's protocol). All are unrestricted and run on different target sets. On LTA's own protocol, DiffAttack averages only 51.1, much lower than in its own paper.

### Gaps
- No public LTA code URL was found in the paper text.
- HAM, ObjectAdv and DiffAttack-X full texts were not accessible. APA's appendix (LoRA rank, steps, runtime) is not in the arXiv text I parsed. TRAIL's λ/μ values were lost in extraction.

## Q2. Which methods enforce an L-inf ball (like ε=16/255) vs unrestricted, and how do they report quality?

### Takeaway
None of the latent attacks puts a hard pixel-space L-inf constraint on the final image. LTA's soft penalty demonstrably lets images exceed 16/255: its reported PSNR of 22.26 dB is below the ≥24.05 dB that any 16/255 L-inf perturbation must have. The user's hard tanh bound is therefore a stricter threat model than every published latent attack. Comparisons against LTA's published numbers would favor LTA unless LTA is re-run with a hard clip.

### Cited Findings
- **LTA**: soft pixel L-inf penalty, λ=10, measured against the clean x. Reports PSNR/SSIM/LPIPS/FID. The full method gets PSNR 22.26 and SSIM 0.74; plain VAE reconstruction already gets only PSNR 25.98 and SSIM 0.84. ASR is nearly unchanged from ε=4/255 to ε=32/255 — [arXiv 2603.06311](https://arxiv.org/pdf/2603.06311) (Table 3, Fig 8)
- **ACA**: L-inf κ=0.1 on the *latent* z_T, not on pixels. Quality is reported with no-reference IQA (NIMA, HyperIQA, MUSIQ, TReS) — [arXiv 2305.10665](https://arxiv.org/pdf/2305.10665)
- **APA**: latent L-inf ε_a=0.4 around z_T0. Reports LPIPS and SSIM — [arXiv 2506.01511](https://arxiv.org/pdf/2506.01511)
- **DiffAttack**: unrestricted. Reports FID and LPIPS — [arXiv 2305.08192](https://arxiv.org/pdf/2305.08192)
- **TRAIL**: unrestricted, with an MSE distance loss — [arXiv 2505.16166](https://arxiv.org/pdf/2505.16166)
- **IDATA**: unrestricted, low-frequency latent band only. Reports FID and LPIPS — [arXiv 2608.08734](https://arxiv.org/pdf/2608.08734)
- **Diff-PGD**: hard pixel ε=16/255, but in pixel space — [arXiv 2305.16494](https://arxiv.org/pdf/2305.16494)
- **Latent Magic**: unconstrained latent ascent. SSIM-based metric — [arXiv 2305.12906](https://arxiv.org/pdf/2305.12906)

### Inferences
- Why PSNR 22.26 means the budget was exceeded: if ||δ||∞ ≤ 16/255, then MSE ≤ (16/255)², so PSNR ≥ 20·log10(255/16) ≈ 24.05 dB. LTA's full-method PSNR of 22.26 dB, and 19.3-20.2 dB for the variants with the ε penalty, are therefore impossible under a true 16/255 bound. The mean violation must be substantial.
- The flat ASR from 4/255 to 32/255 points the same way: the soft penalty barely constrains the attack.
- Part of the gap is the VAE's own reconstruction error. LTA's penalty is relative to x, and Dec(Enc(x)) alone has PSNR 25.98. Even so, a reconstruction error that large would itself be penalized by λ.
- The user's x0 + ε·tanh((D(z)−D(z0))/ε) guarantees |x_adv − x0| < ε exactly and removes the VAE reconstruction error from the image. To compare fairly, the user should (i) report LTA re-run with the same hard bound or a final clip to x±ε, and (ii) report PSNR alongside ASR, so that LTA's "89.9" is not compared with an image that is actually inside the ball.

### Gaps
- No paper reports the actual L-inf of the final LTA images. The inference above rests on the PSNR bound arithmetic.

## Q3. Concrete tricks from these papers that the user could add

### Takeaway
The tricks with direct evidence fall into three groups: (i) stronger or other input transforms on the decoded image (LTA EOT, APA diffusion augmentation plus SIA); (ii) frequency or structure regularizers on the latent (LTA smoothing, IDATA low-frequency DWT band, DiffAttack self-attention loss); (iii) normalized-gradient momentum on the latent (ACA, APA, IDATA). The user already has (i) via OPS and part of (ii) via smoothing.

### Cited Findings
- **EOT on the decoded image** (resize 224-288, random interpolation, crop jitter ≤8 px, K=4) is "the main driver of transfer": Z-Opt 96.8 → Z-Opt+E 98.1 ASR, and Z-Opt+S 82.0 → Z-Opt+E+S 90.3 — [arXiv 2603.06311](https://arxiv.org/pdf/2603.06311)
- **Latent Gaussian smoothing trades transfer for quality.** σ 0.3→1.2 drops ASR 97.8→82.3 while FID improves 125.5→77.4. Kernel size 3/5/7 is insensitive — [arXiv 2603.06311](https://arxiv.org/pdf/2603.06311) (Figs 6-7)
- **More steps**: 50→200 steps raises ASR and also LPIPS (0.197→0.241) — [arXiv 2603.06311](https://arxiv.org/pdf/2603.06311)
- **Momentum with an L1-normalized gradient plus sign step on the latent** (μ=1; η=0.04): ACA's ablation lists momentum (MO) and differentiable boundary processing (DBP) as gains — [arXiv 2305.10665](https://arxiv.org/pdf/2305.10665); APA likewise at trajectory and step level — [arXiv 2506.01511](https://arxiv.org/pdf/2506.01511)
- **Differentiable range clamp** ϱ, a tanh soft-clip outside [0,1], so the decoded image stays valid without zeroed gradients — [arXiv 2305.10665](https://arxiv.org/pdf/2305.10665)
- **Low-frequency-only latent perturbation** (Haar DWT LL band of the latent) improves FID/LPIPS and transfer in IDATA (ablation: LFCM lowers LPIPS 0.162→0.143, per earlier notes) — [arXiv 2608.08734](https://arxiv.org/pdf/2608.08734)
- **Attention-based losses**: a cross-attention variance loss (β=10000) for transfer and a self-attention structure loss (γ=100) for fidelity. Both need the SD U-Net, so they do not apply to a VAE-only pipeline — [arXiv 2305.08192](https://arxiv.org/pdf/2305.08192)
- **Mixing augmented views of intermediate predictions** ("diffusion augmentation": average of the step-level and final decode, plus pad, resize and brightness), plus the remark that SIA-type transforms help further — [arXiv 2506.01511](https://arxiv.org/pdf/2506.01511)
- **Loss choice**: every surveyed method uses CE (LTA, DiffAttack, APA, TRAIL, Latent Magic), except DiffAttack-X, which uses a focal loss. APA justifies CE to avoid reward hacking. No paper in this family tests a CW margin loss — [arXiv 2506.01511](https://arxiv.org/pdf/2506.01511); [README](https://github.com/Achestnut00/Diffattack-X)
- **Noise-level choice** (for diffusion variants): shallow inversion works best. DiffAttack uses 5 of 20 steps; TRAIL uses t*=8 of 80; IDATA injects at τ=20 of 50. Deeper inversion distorts content, shallower leaves no attack room — [arXiv 2305.08192](https://arxiv.org/pdf/2305.08192); [arXiv 2505.16166](https://arxiv.org/pdf/2505.16166)

### Inferences
- Cheap additions for the user's VAE pipeline, roughly in order of expected value:
  1. Combine OPS with LTA's resolution EOT (random resize 224-288 and interpolation). OPS operates on a fixed resolution, while the VAE outputs 256×256.
  2. Use MI-style normalized-gradient momentum or ACA's sign update in latent space instead of plain Adam, as an ablation. LTA reports Adam beat SGD-momentum, but did not test sign-momentum.
  3. Perturb only the DWT LL band of Δz, as in IDATA, or as an alternative to periodic smoothing.
  4. Add a SIA/BSR-style block transform on the decoded image, following APA's remark.
- Losses that need the U-Net (cross- or self-attention) are not transferable to a VAE-only pipeline without adding SD inference, which would cost 30-70 s more per image.

### Gaps
- No paper isolates CW margin vs CE in a latent attack, or hard vs soft pixel constraints for VAE-latent optimization. These are open ablations for the user.
- None of these papers compares against OPS (CVPR 2025), even though OPS is the strongest pixel baseline in the TransferAttack table (ViT 90.6% from RN-50) per the earlier notes.
