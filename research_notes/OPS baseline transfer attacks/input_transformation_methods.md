# Input-transformation baselines in OPS Table 1: SIA, DeCoWA, BSR, L2T

Sources read in full: the four arXiv PDFs (converted with pdftotext), the OPS CVPR 2025 PDF, and the TransferAttack implementations `transferattack/input_transformation/{sia,decowa,bsr,l2t}.py` and README (main branch, fetched 2026-11-24). All four methods are MI-FGSM with a different input transformation: ε=16/255, T=10, α=1.6/255, μ=1, CE loss, L∞, sign step. OPS also runs the baselines through TransferAttack.

Short links used below:
- SIA paper: https://arxiv.org/abs/2309.14700 · code: https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/sia.py
- BSR paper: https://arxiv.org/abs/2308.10299 · code: https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/bsr.py
- DeCoWA paper: https://arxiv.org/abs/2402.03951 · code: https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/decowa.py
- L2T paper: https://arxiv.org/abs/2405.14077 · code: https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/l2t.py
- TransferAttack README (ResNet-50 surrogate results table): https://github.com/Trustworthy-AI-Group/TransferAttack
- OPS paper: https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf

## Q1. What exactly is each transformation, and what are the defaults?

### Takeaway
SIA and BSR split the image into blocks. SIA applies a random op to each block in place. BSR shuffles the blocks and rotates them by a small angle. DeCoWA warps the whole image with a thin-plate-spline (TPS) elastic deformation, and first adjusts the warp by one gradient step so that it lowers the loss. L2T samples chains of K=2 ops from a pool of about 100 parameterised ops, using a categorical policy that it updates online by gradient ascent on the loss. For SIA, BSR and DeCoWA, the paper defaults and the TransferAttack defaults differ. OPS says it uses "the parameter settings… in their respective papers" but runs TransferAttack, so which defaults it actually used is uncertain.

### Cited Findings

**SIA (Structure Invariant Attack, Wang, Zhang & Zhang, ICCV 2023)**
- How it works: the image is "randomly split into s × s blocks", and SIA "applies a random image transformation onto each image block". The paper defines the "structure of image" as "the relative relation between each anchor point" (block centres). The block layout stays in place, so the structure is preserved — [SIA paper](https://arxiv.org/abs/2309.14700)
- Paper op pool (10 ops, Appendix A):
  - VShift / HShift: roll the block by a random length.
  - VFlip / HFlip.
  - Rotate: 180° only, "to avoid dropping some pixels".
  - Scale: multiply by α∈(0,1).
  - Add Noise: "uniform noise r ∈ [0,1]", then clip.
  - Resize: down and back up, bilinear.
  - DCT: zero "the top 40% highest frequency".
  - Dropout: "mask 10% pixels" — [SIA paper](https://arxiv.org/abs/2309.14700)
- Paper defaults: "SIA sets the splitting number s = 3 and number of transformed images for gradient calculation N = 20", with MI-FGSM ε=16, T=10, α=1.6, μ=1 — [SIA paper](https://arxiv.org/abs/2309.14700)
- TransferAttack code differs from the paper:
  - It has only 7 ops (`vertical_shift, horizontal_shift, vertical_flip, horizontal_flip, rotate180, scale, add_noise`). Resize, DCT and Dropout are missing.
  - Add-noise is `uniform_(-16/255,16/255)`, not U[0,1].
  - Scale is `torch.rand(1)[0] * x`.
  - Block cut positions are drawn at random (`np.random.choice(range(1,h), num_block-1)`), so the blocks are unequal.
  - Defaults are `num_scale=20, num_block=3`. The docstring "Official arguments" says `num_scale=10`, which contradicts the code default.
  - Source: [sia.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/sia.py)
- L2T's appendix describes SIA as "choosing from seven transformation candidates", while its footnote lists ten. So there is ambiguity in the literature about which pool SIA uses — [L2T paper](https://arxiv.org/abs/2405.14077)

**BSR (Block Shuffle and Rotation, Wang et al., CVPR 2024)**
- How it works: T(x, n, τ) "randomly splits the image into n × n blocks followed by the random shuffling of these blocks… each block is independently rotated by an angle within the range of −τ ≤ β ≤ τ". Rotated-out pixels are cropped and the gaps are zero-filled — [BSR paper](https://arxiv.org/abs/2308.10299)
- Paper defaults: "Our BSR splits the image into 2 × 2 blocks with the maximum rotation angle τ = 24° and calculates the gradients on N = 20 transformed images" — [BSR paper](https://arxiv.org/abs/2308.10299)
- Ablations (Inc-v3 surrogate):
  - n: n=1 (rotation only) is the worst, and n>3 adds too much variance. They chose n=2.
  - N: N=5 already beats MI-FGSM, and results are stable for N>20.
  - τ: tested from 6° to 180°, with 24° the best. Shuffle-only (BS) and rotate-only (BR) each beat MI-FGSM, and the combination is best — [BSR paper](https://arxiv.org/abs/2308.10299)
- TransferAttack code differs from the paper:
  - `num_block=3` (3×3, not the paper's 2×2) and `num_scale=20`.
  - Rotation is `T.RandomRotation(degrees=(-24, 24), bilinear)`.
  - The image is first split into strips along a random axis and the strips are shuffled. Each strip is rotated and then split and shuffled along the other axis. So rotation is applied per strip, not per block.
  - Strip lengths come from `np.random.uniform(2, size=n)`, which draws from [1,2), so the strips are roughly balanced (up to a 2:1 ratio).
  - Source: [bsr.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/bsr.py)
- The per-strip behaviour and the [1,2) range are my reading of the code, not documented.

**DeCoWA (Deformation-Constrained Warping Attack, Lin, Luo et al., AAAI 2024)**
- Vanilla Warping Transformation (VWT):
  - Original control points O∈R^{M×2} are perturbed to P = O + ξ, with ξ drawn from a uniform distribution.
  - TPS interpolation functions Φx, Φy are fitted to the two point sets, and the image is resampled: T_v(x)[m,n] = x[m+Φx(m), n+Φy(n)] — [DeCoWA paper](https://arxiv.org/abs/2402.03951)
- Deformation-Constrained Warping (DeCoW): "a reverse optimization": ξ̂ = ξ − β·∇_ξ L(S(T_v(x_adv; ξ)), y). The warp is pushed toward lower loss so that it does not destroy global semantics.
- The overall objective is max over δ (‖δ‖∞ ≤ ε) of min over ξ of L — [DeCoWA paper](https://arxiv.org/abs/2402.03951)
- Paper defaults: "the number of DeCoW as N = 15, the number of control points is M = 9, learning rate β = 0.02", plus MI-FGSM ε=16, T=10, α=1.6, μ=1 — [DeCoWA paper](https://arxiv.org/abs/2402.03951)
- TransferAttack code:
  - Defaults are `mesh_width=3, mesh_height=3, rho=0.01, num_warping=20, noise_scale=2`.
  - The noise is `(rand([h-2, w-2, 2]) - 0.5) * noise_scale`, and only interior points are perturbed (`mod[1:h-1, 1:w-1] = noise_map`). With a 3×3 mesh, that is just the centre control point, displaced by U(−1,1) in the normalised [−1,1] grid.
  - There is one inner descent step per warp (`for _ in range(1)`).
  - Resampling uses `torch.grid_sampler_2d` (bilinear, zero padding).
  - Source: [decowa.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/decowa.py)
- Two of these points are my reading of the code: that only the single centre point moves, and that its displacement can be up to half the image width.

**L2T (Learning to Transform, Zhu et al., CVPR 2024)**
- How it works: the paper defines a trajectory T = (φ1,…,φT) with one transformation per iteration. Each φ is a chain of K ops sampled from a distribution p over M ops, with P(φ) = ∏ p_ok.
- The bi-level objective is p* = argmax_p E_{φ∼p}[L(f(φ(x̃_adv)), y)], where x̃_adv = argmax E_{φ∼p}[L(f(φ(x_adv)), y)]. It is approximated in one step: p* ≈ p + ρ·g_p — [L2T paper](https://arxiv.org/abs/2405.14077)
- Pool: "ten categories of transformations. Each category contains ten specific operations with different parameters". The categories are:
  - rotate (36°…360°)
  - scale (1/2^i, i=1..10)
  - resize/crop (0…0.9)
  - pad/DIM (sizes 246.5…347.2)
  - mask (4…121 blocks)
  - translate (10…100 px)
  - shuffle/BSR (4…121 blocks)
  - spectrum/S²IM (ρ 0.1…1.0)
  - mixup/Admix (strength 0.2 and 0.4 × count 1–5)
  - Appendix A.2 skips item (7). The code fills that slot with IDE dropout.
  - Source: [L2T paper](https://arxiv.org/abs/2405.14077)
- Paper defaults: "the number of operations as 2, the number of samples as 10, and the learning rate ρ as 0.01". The ablation on L, however, says "we suggest the number of samples set to 20", and the paper also says K "should be moderately settled as 2" — [L2T paper](https://arxiv.org/abs/2405.14077)
- TransferAttack code:
  - `op_list` has 98 entries (its comments say 0–100):
    - identity
    - rotate(30…300°, 5 sub-angles each)
    - sim(1..10)
    - dim(1.1..1.55)
    - blockshuffle(3..12 blocks, 10 copies)
    - admix(1..5 × 0.2/0.4, ×3 scales)
    - ide (dropout lists)
    - masked(2..11)
    - ssm(ρ 0.1..0.9, 10 spectra)
    - crop(0.1..0.9, 5 copies)
    - affine translate(0.5..0.9)
  - `ops_num = 2`, `learning_rate = 0.01`, `num_scale=3` chains per iteration (docstring: "Official arguments … num_scale=3").
  - The policy logits are initialised to zeros, i.e. a uniform policy. The paper's algorithm says "p ∼ N(0,1)".
  - Source: [l2t.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/l2t.py)

### Inferences
- In TransferAttack, each L2T "op" is itself multi-copy. rotate gives 5, blockshuffle 10, admix(5,·) 15, ssm 10, and so on. By my count from the code, an op averages about 5.8 copies. A 2-op chain therefore averages about 34 images, and 3 chains give about 100 images per iteration under the uniform policy, up to 3×225 in the worst case. This explains why OPS had to run L2T at batch size 2.
- In the code, SIA's noise op (±16/255) is effectively a second perturbation-scale noise. Its scale op (U(0,1) on each block) is the block-wise generalisation of SIM.

### Gaps
- I did not check the authors' original repos (xiaosen-wang/SIT, LinQinLiang/DeCoWA, the BSR/L2T author code) for their exact defaults. Only the papers and TransferAttack were read.
- It is not confirmed whether OPS used the paper or TransferAttack defaults (e.g. BSR 2×2 vs 3×3, DeCoWA N=15 vs 20).

## Q2. Samples per iteration, gradient aggregation, and compute cost

### Takeaway
All four methods take a plain mean of input-gradients over the transformed copies. They then L1-normalise the mean into MI-FGSM momentum and take a sign step. SIA and BSR each use a single batched forward/backward on 20 copies. DeCoWA needs about 2× the backprops (a warp-refinement backward plus an attack backward for each of its 20 warps), run sequentially. L2T's cost depends on which ops it samples and is the most memory-hungry.

### Cited Findings
- SIA: "Calculating the average gradient on X: ḡ = (1/N) Σ ∇x J(x_i, y)", then g_{t+1} = μ g_t + ḡ/‖ḡ‖₁ and a sign step. N=20 was chosen because "When N > 20, increasing N can only introduce computation cost without performance improvement" — [SIA paper](https://arxiv.org/abs/2309.14700)
- SIA's own motivation is about cost: "DIM utilizes single image, SIM adopts 5 images, while the SOTA Admix/SSA takes 15/20 images" — [SIA paper](https://arxiv.org/abs/2309.14700)
- BSR: ḡ = (1/N) Σ ∇ J(T(x_adv, n, τ), y) (Eq. 6), with N=20. The averaging is needed because the transform "cannot guarantee that all transformed images are correctly classified (∼86.8% on Inc-v3)" — [BSR paper](https://arxiv.org/abs/2308.10299)
- DeCoWA: ḡ = (1/N) Σ_j ∇ L(S(T_dc(x_adv; ξ̂_j)), y) (Eq. 14), where every sample first needs its own ξ update — [DeCoWA paper](https://arxiv.org/abs/2402.03951)
- In the DeCoWA code, each warp in a Python loop runs `update_noise_map` (forward + backward with respect to ξ through the TPS and the model), then a second forward + backward with respect to δ. The batch size is B, not B·N, so there are 2N = 40 sequential backprops per iteration — [decowa.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/decowa.py)
- In the SIA and BSR code, `transform` concatenates `num_scale` = 20 copies into one batch, with a single backward per iteration — [sia.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/sia.py), [bsr.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/bsr.py)
- L2T algorithm: ḡ = (1/L) Σ_l ∇ L(φ_l(x_adv), y).
- In the L2T code, loss = (1/num_scale) Σ_i loss_i, where each loss_i is the mean CE over that chain's copies. There is one backward with respect to δ, and a second `autograd.grad` with respect to the policy logits — [l2t.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/l2t.py)
- OPS measured cost: "Due to memory constraints, we set the batch size for L2T to 2, and correspondingly, scaling up its memory usage by a factor of 16."
  - OPS Fig. 2 plots ASR on ViT against runtime, on a log scale from 10 s to 1000 s, with disk size showing memory (1/10/100 GB). DeCoWA, L2T, BSR and SIA all sit in the expensive region. Exact per-method seconds are only readable from the figure.
  - OPS counts its own cost as T·(N_p·N_e + 1) backprops.
  - Source: [OPS paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)

### Inferences
- Backprops per iteration, at default settings:
  - SIA and BSR: about 20 copies, one batched pass.
  - DeCoWA: 40 sequential passes at batch B.
  - L2T: roughly 100 copies in one pass, varying with the sampled ops.
  - OPS (10,5,5): 26 passes per iteration.
- On a per-backprop basis, the user's OPS 5×4 setting (21 per iteration) is in the same range as SIA and BSR.

### Gaps
- None of the four papers report wall-clock time in a form I could extract. SIA, BSR and DeCoWA only discuss cost qualitatively. The OPS Fig. 2 positions could not be read numerically from the text.

## Q3. How they relate to DIM/TIM/SIM/Admix and to each other, why DeCoWA does well on ViTs, and reported results

### Takeaway
All four extend the "average gradients over diverse but label-preserving views" idea behind DIM, TIM, SIM and Admix. SIA makes the transform local (per block). BSR breaks the spatial relations between blocks. DeCoWA uses non-rigid local geometry with a worst-case-for-the-attacker constraint. L2T turns the classic transforms into a searchable pool. DeCoWA's strength on ViTs comes, per its authors, from diversifying local shape and contours. This keeps the perturbation from relying on the CNN-specific local texture cues that ViTs ignore. In OPS Table 1 (ResNet-18 surrogate), DeCoWA has the best ViT ASR among the baselines (56.1% vs 51.6% for L2T, 42.5% for SIA, 41.1% for BSR).

### Cited Findings
**Authors' rationales**
- SIA:
  - Its "Assumption 1" is: "Without harming the semantic information, the more diverse the transformed image is, the better transferability". It supports this with LPIPS: DIM/TIM/SIM/Admix/SSA with higher transfer show lower similarity.
  - Global scaling (SIM) "changes its intensity uniformly… resulting in limited diverse images". Per-block ops add diversity while keeping the "structure of image".
  - An ablation applying the ops globally s×s times ("SIA_r") is consistently worse than block-wise SIA.
  - Source: [SIA paper](https://arxiv.org/abs/2309.14700)
- SIA ablations (ResNet-18 surrogate):
  - MI-FGSM averages 59.7% ASR. A single op type per block already gives at least 67.3% (DCT is the weakest).
  - Removing any one op lowers ASR. s=3 is best: larger s "introduces more variance to the gradient".
  - Source: [SIA paper](https://arxiv.org/abs/2309.14700)
- BSR:
  - Grad-CAM attention heatmaps of adversarial examples differ between the surrogate and the target. An ensemble would average over many heatmaps.
  - Shuffling and rotating blocks breaks the "intrinsic relationships" of the object, so a single model produces diverse heatmaps. "Strengthening the consistency of heatmaps (harder) helps result in consistent attention across models (easier)".
  - The authors chose shuffling over masking, because masking "leads to a loss of information… rendering the gradient meaningless for the masked block".
  - Source: [BSR paper](https://arxiv.org/abs/2308.10299)
- DeCoWA:
  - Toy experiments: as patches are blurred, ResNet-50 accuracy drops while DeiT-B is robust. ResNet-50 can still classify from a single tiled patch. They conclude that "CNN models frequently overfit to local patterns".
  - Citing the literature: CNN convolutions act as high-pass filters and attention as low-pass, and "ViTs… have a stronger bias to object shape than CNNs".
  - Prior transforms (SI, Admix, S²I) "primarily focused on global contents, neglecting… diverse local regions". Elastic deformation "can adjust the local shape and contents", so the surrogate "has a tendency to rely on invariant features (i.e., global features)".
  - Grad-CAM shows that DeCoW makes ResNet-50 attend to wider object regions, "like the way of ViT-B/16".
  - Source: [DeCoWA paper](https://arxiv.org/abs/2402.03951)
- L2T:
  - "Some combination of transformations can cause damage", and the best transformation varies by image and by iteration. A greedy-best op in iteration 1 (shuffle) is not optimal in a two-step trajectory, and more transforms do not monotonically help.
  - Hence a dynamic, learned trajectory. The authors also note "BSR performs to be the strongest baseline on ResNet-18. However, the BSR cannot remain efficient when the surrogate model is changed to Swin or PiT".
  - Source: [L2T paper](https://arxiv.org/abs/2405.14077)

**Reported results with a ResNet surrogate**
- OPS Table 1 (ResNet-18 surrogate, TransferAttack, 1000 ImageNet images; ASR % on R-101 / RNeXt-50 / DN-121 / ViT / PiT / Visformer / Swin):

  | Method | R-101 | RNeXt-50 | DN-121 | ViT | PiT | Visformer | Swin |
  |---|---|---|---|---|---|---|---|
  | SIA | 86.4 | 89.9 | 99.3 | 42.5 | 59.1 | 77.2 | 76.7 |
  | DeCoWA | 84.8 | 88.0 | 98.7 | 56.1 | 65.2 | 79.8 | 79.8 |
  | BSR | 85.1 | 88.4 | 98.6 | 41.1 | 58.1 | 76.1 | 75.6 |
  | L2T | 88.6 | 90.0 | 98.5 | 51.6 | 64.7 | 79.5 | 79.9 |
  | OPS(10,5,5) | 88.8 | 90.3 | 98.6 | 58.7 | 68.1 | 81.4 | 82.1 |
  | OPS(10,10,10) | 94.8 | 95.6 | 99.7 | 71.2 | 77.1 | 88.7 | 89.9 |

  Source: [OPS paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- OPS Table 2 (defenses, ResNet-18 surrogate; Inc-v3ens3 / Inc-v3ens4 / IncRes-v2ens / R50 fast-2px / fast-4px / RS / HGD / NRP):
  - SIA: 87.5 / 87.4 / 78.5 / 46.2 / 44.4 / 35.3 / 86.9 / 57.3
  - DeCoWA: 79.5 / 77.5 / 64.7 / 37.0 / 38.9 / 28.7 / 80.3 / 52.3
  - BSR: 77.3 / 76.7 / 62.8 / 36.9 / 38.6 / 27.1 / 78.7 / 48.2
  - L2T: 86.7 / 87.1 / 76.7 / 44.1 / 43.0 / 33.6 / 87.6 / 62.2
  - OPS(10,5,5): 89.9 / 91.4 / 85.0 / 51.1 / 47.1 / 42.7 / 90.6 / 69.7
  - Source: [OPS paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- TransferAttack README, **ResNet-50 surrogate** (the user's surrogate). ε=16/255, T=10, MI-FGSM base. Columns are R-50 (white-box) / VGG-16 / MobileNet-v2 / Inc-v3 / ViT / PiT / Visformer / Swin / AT / HGD / RS / NRP / DiffPure:

  | Method | R-50 | VGG-16 | MNv2 | Inc-v3 | ViT | PiT | Visf | Swin | AT | HGD | RS | NRP | DiffPure |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | MI-FGSM | 99.9 | 57.9 | 53.4 | 37.4 | 14.5 | 22.5 | 26.2 | 28.1 | 40.6 | 17.9 | 27.4 | 58.5 | 13.3 |
  | DIM | 98.7 | 71.0 | 66.2 | 57.1 | 27.5 | 39.7 | 49.5 | 45.3 | 41.4 | 42.0 | 28.8 | 58.3 | 19.9 |
  | TIM | 97.8 | 57.9 | 46.9 | 38.9 | 15.3 | 16.5 | 23.2 | 19.0 | 41.7 | 25.4 | 32.5 | 56.6 | 32.3 |
  | SIM | 100.0 | 70.2 | 64.4 | 52.1 | 24.5 | 36.9 | 48.1 | 43.5 | 40.8 | 35.6 | 28.3 | 60.3 | 17.7 |
  | Admix | 100.0 | 79.9 | 77.7 | 67.7 | 32.5 | 49.3 | 62.5 | 58.2 | 41.8 | 50.7 | 30.1 | 65.1 | 20.7 |
  | SIA | 99.4 | 94.3 | 92.7 | 83.1 | 50.0 | 76.7 | 86.5 | 83.6 | 44.0 | 79.5 | 32.1 | 74.9 | 27.8 |
  | DeCowA | 92.6 | 98.7 | 97.7 | 94.2 | 59.8 | 63.9 | 82.6 | 75.6 | 50.5 | 90.1 | 43.1 | 77.5 | 41.3 |
  | L2T | 99.5 | 95.1 | 94.2 | 90.7 | 63.2 | 80.6 | 88.0 | 86.4 | 48.6 | 85.5 | 39.6 | 80.2 | 42.1 |
  | BSR | 99.0 | 96.8 | 95.6 | 90.8 | 54.3 | 79.9 | 89.3 | 84.7 | 44.8 | 84.7 | 33.2 | 76.3 | 32.4 |

  Source: [TransferAttack README](https://github.com/Trustworthy-AI-Group/TransferAttack)
- DeCoWA paper, ResNet-50 surrogate. These are **accuracy** numbers (lower is better), on 8 ViTs, average:
  - DIM 48.23, TIM 61.60, SIM 47.82, Admix 36.21, S²IM 28.84, **DeCoWA 21.99** (clean 93.69). ViT-B/16 accuracy is 37.90 with DeCoWA vs 40.60 with S²IM.
  - On CNNs, R-101 / VGG19 / DN121 / EfficientNet accuracy is DeCoWA 5.4 / 6.8 / 3.9 / 7.8 vs Admix 5.8 / 16.4 / 8.4 / 17.1.
  - Source: [DeCoWA paper](https://arxiv.org/abs/2402.03951)
- L2T paper Table 2 (ResNet-18 surrogate, ASR %; Res-101 / NeXt-50 / DN-121 / Inc-v3 / Inc-v4 / ViT / PiT / Visformer / Swin / average over 10 models):
  - L2T: 99.3 / 99.2 / 99.6 / 96.9 / 97.4 / 63.7 / 71.1 / 86.6 / 86.0 / 90.0
  - BSR: 95.8 / 96.6 / 98.1 / 88.9 / 90.2 / 46.1 / 58.7 / 77.7 / 77.6 / 83.0
  - SIA: 96.5 / 97.1 / 98.6 / 90.0 / 89.2 / 44.4 / 56.8 / 74.3 / 76.0 / 82.3
  - Admix: 71.9 average. DIM: 69.6 average.
  - DeCoWA is not in L2T's baselines.
  - Source: [L2T paper](https://arxiv.org/abs/2405.14077)
- BSR paper (Inc-v3/Inc-v4/IncRes-v2/Res-101 surrogates, no ResNet-50 or ViT targets): BSR averages 93.8% on standard models ("at least 6.5%" over Admix) and 56.2% on adversarially trained models (11.0% over PAM) — [BSR paper](https://arxiv.org/abs/2308.10299)
- SIA paper single-model results (ResNet-18 and others) are given only as bar charts (Fig. 3). I took no exact numbers from them — [SIA paper](https://arxiv.org/abs/2309.14700)

### Inferences
- The family tree, in my reading:
  - SIA: SIM's scale, TIM's shift (as a roll), flips and noise, all made per-block.
  - BSR: block shuffle (RLFAT, cited by BSR) plus small-angle rotation. It is related to SIA (both use blocks), but it moves blocks around instead of keeping them in place.
  - DeCoWA: a smooth, non-rigid geometric generalisation of DIM's rigid resize-and-pad, plus an inner minimisation like adversarial or robust augmentation.
  - L2T: a meta-method whose pool contains DIM, SIM, Admix, TIM, BSR-shuffle, S²IM, Masked and IDE.
- One pattern in the README holds only on the ResNet-50 surrogate: DeCoWA has the lowest white-box ASR (92.6%) but the highest transfer to VGG, MobileNet, Inc-v3, AT, HGD and RS. That fits the min-over-ξ step deliberately making the surrogate's job harder, which acts as a regulariser against over-fitting the surrogate.
- On the ResNet-50 surrogate, L2T beats DeCoWA on ViT (63.2 vs 59.8). On ResNet-18 in OPS, DeCoWA beats L2T (56.1 vs 51.6). So "DeCoWA is best on ViT" depends on the surrogate, the code version and the batch size (OPS ran L2T at batch 2, which may also weaken L2T's in-batch Admix).
- A plausible extra reason DeCoWA helps on ViTs, not stated by its authors (speculation): smooth warps move content across the 16×16 patch-grid boundaries. This could discourage perturbations that line up with CNN-specific high-frequency or local cues. Block methods (SIA, BSR) instead create hard block seams.

### Gaps
- No source gives a controlled head-to-head of all four methods on a ResNet-50 surrogate except the TransferAttack README. That table has no error bars, and its code version may differ from the one OPS used.
- The L2T "Rand vs L2T" table (Table 1) has 10 surrogate column headers but 9 values per row in the extracted text. The row values are Rand 43–65% vs L2T 79–96%, with the paper stating a minimum gap of 31.12 points. I could not reliably map the values to surrogates.

## Q4. How does L2T learn the transformation policy?

### Takeaway
L2T keeps a softmax policy over the op pool and learns it **online, per batch, during the 10 attack iterations**. There is no pre-training and no held-out data. At each iteration it samples L chains of K=2 ops, updates δ with the averaged gradient, then takes one gradient-ascent step (ρ=0.01) on the policy so that loss-increasing ops become more likely. This is a one-step approximation of a bi-level "maximise the loss of the adversarial example under the policy" problem, framed as reinforcement-learning-like trajectory search.

### Cited Findings
- Objective: p* = argmax_p E_{φ∼p}[L(f(φ(x̃_adv)), y)] subject to x̃_adv = argmax_x E_{φ∼p}[L(f(φ(x_adv)), y)]. "Following [27], we adopt an one-step optimization strategy: p* ≈ p + ρ·g_p" — [L2T paper](https://arxiv.org/abs/2405.14077)
- Gradient: g_ok = Σ_l L(f(φ_l(x_adv)), y) · ∂P(φ_l)/∂p_ok, with P(φ) = ∏ p_ok. The authors describe this as "inspired to take a reinforcement learning-based approach". Algorithm 1 is titled "Gradient policy for optimal augmentation search" — [L2T paper](https://arxiv.org/abs/2405.14077)
- Code implementation:
  - `aug_param = zeros(98)`, a softmax over the logits.
  - `select_op` samples `torch.multinomial(prob, 2, replacement=True)`.
  - `trace_prob` returns the product of the probabilities.
  - `aug_loss = Σ_i P(φ_i)·loss_i / num_scale`, then `aug_param += 0.01 * grad(aug_loss, aug_param)`.
  - The δ update uses a plain mean of the chain losses.
  - The policy is re-initialised on every `forward` call, i.e. per batch of images, and is shared across the batch.
  - Source: [l2t.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/l2t.py)
- Learning vs random: random op selection ("Rand") is much worse, by at least 31.12 points per the text. Moving from K=1 to K=2 raises average ASR from 80.89% to 88.98%, and K≥3 adds only 2.29%. Increasing L from 1 to 20 raises ASR from 75.7% to 91.1%, with only +1.5% beyond 20.
  - Removing the scale category costs 23.5%. Removing mixup or translation costs only 3.1%.
  - With more iterations, L2T keeps improving (89.47% at T=10 to 94.77% later), while Admix plateaus around 71%.
  - Source: [L2T paper](https://arxiv.org/abs/2405.14077)
- L2T also beats the learned-transformation baselines that need a trained network: AutoMA (average 78.6), ATTA (40.9) and AITL (80.7), vs L2T 90.0 on the ResNet-18 surrogate — [L2T paper](https://arxiv.org/abs/2405.14077)

### Inferences
- The code's update is ∇ of Σ P(φ)·L, not the REINFORCE estimator Σ L·∇log P(φ). In my reading this makes the step size scale with P(φ), so already-probable ops get reinforced more strongly (rich-get-richer). The losses are also not baselined.
- With only 10 iterations and ρ=0.01 on the logits, the policy probably moves only modestly from uniform. Some of L2T's gain may therefore come from the large, diverse pool itself, and not from the learning. This is unverified: the Rand ablation argues against it, but Rand's exact protocol (whether it uses the same pool and copies) is not fully specified.

### Gaps
- The paper does not say which loss baseline or variance reduction is used (none in the code). It also does not report how peaked the learned policy becomes, or which ops dominate for a ResNet surrogate.

## Q5. Which transformations could go into the user's OPS operator pool or be applied to the decoded image?

The user's attack: SD-VAE latent z → decoder → image → ResNet-50, with a CW margin loss, an in-loop L∞ 16/255 bound, OPS 5×4 averaging over noised neighbours × random operator chains, and Adam on z.

### Takeaway
All four transformations are differentiable image-space ops (roll, flip, rot90, scale, noise, grid-sample rotation and TPS warp). Each can be applied to the decoded image D(z) inside the OPS chain, with gradients flowing through the decoder to z. In order of expected value per cost, with the ViT gap in mind: a cheap random TPS warp (DeCoWA without the inner step), then BSR-style shuffle+rotate, then SIA's block-wise ops. An L2T-style learned logit vector over the OPS operator pool adds almost no backprop cost.

### Cited Findings
- The OPS image operator pool P_b consists of "(1) commonly used data augmentation transformations, (2) scale scaling used in SIM, and (3) random resizing and padding used in DIM", with order list K=[1,2,3,4] and radius list R=[0.5…3.0]×ε, N_e = N_p = 5 by default. OPS notes that "most operators are not as effective as DIM", and that with small N_p it may fail to sample DIM — [OPS paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- L2T's ablation shows the scale category is the most important (−23.5% if removed) — [L2T paper](https://arxiv.org/abs/2405.14077)
- All SIA and BSR ops in TransferAttack are pure tensor ops (`roll`, `flip`, `rot90`, multiply, add noise, `split/cat`, `T.RandomRotation` on tensors), and DeCoWA uses `torch.grid_sampler_2d` with a TPS grid. All are autograd-compatible with respect to the input — [sia.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/sia.py), [bsr.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/bsr.py), [decowa.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/input_transformation/decowa.py)

### Inferences
- **Where to apply.** Apply the transforms to the decoded, L∞-projected image just before the classifier, not to the latent. Spatial ops on the 4×64×64 SD latent (8× downsampled) would map to coarse 8-px blocks after decoding, and the decoder is not equivariant to flips, scaling or noise in latent space.
  - If the user decodes once per iteration and batches all OPS copies, the extra ops cost only classifier forward/backward (ResNet-50), not decoder backward, as long as the losses are summed before one backward through the decoder.
- **DeCoWA-lite (TPS warp) as an OPS operator.** This is the most promising option for the ViT gap. Random VWT (with no inner ξ step) costs nothing extra in backprops.
  - The full DeCoW inner step doubles backprops. Under the CW margin loss, the inner "minimise loss over ξ" would use the same margin, or CE as in the original.
  - Use a smaller displacement than TransferAttack's U(−1,1) centre shift, since OPS already stacks chains of up to 4 ops.
  - Keeping the user's random noised neighbours and adding a warp is close to DeCoWA's min-max story without the inner step.
- **BSR shuffle+rotate** (n=2 or 3, τ=24°) and **SIA block ops** (s=3; roll/flip/rot180/scale(0,1)/noise ±16/255) are drop-in operators.
  - Caveat: chaining them with other OPS ops at order up to 4 may push the views out of distribution. Both papers found that too much disruption (BSR n>3, τ>24°; SIA s>3) hurts. A sensible choice is a cap on order when a block op is included, or treating a block op as one "order unit".
- **L2T-style learning of OPS operator probabilities.** Keep a logit per operator (or per operator category). After each iteration, raise the logits of operators whose sampled chains gave a higher loss. This uses loss values OPS already computes, so it needs no extra backprops.
  - Caveat for the CW margin loss with κ: once a copy saturates at κ, its loss carries no signal. Use the unclamped margin (or CE) as the policy reward.
  - Use REINFORCE with a mean-loss baseline rather than the ∇(P·L) form of the TransferAttack code.
- **Admix-style ops** in L2T's and OPS's pools mix images within the batch (`x[randperm]`). With batch size 1 this degenerates to self-mixing. It would need a pool of other-class images.
- **Avoid SIA's DCT/dropout and L2T's ssm** if the decoded image is meant to stay natural-looking. These are only views for the gradient and are not applied to the output, so they do not affect stealth. They do add hard-coded 224-px assumptions (`ssm` uses `randn(..., 3, 224, 224)` and `.cuda()`) that would break at other resolutions.

### Gaps
- No published work tests these transforms inside a latent or VAE-decoded attack, so their benefit on top of OPS in the user's pipeline is unknown and needs an ablation.
- The interaction with Adam (versus sign-MI-FGSM, which all four papers use) is untested in the sources.
