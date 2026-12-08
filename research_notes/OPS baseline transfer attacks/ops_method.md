# OPS: "Boosting Adversarial Transferability through Augmentation in Hypothesis Space" (Guo et al., CVPR 2025)

Primary sources used (all read in full):
- Paper, CVF open access: [CVPR 2025 PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf) (pp. 19175-19185)
- Supplementary (Appendix.pdf plus 3DTAB code, in a zip): [CVPR 2025 supplemental zip](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Guo_Boosting_Adversarial_Transferability_CVPR_2025_supplemental.zip)
- Official code: [the-full/OPS](https://github.com/the-full/OPS), specifically [TransferAttack/transferattack/input_transformation/ops.py](https://raw.githubusercontent.com/the-full/OPS/main/TransferAttack/transferattack/input_transformation/ops.py) and the `run_exp_*.sh` scripts
- TransferAttack benchmark port: [Trustworthy-AI-Group/TransferAttack ops.py](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/transferattack/input_transformation/ops.py) and its [README results table](https://github.com/Trustworthy-AI-Group/TransferAttack)
- I found no arXiv version. The search turned up only the CVF, CVPR-virtual, dblp and mlanthology pages.

## Q1. Conceptual argument: "augmentation in hypothesis space" and operator perturbation

### Takeaway
OPS treats transferability as the mirror image of generalization. Data augmentation fills in the sample space around the training data. OPS instead does "model augmentation": it fills in a neighbourhood of the surrogate in hypothesis (function) space. Sampling functions directly is intractable, so OPS builds neighbouring models in two cheap ways. One composes the surrogate with an input-transformation operator, f∘op. The other shifts its input by a fixed random perturbation, f(x+δ). It then maximizes the expected loss over these neighbours. This is a stochastic optimization problem, and OPS solves it with MI-FGSM. The authors argue for "gradient diversity", not "input diversity". Flatness is never mentioned explicitly. The perturbation neighbours are justified by a Lipschitz bound, not a flat-minima argument.

### Cited Findings
- Framing (Fig. 1): generalization means a model overfitting its training data, and the goal is to enlarge the model's generalizable region in sample space. Transferability means an example overfitting the surrogate, and the goal is to enlarge the example's "transferable region in hypothesis space". The authors ask: "Can we perform 'model augmentation' on the surrogate model to improve transferability?" — [Paper §1, Fig. 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- The transfer objective is argmax over x_adv of E_{f_i∈V}[J(f_i(x_adv), y)] over the unknown target set V (Eq. 3). The paper likens this to few-shot learning, where augmentation is the standard fix — [Paper §3.1](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- Hypothesis-space topology (§3.2). Define the functional F(h) = ∫ J(h(x), y) p(x) dx and the pseudo-metric d(h1, h2) = |F(h1) − F(h2)|, with open balls B_r(h). Appendix Theorem 1 proves that these balls induce a topology. Surrogate and targets all classify well, so all lie in H = {h | F(h) < a}, which gives V ⊂ B_a(f_θ). The ideal objective is then the expectation of J over h ∈ B_a(f_θ) (Eq. 4) — [Paper §3.2](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf); [Appendix A.1](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Guo_Boosting_Adversarial_Transferability_CVPR_2025_supplemental.zip)
- Two surrogates for sampling that ball: (1) operator sampling, f' = f_θ ∘ op (§3.3); (2) perturbation sampling, f'(x) = f_θ(x+δ) (§3.4). Perturbations are kept separate from operators because they have "better properties". Appendix Theorem 2: if f_θ is C_f-Lipschitz and J is C_J-Lipschitz, then d(f_θ, f') ≤ C_J·C_f·‖δ‖. Noised copies are therefore provably close neighbours. — [Paper §3.4](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf); [Appendix A.1, Theorem 2](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Guo_Boosting_Adversarial_Transferability_CVPR_2025_supplemental.zip)
- Operators are admitted to the basic set P_b only if they barely change the surrogate. The criterion is d(f_θ, f_θ∘op) < 2 for images, estimated on the 1,000 attack images; for point clouds it is < 0.05 — [Appendix A.3](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Guo_Boosting_Adversarial_Transferability_CVPR_2025_supplemental.zip)
- Final objective (Eq. 8): argmax over x_adv of E_{(D,P)} E_{(δ,op)∈D×P}[ J(f_θ(op(x_adv + δ)), y) ], solved with MI — [Paper §3.5](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- How OPS differs from input-transformation (IT) methods. OPS "neither aims to enhance input diversity nor customizes transformations for individual samples. Instead, it emphasizes gradient diversity by randomly selecting transformations in each iteration" — [Paper §2.1](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf). The appendix names two IT weaknesses: (1) input expansion inflates the computational graph and GPU memory; (2) "gradient coupling of similar operators", where many ITs are the same transform with different parameters and so give near-identical gradients. OPS mixes operator types and draws one random operator per gradient. The authors compare this to the shuffle in ACE, which yields "gradient decoupling" — [Appendix A.2](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Guo_Boosting_Adversarial_Transferability_CVPR_2025_supplemental.zip)

### Inferences
- The noised-neighbour term is effectively a VMI/GRA/PGN-style neighbourhood average, except that the noise is large (up to 3ε) and is composed with operators. Its effect resembles smoothing the loss and favouring flat regions, but the paper justifies it only through the Lipschitz neighbour argument and never uses "flatness" for OPS itself. Flatness appears only when describing RAP and PGN in related work.
- The hypothesis-space argument is mainly motivation. d is a pseudo-metric on expected loss, so models with equal average loss are at distance 0. The claim V ⊂ B_a(f_θ) is a definitional observation, not a statement that transforms reproduce the behaviour of other architectures.

### Gaps
- The paper gives no flatness or sharpness analysis (no loss-landscape plots, no Hessian measures) for OPS.

## Q2. Exact algorithm, pseudo code, notation and defaults

### Takeaway
At each of T MI-FGSM iterations, OPS averages Ne·Np + 1 gradients: the clean-surrogate gradient plus Np operator-chain gradients for each of Ne noised neighbours. It then takes a standard L1-normalized momentum and sign step. The paper writes the configuration as OPS(T, Np, Ne), where T is the number of iterations and the other two are the operator and perturbation sample counts. The cost is T·(Np·Ne + 1) backward passes. All headline configurations use Np = Ne, so the order of the second and third arguments does not matter in practice.

### Cited Findings
- **Algorithm 1 (verbatim structure).** Inputs: x_ori, y, ε, T, μ, K_list, R_list, Np (number of operator samples), Ne (number of perturbation samples).
  ```
  α = ε/T, m0 = 0, Δ0 = 0
  for i = 0..T-1:
      ḡ = ∇x J(f(x_ori + Δi), y)                 # the clean surrogate gradient is always included
      initialize perturbation set D (Eq. 7)
      for δ in S(D, Ne):
          initialize operator set P (Eq. 6)      # resampled for every neighbour
          for op in S(P, Np):
              ḡ += ∇x J(f(op(x_ori + Δi + δ)), y)
      ḡ = ḡ / (Ne·Np + 1)
      m_{i+1} = μ·m_i + ḡ/‖ḡ‖1                   # MI-FGSM momentum (the extracted text garbles this line)
      Δ_{i+1} = Δ_i + Clip_ε{α·Sign(m_{i+1})}
  return x_ori + Δ_T
  ```
  — [Paper, Algorithm 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf). Note: the extracted line 12 reads "m_{i+1} = μ·m_i + ‖ḡ‖1"; this is the MI normalization ḡ/‖ḡ‖1, and the code uses TransferAttack's `get_momentum`.
- **Operator set (Eqs. 5-6).** The k-th order extension set is P_b^k = {op1∘…∘opk | op_j ∈ P_b}, with P_b^1 = P_b. Then P = ⋃_{k∈K_list} S(P_b^k, |P_b|): |P_b| chains are drawn from each order "to maintain a hierarchical balance" — [Paper §3.3](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- **Perturbation set (Eq. 7).** D = ⋃_{r∈R_list} S(B_r, Ne), where B_r = {δ : ‖δ‖∞ < r}, with uniform sampling — [Paper §3.4](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- **Notation.** "the number of times this operation [backprop] is performed is T·(Np·Ne+1), so we use the notation OPS(T, Np, Ne)". OPS(10,5,5) means 10 iterations with 5×5+1 = 26 gradients per iteration (260 backward passes in total). OPS(10,10,10) is 101 gradients per iteration (1,010 total). OPS(10,30,30) is 901 gradients per iteration (9,010 total). OPS(T,0,0) is plain MI-FGSM. — [Paper §3.5 Remark](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- **Notation inconsistency (flag).** The Remark writes OPS(T, Np, Ne), but the Fig. 2 caption writes "OPS(10, Ne, Np)". The official scripts name output folders `ops_10_<neighbor>_<operator>`, e.g. `ops_10_05_10` = `--num_sample_neighbor 5 --num_sample_operator 10`, which is Ne-first order — [Paper Fig. 2 caption](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf); [run_exp_OPS_diff_overhead.sh](https://raw.githubusercontent.com/the-full/OPS/main/TransferAttack/run_exp_OPS_diff_overhead.sh)
- **Paper defaults (images).** K_list = [1, 2, 3, 4]; R_list = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]×ε; Ne = Np = 5 by default. MI settings: ε = 16 (/255), T = 10, α = 1.6, μ = 1. Batch size 32. 1,000 ImageNet validation images, one per class. Single RTX 3090. — [Paper §4.1-4.2](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- **Point-cloud defaults.** Same as images except R_list = [0.5, 0.75, 1.0, 1.25]×ε — [Paper §4.3](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- **Basic image operator pool, 31 operators** (Appendix A.3, and exactly the `basic_ops` list in the code):
  - identity, vertical flip, horizontal flip, vertical shift, horizontal shift (cyclic `roll` by a uniform random amount);
  - rotation by ±5°, ±15°, ±45°, ±90° and 180°;
  - SIM-inspired intensity scaling x/i for i ∈ {2,…,8} (the paper says it uses "γ = 1/i" instead of SIM's 1/2^i);
  - DIM-inspired random resize-and-pad with rates 1.1, 1.3, …, 2.9. Each resizes to a random size in [size, rate·size), zero-pads randomly to rate·size, and resizes back. The DIM diversity probability is commented out, so the transform is always applied.

  Sources: [Appendix A.3](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Guo_Boosting_Adversarial_Transferability_CVPR_2025_supplemental.zip); [official ops.py](https://raw.githubusercontent.com/the-full/OPS/main/TransferAttack/transferattack/input_transformation/ops.py)
- **Code-level behaviour** (official repo, identical in the TransferAttack port):
  - Noise radii = beta·ε·ratios, with beta = 2 and ratios = 0.25, 0.5, …, 1.5. This gives [0.5, …, 3.0]·ε, the same as the paper's R_list.
  - The noise pool (num_sample_neighbor tensors per radius, so 6·Ne in total) is drawn once per batch in `forward`. Each iteration then takes `random.sample` (without replacement) of Ne noises from it.
  - For every selected noise, `init_op_list()` rebuilds a fresh pool of 31 random chains for each level in `sample_levels`, and Np chains are sampled from it without replacement. Each chain is drawn with `random.choices` (with replacement) from the 31 basic operators.
  - Gradients are taken with respect to delta. The sum is divided by (Ne·Np + 1).

  Sources: [official ops.py](https://raw.githubusercontent.com/the-full/OPS/main/TransferAttack/transferattack/input_transformation/ops.py); [TransferAttack ops.py](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/transferattack/input_transformation/ops.py)
- **Paper/code discrepancy on chain lengths (flag).** The paper says K_list = [1,2,3,4], but both code versions default to `sample_levels = range(2, 5)` = [2,3,4]. The official `main_for_ops.py` builds `range(2, level_list_range_end)` with default end 5, so released runs use chains of length 2-4 with no single-operator level. (The code's `level == 1` branch would also append the whole list as a single element, which looks buggy, but that branch is never reached with the defaults.) Defaults also differ across files: num_sample_neighbor/num_sample_operator are 10/20 in the official class, 20/20 in `main_for_ops.py` argparse, and 30/30 in the TransferAttack port, whose docstring says "Official arguments: … beta=2., num_sample_neighbor=30, num_sample_operator=30, sample_levels = range(2, 5)". — [official ops.py](https://raw.githubusercontent.com/the-full/OPS/main/TransferAttack/transferattack/input_transformation/ops.py); [main_for_ops.py](https://raw.githubusercontent.com/the-full/OPS/main/TransferAttack/main_for_ops.py); [TransferAttack ops.py](https://raw.githubusercontent.com/Trustworthy-AI-Group/TransferAttack/main/transferattack/input_transformation/ops.py)

### Inferences
- The user's `src/vae/ops.py` matches the released code: 31 operators, levels 2-4, a fixed noise pool with radius beta·ε·{0.25…1.5}, Ne noises × Np chains plus the clean gradient, and a plain average. It therefore follows the code rather than the paper's K_list = [1,2,3,4]. That is the right reference, because the Table 1 numbers were produced with the code.
- The noise is not small. Half the radii exceed ε, and the largest uniform noise is 3ε = 48/255 at ε = 16/255. The neighbours are far outside the budget ball.

### Gaps
- Whether the Table 1/2 runs used chains of length 2-4 or 1-4 is not stated beyond the code default; I assume 2-4 because the scripts do not override it.

## Q3. Main results: Table 1 (ResNet-18 surrogate) and other surrogates

### Takeaway
With a ResNet-18 surrogate at ε = 16/255 and T = 10, even OPS(10,5,5) beats every baseline on every target. ViT ASR rises from 58.7 at OPS(10,5,5) to 71.2 at OPS(10,10,10) and 76.3 at OPS(10,30,30). The best baseline on ViT is DeCoWA at 56.1. The supplementary repeats the comparison for 7 other surrogates (ResNet-101, ResNeXt-50, DenseNet-121, ViT, PiT, Visformer, Swin), but only for OPS(10,5,5) and OPS(10,10,10). The paper has no ResNet-50-surrogate results. The TransferAttack benchmark README reports them with a different target set.

### Cited Findings
- **Paper Table 1** (ASR %, ResNet-18 surrogate; * = white-box). Columns: RN-18 / RN-101 / RNeXt-50 / DN-121 / ViT / PiT / Visformer / Swin.
  - VMI: 100.0* / 62.2 / 65.7 / 89.5 / 28.3 / 39.4 / 53.2 / 59.1
  - GRA: 100.0* / 66.2 / 72.0 / 94.2 / 30.7 / 41.0 / 54.8 / 63.6
  - PGN: 100.0* / 69.3 / 71.7 / 94.9 / 32.5 / 43.5 / 56.7 / 65.7
  - NCS: 100.0* / 78.8 / 82.2 / 96.9 / 43.3 / 53.7 / 67.9 / 74.8
  - SIA: 100.0* / 86.4 / 89.9 / 99.3 / 42.5 / 59.1 / 77.2 / 76.7
  - DeCoWA: 100.0* / 84.8 / 88.0 / 98.7 / 56.1 / 65.2 / 79.8 / 79.8
  - BSR: 100.0* / 85.1 / 88.4 / 98.6 / 41.1 / 58.1 / 76.1 / 75.6
  - L2T: 100.0* / 88.6 / 90.0 / 98.5 / 51.6 / 64.7 / 79.5 / 79.9
  - **OPS(10,5,5): 99.8* / 88.8 / 90.3 / 98.6 / 58.7 / 68.1 / 81.4 / 82.1**
  - **OPS(10,10,10): 100.0* / 94.8 / 95.6 / 99.7 / 71.2 / 77.1 / 88.7 / 89.9**
  - **OPS(10,30,30): 100.0* / 97.1 / 97.5 / 99.9 / 76.3 / 82.1 / 92.6 / 93.6**

  Source: [Paper Table 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf). My means over the 7 black-box targets: OPS(10,5,5) ≈ 81.1; OPS(10,10,10) ≈ 88.1; OPS(10,30,30) ≈ 91.3.
- Supplementary Table 3 repeats Table 1 without L2T and without OPS(10,30,30); its values are identical — [Appendix Tab. 3](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Guo_Boosting_Adversarial_Transferability_CVPR_2025_supplemental.zip)
- **Other surrogates** (Appendix Tables 4-10; OPS(10,5,5) → OPS(10,10,10); targets RN-18 / RN-101 / RNeXt-50 / DN-121 / ViT / PiT / Visformer / Swin):
  - ResNet-101 (Tab. 4): 91.8→96.2 / 95.1*→97.6* / 91.7→95.8 / 92.7→97.0 / 75.6→85.4 / 80.8→88.3 / 85.4→92.2 / 85.2→90.6
  - ResNeXt-50 (Tab. 5): 91.9→96.4 / 90.5→95.5 / 96.3*→98.6* / 92.8→96.9 / 72.0→82.7 / 80.3→88.4 / 85.0→91.9 / 84.6→91.5
  - DenseNet-121 (Tab. 6): 98.7→99.3 / 93.4→97.1 / 94.1→97.5 / 99.9*→100.0* / 65.0→75.3 / 74.5→83.9 / 86.7→92.8 / 85.0→91.8
  - ViT (Tab. 7): 83.7→90.3 / 78.2→86.8 / 80.1→88.7 / 84.9→91.8 / 94.9*→96.9* / 83.9→91.1 / 83.9→90.6 / 85.3→92.8
  - PiT (Tab. 8): 88.9→94.3 / 85.9→91.3 / 86.2→91.4 / 89.5→94.4 / 85.1→91.5 / 95.8*→98.3* / 91.2→95.4 / 91.8→95.6
  - Visformer (Tab. 9): 95.1→97.5 / 92.6→96.0 / 93.4→97.0 / 95.6→98.6 / 88.3→93.0 / 93.8→96.5 / 98.5*→99.4* / 94.8→97.8
  - Swin (Tab. 10): 93.5→97.5 / 88.0→95.5 / 89.7→96.2 / 93.2→97.6 / 85.4→93.7 / 91.7→96.8 / 93.9→98.5 / 98.9*→99.5*

  Source: [Appendix Tables 4-10](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Guo_Boosting_Adversarial_Transferability_CVPR_2025_supplemental.zip). Note the white-box ASR of OPS is below 100% in several tables (e.g. 94.9* for ViT, 95.1* for ResNet-101).
- **ResNet-50 surrogate.** The CVPR paper and supplementary have none. The TransferAttack benchmark README (ε = 16/255, T = 10, MI base, ResNet-50 surrogate, 1,000 images) lists OPS as: ResNet-50 99.8 / VGG-16 98.8 / MobileNet-v2 98.6 / Inception-v3 98.7 / ViT 90.6 / PiT 95.3 / Visformer 97.1 / Swin 96.3; defenses AT 60.9 / HGD 98.1 / RS 69.4 / NRP 92.5 / DiffPure 88.9. For comparison: BSR 99.0 / 96.8 / 95.6 / 90.8 / 54.3 / 79.9 / 89.3 / 84.7; SIA 99.4 / 94.3 / 92.7 / 83.1 / 50.0 / 76.7 / 86.5 / 83.6; DIM 98.7 / 71.0 / 66.2 / 57.1 / 27.5 / 39.7 / 49.5 / 45.3; MI-FGSM 99.9 / 57.9 / 53.4 / 37.4 / 14.5 / 22.5 / 26.2 / 28.1 — [TransferAttack README](https://github.com/Trustworthy-AI-Group/TransferAttack). Flag: the README does not say which (Ne, Np) setting was used. The port's default is 30/30, so these are probably OPS(10,30,30) results.
- **CLIP zero-shot** (Appendix Tab. 1): clean accuracy 77.2%; after VMI 37.3, NCS 24.9, L2T 16.7, OPS-5 13.7, OPS-30 5.9 (surrogate presumably ResNet-18; not stated) — [Appendix C.1](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Guo_Boosting_Adversarial_Transferability_CVPR_2025_supplemental.zip)
- **Point clouds** (Table 3, PointNet surrogate, ModelNet40, 1,000 samples). OPS at ε = 0.06 reaches 76.8 on PointConv, 50.0 on DGCNN, 67.5 on PointCNN, 44.8 on CurveNet, 60.6 on Point-PN, 38.2 on PT-v1, 67.3 on PT-v2 and 47.2 on RSCNN. This beats PF-Attack (68.3 / 38.1 / 48.1 / 43.1 / 61.8 / 34.2 / 57.6 / 41.1), which uses budget 0.16. Point-PN is the exception, where PF-Attack is higher (61.8 vs 60.6). — [Paper Table 3](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)

### Inferences
- The OPS(10,30,30) row in TransferAttack with a ResNet-50 surrogate averages about 96.9% over the 7 black-box normal models (VGG-16, MobileNet-v2, Inc-v3, ViT, PiT, Visformer, Swin), and ViT reaches 90.6. This is the pixel-space ceiling for the user's surrogate. Their 54.8-56.8% latent-attack averages are on a different 8-model set and a different pipeline (SD-VAE, margin loss, Adam), so the numbers are not directly comparable. They do indicate a large gap to pixel-space OPS.

### Gaps
- The paper reports no runtime for OPS(10,30,30) on the other surrogates, and no ResNet-50 results.

## Q4. Ablations and analyses (Ne vs Np, cost, defenses, chain length, beta, operator families, iterations)

### Takeaway
The only systematic ablation is a 10×10 grid over Ne and Np (Fig. 3, ResNet-18→ViT), plus a cost curve (Fig. 2). ASR rises with both and plateaus around 20, and neither has clear priority, so the authors set Ne = Np. In the grid, neighbours are slightly more valuable than operators when one of them is very small. The paper does not ablate chain length (K_list), beta/R_list, operator families or subsets, or T beyond 10. The only remark on operator families is that DIM-style operators carry most of the effect at low budgets.

### Cited Findings
- **Fig. 3 heatmap, OPS_img, ResNet-18→ViT ASR %, T = 10.** Rows Ne, columns Np = 1, 2, 3, 4, 5, 10, 15, 20, 25, 30 (read from a 400-dpi render of the figure; values printed in cells):
  - Ne=1: 21.5, 26.8, 29.2, 33.6, 34.4, 43.5, 47.3, 51.3, 54.4, 55.8
  - Ne=2: 26.1, 32.4, 38.2, 41.0, 44.2, 52.0, 58.6, 61.1, 62.7, 65.0
  - Ne=3: 29.8, 37.1, 43.9, 47.0, 50.7, 59.4, 62.6, 66.1, 67.8, 68.9
  - Ne=4: 31.3, 41.4, 47.4, 51.6, 54.4, 62.6, 66.5, 69.1, 69.5, 68.8
  - Ne=5: 35.2, 44.9, 51.3, 54.1, 58.7, 64.5, 68.3, 70.4, 71.3, 72.6
  - Ne=10: 45.8, 55.8, 60.4, 63.0, 65.1, 71.2, 70.8, 74.2, 74.1, 73.8
  - Ne=15: 51.1, 61.7, 64.7, 67.7, 68.8, 72.3, 74.6, 75.4, 75.3, 76.3
  - Ne=20: 55.9, 64.2, 67.6, 69.3, 70.5, 74.8, 74.7, 75.3, 76.7, 75.8
  - Ne=25: 57.7, 66.3, 69.0, 70.5, 72.3, 74.6, 74.3, 75.3, 75.0, 75.4
  - Ne=30: 61.4, 67.6, 71.3, 72.6, 74.2, 75.1, 75.3, 75.5, 76.5, 76.3

  The diagonal matches Table 1: (5,5) = 58.7, (10,10) = 71.2, (30,30) = 76.3. — [Paper Fig. 3](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- The authors' reading: "transferability of OPS_img increases with the growth of both parameters, reaching a plateau around 20 … there is no significant priority between the two parameters; when the computational load is comparable, whether we increase Ne or Np first has a negligible impact … Therefore, in practice, we set Ne = Np." For point clouds, increasing Ne helps more than Np, which they attribute to the homogeneous rigid-transform operator set — [Paper §4.4](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- **Cost vs ASR (Fig. 2, ResNet-18→ViT).** The x-axis is runtime in seconds (log scale) on the full 1,000-image run; disk size is peak memory.
  - OPS(4,0,0), (7,0,0) and (10,0,0) are MI-FGSM at different T.
  - Then OPS(10,Ne,Np) with Ne = Np = 1, 2, 3, 4, 5, 10, 15, 20, 25, 30. Labelled points: 71.2 (10), 74.6 (15), 75.3 (20), 75.0 (25), 76.3 (30).
  - The authors say DIM and DEM lie above the OPS curve at low cost "because most operators are not as effective as DIM … When Np is relatively small, our method has a greater probability of not sampling DIM operators", but "our method clearly has a higher ceiling". L2T was run with batch size 2, so its memory was scaled by 16.

  Source: [Paper Fig. 2, §4.2.1](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- **Runtime read from the Fig. 2 render** (approximate, my visual estimate from the log axis; flag as uncertain): OPS(10,5,5) ≈ 58.7% at about 160 s; OPS(10,10,10) ≈ 71.2% at about 600 s; OPS(10,30,30) ≈ 76.3% at about 5,000-6,000 s. For comparison: L2T ≈ 51.6% at about 1,000 s with by far the largest memory disk; DeCoWA ≈ 56% at about 260 s; BSR and SIA ≈ 41-43% at about 100-120 s; RAP ≈ 17% at about 2,000 s. OPS(10,5,5) therefore matches or beats DeCoWA and L2T at lower runtime and memory. — [Paper Fig. 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- **Defenses (Table 2, ResNet-18 surrogate).** Columns: Inc-v3 ens3 / Inc-v4 ens4 / IncRes-v2 ens / ResNet-50 fast-2px / ResNet-50 fast-4px / ResNet-50 RS / ResNet-101 HGD / ResNet-101 NRP.
  - OPS(10,5,5): 89.9 / 91.4 / 85.0 / 51.1 / 47.1 / 42.7 / 90.6 / 69.7
  - OPS(10,10,10): 96.0 / 96.0 / 92.4 / 56.8 / 50.3 / 50.9 / 95.9 / 81.9
  - OPS(10,30,30): 97.3 / 97.8 / 95.5 / 61.2 / 52.2 / 57.8 / 97.8 / 86.4
  - Best baselines: SIA 87.5 / 87.4 / 78.5 / 46.2 / 44.4 / 35.3 / 86.9 / 57.3; NCS 78.0 / 77.6 / 63.0 / 41.7 / 40.8 / 36.0 / 73.9 / 64.2; L2T 86.7 / 87.1 / 76.7 / 44.1 / 43.0 / 33.6 / 87.6 / 62.2

  Source: [Paper Table 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf). Gains are smallest against fast adversarial training (≤ 61.2).
- **Point-cloud cost curve (Fig. 4).** "for most models, the attack success rate steadily increases with the amount of computation, then fluctuates around an upper limit". On Point-PN, ASR falls as computation grows — [Paper §4.4, Fig. 4](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- **Unpublished ablation scripts.** The official repo contains `run_exp_OPS_only_neighbor_sample.sh` (an `ops_only_ns` attack, Np = 1, Ne = 5…40) and `run_exp_OPS_only_operator_sample.sh` (beta = 0, Ne = 1, Np = 5…40). The README marks both "Unused", and their results do not appear in the paper or supplement. — [the-full/OPS TransferAttack README](https://raw.githubusercontent.com/the-full/OPS/main/TransferAttack/README.md)

### Inferences (relevance to the user's SD-VAE latent attack: 5×4, beta 2, 31 operators, chains 2-4, Adam 150-300 steps, margin loss, in-loop L∞ 16/255, ResNet-50 surrogate, 54.8%/56.8% over 8 models; now running 30×30)
- **The 5×4 to 30×30 step is the most relevant ablation.** In Fig. 3 (ResNet-18→ViT, T = 10), 5×4 or 4×5 gives about 54% and 30×30 gives 76.3%, roughly +22 points. Gains are steepest up to about 10×10 (71.2) and flat beyond 15-20 per axis. 15×15 (74.6) and 20×20 (75.3) are within about 1-2 points of 30×30 at 25-44% of the cost. A 10×10 or 15×15 run would likely capture most of the 30×30 gain.
- **The paper's gain may overstate what the user will see.** Its numbers come from T = 10 sign-gradient MI steps, where each iteration sees only Ne·Np samples. The user runs 150-300 Adam steps with re-sampled noise and chains each step, so the optimizer already averages over thousands of samples across steps. Part of what large Ne·Np buys in a 10-step regime (variance reduction per step) is therefore already present. Consistent with this, going from 150 to 300 steps gave only +2 points (54.8 to 56.8). The paper has no ablation of Ne·Np at large T, so this is untested.
- **Ne vs Np allocation.** At small counts the grid favours neighbours: Ne=30,Np=1 gives 61.4 vs Ne=1,Np=30 at 55.8; 10×2 gives 55.8 vs 2×10 at 52.0; 15×2 gives 61.7 vs 2×15 at 58.6. At moderate counts the two are equivalent: 4×5 = 54.4 vs 5×4 = 54.1; 20×5 = 70.5 vs 5×20 = 70.4. Which of the user's numbers is Ne matters little at 5×4.
- **Noise pool caveat.** The pool holds 6·Ne noises per image, fixed for the whole attack. At Ne = 5 that is only 30 distinct noise tensors over 150-300 steps. At Ne = 30 it is 180, which adds diversity beyond the per-step count. This is a code property, not a paper finding.
- **DIM operators.** The paper's own explanation for low-budget underperformance is that DIM-style operators matter most. Weighting or always including a resize-pad operator could help at small Np. This is an inference; the paper does not test it.
- **Chain length, beta, ε.** The paper ablates none of these. Beta = 2 and chains of 2-4 are unvalidated defaults. Any sweep the user runs over beta or chain length would be new evidence, not a replication.
- **Margin loss and Adam.** The paper uses CE with MI-FGSM. Neither the loss nor the optimizer is ablated.

### Gaps
- There is no ablation of K_list or chain length, of beta/R_list, of operator families or subsets (e.g. without DIM or without rotations), of the clean-gradient term, of T > 10, of the momentum factor, or of the loss.
- There are no numeric runtime tables; Fig. 2 runtimes are visual estimates.
- The "only neighbour" and "only operator" scripts exist, but their results were never published.

## Q5. Limitations stated by the authors

### Takeaway
The paper has no limitations section. The caveats the authors do state are scattered: low-budget OPS falls below DIM/DEM, the point-cloud operator set is too homogeneous, Point-PN shows a reversed trend, and they analyse the cost of IT methods (not of OPS) in the appendix.

### Cited Findings
- "We observe that DIM and DEM surpassed our curve … most operators are not as effective as DIM … When Np is relatively small, our method has a greater probability of not sampling DIM operators, resulting in lower outcomes." — [Paper §4.2.1](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- The OPS_pc operator set is "relatively uniform … primarily consists of rigid transformations, which leads to homogenization of the neighbors … resulting in poorer transferability". — [Paper §4.4](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- On Point-PN, ASR "decreases as computation increases"; the authors suggest parameter-free models might offer "insights into novel defense methods". — [Paper §4.4](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- The official code README warns that the supplementary 3DTAB code "may not work out of the box and is intended for reference only" because of double-blind redaction — [supplemental code README](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Guo_Boosting_Adversarial_Transferability_CVPR_2025_supplemental.zip)

### Inferences
- Unstated but evident limitations:
  - Cost grows linearly with Ne·Np. OPS(10,30,30) needs 9,010 backward passes per batch, about 35× OPS(10,5,5).
  - Gains against adversarially trained ResNet-50s (fast-AT) stay modest: 61.2/52.2 at best.
  - All results are untargeted at ε = 16/255. No targeted or smaller-ε results are given.
  - The paper/code K_list mismatch hurts reproducibility.

### Gaps
- I found no rebuttal or OpenReview discussion; CVPR reviews are not public.
