# Gradient-based baselines in OPS Table 1: VMI-FGSM, GRA, PGN, NCS

Scope: the four "gradient-based" rows in Table 1 of OPS (Guo et al., CVPR 2025). For each one these notes give the core idea, the update rule, the defaults, the cost per iteration, the authors' mechanism and the reported numbers. They then cover how the four relate to each other and to OPS, and which parts could plug into an SD-VAE latent attack that uses Adam (ResNet-50 surrogate, CW margin loss, in-loop L-inf 16/255, OPS 5x4 averaging).

Primary sources read in full text: the VMI PDF (arXiv 2103.15571), the GRA CVF PDF (ICCV 2023), the PGN PDF (arXiv 2306.05225), the NCS PDF (arXiv 2405.16181v1) and the OPS CVF PDF. Implementations read: the TransferAttack repo files `transferattack/gradient/{vmifgsm,gra,pgn,mef}.py` and `attack.py`. There is **no `ncs.py`**. NCS ships in TransferAttack only in its journal form, `mef.py`.

Notation shared by all four, unless a paper says otherwise:
- eps = 16/255, T = 10, alpha = eps/T = 1.6/255, mu = 1.0
- MI-FGSM: g_{t+1} = mu·g_t + grad/||grad||_1 and x_{t+1} = Clip_eps(x_t + alpha·sign(g_{t+1}))
- In TransferAttack, `get_momentum` normalizes by `grad.abs().mean(dim=(1,2,3))`, i.e. ||·||_1/d. For a sign step this is the same thing up to a constant. [attack.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/attack.py)

---

## Q1. What does each method change relative to MI-FGSM? (exact update rules and defaults)

### Takeaway
All four keep the MI-FGSM momentum and sign step and change only the gradient that is fed into the momentum. Each one replaces it with a statistic of gradients taken at uniformly sampled neighbours of x_t:
- **VMI** adds a variance-correction term from the previous iteration.
- **GRA** blends the current gradient with the neighbour average, weighted by their cosine similarity, and adds a per-pixel step-decay mask.
- **PGN** averages a two-point finite-difference gradient that approximates the gradient of J − λ‖∇J‖.
- **NCS** averages gradients at neighbours that are each nudged a little towards lower loss, reusing past gradients so the nudge costs no extra evaluation.

### Cited findings

**VMI-FGSM**: Wang & He, "Enhancing the Transferability of Adversarial Attacks through Variance Tuning", CVPR 2021, pp. 1924–1933 ([arXiv 2103.15571](https://arxiv.org/abs/2103.15571)).
- Gradient variance is defined as V(x) = E_{‖x'−x‖_p < ε'}[∇_{x'} J(x', y; θ)] − ∇_x J(x, y; θ), with ε' = β·ε. [VMI PDF](https://arxiv.org/pdf/2103.15571)
- It is estimated by sampling: V(x) = (1/N) Σ_{i=1..N} ∇_{x_i} J(x_i, y; θ) − ∇_x J(x, y; θ), where x_i = x + r_i and r_i ~ U[−(β·ε)^d, (β·ε)^d]. [VMI PDF](https://arxiv.org/pdf/2103.15571)
- Algorithm 1:
  - ĝ_{t+1} = ∇J(x_t^adv)
  - g_{t+1} = μ·g_t + (ĝ_{t+1} + v_t)/‖ĝ_{t+1} + v_t‖_1 (Eq. 5)
  - v_{t+1} = V(x_t^adv)
  - x_{t+1}^adv = x_t^adv + α·sign(g_{t+1})
  - The variance is computed around the current iterate and **used in the next iteration**, so it is a lagged correction. [VMI PDF](https://arxiv.org/pdf/2103.15571)
- Defaults: "we set N = 20 and β = 1.5" (β = 3/2). Setting β = 0 or N = 0 makes VMI degrade to MI-FGSM. The ablation finds that N has "little impact when N > 20". [VMI PDF](https://arxiv.org/pdf/2103.15571)
- TransferAttack defaults match: epsilon=16/255, alpha=1.6/255, beta=1.5 (radius = 1.5·eps), num_neighbor=20, epoch=10, decay=1. In code, variance = mean(neighbour grads) − cur_grad, and momentum = get_momentum(grad + variance_prev, momentum). [vmifgsm.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/gradient/vmifgsm.py)

**GRA**: Zhu, Ren, Sui, Yang, Jiang, "Boosting Adversarial Transferability via Gradient Relevance Attack", **ICCV 2023** ([CVF PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhu_Boosting_Adversarial_Transferability_via_Gradient_Relevance_Attack_ICCV_2023_paper.pdf)).
- **Venue check:** OPS labels it "GRA (2022)" and cites it as [37]. That OPS bibliography entry [37] is in fact *Qin et al., "Boosting the transferability of adversarial attacks with reverse adversarial perturbation", NeurIPS 2022*, which is RAP, duplicated as [38]. The "2022" therefore comes from a citation error in OPS. The real GRA paper is ICCV 2023. [OPS PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
  - OPS says it used the TransferAttack implementations, and the TransferAttack `gra.py` cites ICCV 2023 Zhu et al. So the numbers in the OPS GRA row are almost certainly from the real GRA, with only the label and citation wrong. This last step is an inference.
- Neighbours: x_t^i = x_t^adv + γ_t^i, with γ ~ U[−(β·ε)^d, (β·ε)^d]. G_t = ∇L(x_t^adv) is the "query". The average neighbour gradient is Ḡ_t = (1/m) Σ ∇_{x_t^i} L(x_t^i, y) (Eq. 7). [GRA PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhu_Boosting_Adversarial_Transferability_via_Gradient_Relevance_Attack_ICCV_2023_paper.pdf)
- Average gradient relevance (Eq. 8):
  - s_t = (G_t·Ḡ_t)/(‖G_t‖_2·‖Ḡ_t‖_2), a cosine similarity computed per image
  - WG_t = s_t·G_t + (1 − s_t)·Ḡ_t
  - g_{t+1} = μ·g_t + WG_t/‖WG_t‖_1 (Eq. 9)
  - Rationale: "When the current gradient G_t is similar to Ḡ_t, we allocate a large weight to G_t … If they differ widely, we prefer to give Ḡ_t a large weight." The neighbours are taken at the *current* iteration, which the authors call "a major difference between our methods and previous variance tuning". [GRA PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhu_Boosting_Adversarial_Transferability_via_Gradient_Relevance_Attack_ICCV_2023_paper.pdf)
- Decay indicator (Eqs. 10–13):
  - M_{t+1} = M_t ⊙ (M^e_{t+1} + η·M^d_{t+1})
  - M^e marks pixels where sign(g_t) = sign(g_{t+1}); M^d marks pixels where the sign flipped
  - M_0 = 1/η
  - Update: x_{t+1} = Clip{x_t + α·M_{t+1} ⊙ sign(g_{t+1})}
  - Effect: each pixel's step size is cut by a factor η every time its momentum sign flips, to stop oscillation around the optimum. [GRA PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhu_Boosting_Adversarial_Transferability_via_Gradient_Relevance_Attack_ICCV_2023_paper.pdf)
- A variant, I-GRA, computes the cosine against each of the m neighbour gradients. GRA (the average version) is slightly better and is the default. [GRA PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhu_Boosting_Adversarial_Transferability_via_Gradient_Relevance_Attack_ICCV_2023_paper.pdf)
- Defaults: "the sample quantity m is 20, the upper bound factor of sample range β is 3.5 and the attenuation factor η is 0.94". The VTMI baselines in the same paper use β = 1.5. [GRA PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhu_Boosting_Adversarial_Transferability_via_Gradient_Relevance_Attack_ICCV_2023_paper.pdf)
- TransferAttack defaults: beta=3.5, num_neighbor=20, eta=0.94 (hard-coded), and M initialized to 1/eta. [gra.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/gradient/gra.py)

**PGN**: Ge, Liu, Wang, Shang, Liu, "Boosting Adversarial Transferability by Achieving Flat Local Maxima", NeurIPS 2023, vol. 36, pp. 70141–70161 ([arXiv 2306.05225](https://arxiv.org/abs/2306.05225)).
- Ideal objective (Eq. 3): max_{x^adv ∈ B_ε(x)} J(x^adv) − λ·max_{x' ∈ B_ζ(x^adv)} ‖∇_{x'} J(x')‖_2.
- Relaxed objective (Eq. 4): L ≈ J(x') − λ·‖∇_{x'} J(x')‖_2, with x' sampled at random in B_ζ(x^adv). [PGN PDF](https://arxiv.org/pdf/2306.05225)
- The Hessian-vector product is approximated by finite differences (Theorem 1): ∇²J·v ≈ (∇J|_{x+α·v} − ∇J(x))/α. This gives Corollary 1: gradient ≈ (1−δ)·∇J(x'_t) + δ·∇J(x*), with δ = λ/α. [PGN PDF](https://arxiv.org/pdf/2306.05225)
- Algorithm 1, per sample i = 1..N:
  1. Sample x' ∈ B_ζ(x_t^adv).
  2. g' = ∇J(x').
  3. Predicted point x* = x' − α·g'/‖g'‖_1. This is a **descent** step, towards lower loss.
  4. g* = ∇J(x*).
  5. ḡ += (1/N)·[(1−δ)·g' + δ·g*].
  
  Then g_{t+1} = μ·g_t + ḡ/‖ḡ‖_1 and x_{t+1} = Π(x_t + α·sign(g_{t+1})). [PGN PDF](https://arxiv.org/pdf/2306.05225)
- Defaults: "N = 20, the balanced coefficient δ = 0.5, and the upper bound of ζ = 3.0 × ϵ". [PGN PDF](https://arxiv.org/pdf/2306.05225)
- TransferAttack defaults: beta=3.0 (zeta = 3·eps), gamma=0.5 (this is the paper's δ), num_neighbor=20, epoch=10.
  - The code forms x_next = x_near + alpha·(−g_1/mean|g_1|). That is a normalized step whose per-pixel magnitude is about alpha, not the literal α·g/‖g‖_1, which would be about d times smaller. Anyone reimplementing PGN should use the code's form. [pgn.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/gradient/pgn.py)
  - Flag: the scaling difference between paper and code is my reading of the two, not something either source states.

**NCS**: Qiu, Duan, Zhao, Wang (Wuhan University), "Enhancing Adversarial Transferability Through Neighborhood Conditional Sampling", **arXiv 2405.16181v1, 25 May 2024** ([arXiv](https://arxiv.org/abs/2405.16181v1)).
- **Venue check:** v1 names no venue. OPS cites it as an arXiv preprint: "[39] … Enhancing adversarial transferability through neighborhood conditional sampling, 2024". [OPS PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- The same arXiv ID was later re-titled "Boosting Adversarial Transferability with Low-Cost Optimization via Maximin Expected Flatness" (MEF). It has added authors (Ang Li, Shenyi Zhang, Yuanjie Zhang), v2 is dated 1 Aug 2025, and the arXiv comment reads "Accepted by IEEE T-IFS". The MEF abstract claims it "surpasses the state-of-the-art PGN attack by 4% in attack success rate at half the computational cost". [arXiv abs page](https://arxiv.org/abs/2405.16181)
  - So NCS in OPS = the 2024 preprint (v1). The peer-reviewed descendant is MEF in IEEE TIFS. I did not check the TIFS volume or pages.
- Objective (Eqs. 5–6):
  - max_{x^adv ∈ B_ε(x)} min_{x'_i ∈ B_γ(x_i)} [E(J) − λ·σ(J)]
  - E(J) = (1/N) Σ J(x_i) and σ(J) is the standard deviation of J over samples x_i ∈ U_ξ(x^adv)
  - In words: maximize the *mean* loss over a neighbourhood, penalize its *spread*, and evaluate it at locally worst-case (loss-minimizing) points. [NCS v1](https://arxiv.org/pdf/2405.16181v1)
- PGIA, the inner minimization solved without extra gradient evaluations:
  - Original form (Eq. 8): x'_{t,i} = x_{t,i} − γ·sign(g̃_{t−1,i})
  - Refined form (Eq. 9, the default): x'_{t,i} = x_{t,i} − γ·sign(g̃_{t−2,i} − g̃_{t−1,i})
  - g̃ is the gradient that was taken at sample slot i in earlier iterations. [NCS v1](https://arxiv.org/pdf/2405.16181v1)
- Algorithm 1, per iteration:
  1. For each i: x_{t,i} ~ U_ξ(x^adv).
  2. x'_{t,i} = Π_{B_γ(x_{t,i})}[x_{t,i} − γ·sign(g̃_{t−2,i} − g̃_{t−1,i})].
  3. g̃_{t,i} = ∇L(x'_{t,i}).
  4. ḡ += g̃_{t,i}/N.
  
  Then g_{t+1} = μ·g_t + ḡ/‖ḡ‖_1 and x_{t+1} = Π_{B_ε(x)}[x_t + α·sign(g_{t+1})].
  - Eq. 7 in the text normalizes each g̃ before averaging, while Algorithm 1 normalizes the average. The paper does not reconcile the two. [NCS v1](https://arxiv.org/pdf/2405.16181v1)
- Defaults: "N = 20 … ξ = 2 × ϵ, the upper bound of sub-regions γ = 0.15 × ϵ, and the balanced coefficient λ = α/T". The ablation picks ξ = 2ε because "transferability … achieves the peak … when ξ = 2.0 × ϵ". [NCS v1](https://arxiv.org/pdf/2405.16181v1)
  - Flag: λ appears in the objective, but Algorithm 1 has no explicit λ. In practice the σ-penalty is realized only through the PGIA conditional shift.
- MEF code (TransferAttack `mef.py`), the journal version: num_neighbor=20, gamma=2·eps (random-sampling radius; this is ξ in NCS notation), kesai=0.15·eps (sub-region; γ in NCS notation), inner_decay=0.9, **epoch=20, decay=0.5**.
  - The PGIA term is kept as a decaying accumulator: grad_pgia = normalize(g_i) − 0.9·grad_pgia_prev. Samples are shifted by +kesai·grad_pgia. That is the sign-free, momentum form of PGIA.
  - **The variable names are swapped relative to the NCS paper.** Also, T=20 and μ=0.5 differ from NCS's T=10 and μ=1. [mef.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/gradient/mef.py)
  - Gap: which configuration OPS ran for its NCS row (an NCS-v1 reimplementation or MEF defaults) is not stated.

### Inferences
- Counted by what they change:
  - VMI: a lagged additive correction term.
  - GRA: a convex blend of the current and mean-neighbour gradients, plus a per-pixel step schedule.
  - PGN: a two-point (lookahead-descent) gradient at each random neighbour.
  - NCS: one gradient per neighbour, at a neighbour pre-shifted towards lower loss using memory.
- PGN and NCS both add an inner descent ("pessimistic") step before taking the gradient. PGN pays for that step with an extra backward pass. NCS gets it from stored past gradients.

### Gaps
- GRA's paper gives no explicit gradient-evaluation count. The count below is derived from the algorithm.
- Whether OPS ran NCS-v1 or MEF settings is unknown, because no NCS code was found in TransferAttack.

---

## Q2. How many neighbour samples and gradient evaluations per iteration?

### Takeaway
At defaults (T = 10, N = 20):
| Method | Gradient evaluations per iteration | Total over 10 iterations |
|---|---|---|
| VMI | 21 | 210 |
| GRA | 21 | 210 |
| PGN | 40 | 400 |
| NCS | 20 | 200 |
| OPS default (Np = Ne = 5) | 26 | 260 |
| User's OPS 5×4 config | 21 | — |

### Cited findings
- VMI: 1 gradient at x_t plus N = 20 neighbour gradients per iteration (Algorithm 1). [VMI PDF](https://arxiv.org/pdf/2103.15571); also [vmifgsm.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/gradient/vmifgsm.py)
- GRA: 1 current gradient plus m = 20 neighbour gradients per iteration (Algorithm 1, step 3). [gra.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/gradient/gra.py)
- PGN: 2 gradients (g' and g*) for each of N = 20 samples, with no gradient at x_t itself. [pgn.py](https://github.com/Trustworthy-AI-Group/TransferAttack/blob/main/transferattack/gradient/pgn.py)
- NCS Table 6 (backpropagations per sample, whole attack): MI 10, VMI 200, VNI 200, EMI 110 in the original setting (200 as compared), RAP 2500 (3100), **PGN 400, NCS 200**. "NCS … around 200 backpropagations … significantly outperforms PGN". [NCS v1](https://arxiv.org/pdf/2405.16181v1)
  - NCS rounds VMI to 200; by the algorithm it is 210.
- PGN's Table 4 shows the value of the finite-difference approximation. I-FGSM with the exact Hessian penalty took 469.54 s and 7887 MiB. The finite-difference version took 96.42 s and 1631 MiB, against 52.31 s for plain I-FGSM, on 1,000 images. [PGN PDF](https://arxiv.org/pdf/2306.05225)
- OPS: "the number of times this operation [backprop] is performed is T·(N_p·N_e + 1)". Defaults: N_e = N_p = 5, K_list = [1,2,3,4], R_list = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]×ε. [OPS PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)

### Inferences
- A user OPS config of Np·Ne = 20 plus 1 base gradient is cost-matched with VMI and GRA (21 per iteration). It is about half the cost of PGN and on par with NCS.
- In the latent setting each "gradient" also back-propagates through the SD-VAE decoder. The relative costs above still hold, provided the decoder pass is shared: decode once, then apply the neighbour noise in pixel space. If the noise is applied in latent space, the decoder must run once per sample.

### Gaps
- None of the papers report wall-clock time with a ResNet-50 surrogate. OPS Fig. 2 has runtime against ASR for ResNet-18 to ViT, but only as a plot; I extracted no numbers from it.

---

## Q3. What mechanism do the authors claim?

### Takeaway
- **VMI** claims variance reduction for a stable update direction, in an SGD/SVRG analogy.
- **GRA** claims neighbour-informed direction correction plus damping of sign oscillation.
- **PGN** and **NCS** claim flat local maxima. PGN measures flatness as small gradient norm in a ζ-ball. NCS measures it as high mean and low standard deviation of the loss over a neighbourhood.

All four arguments are empirical or analogical. None proves that the mechanism causes transfer.

### Cited findings
- VMI: the aim is to "stabilize the update direction and escape from poor local optima". VMI uses "the gradient information in the neighborhood of the previous data point to tune the gradient of the current data point", motivated by variance-reduction methods for SGD (SVRG and others). [VMI PDF](https://arxiv.org/pdf/2103.15571)
- GRA:
  - Observation: more than half of the perturbation signs flip during MI-FGSM-style iterations, which makes the example "oscillate around the optimum".
  - The decay indicator shrinks steps at oscillating pixels.
  - The relevance framework treats the neighbour average as "an auxiliary correction term" and trusts it more when it disagrees with G_t, "because it is calculated on m samples near the input rather than a single input". [GRA PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhu_Boosting_Adversarial_Transferability_via_Gradient_Relevance_Attack_ICCV_2023_paper.pdf)
- PGN:
  - Assumption 1: of two adversarial examples, the one with the smaller maximum gradient norm in the ζ-ball "tends to be more transferable", by analogy with flat minima generalizing better (SAM).
  - They support it empirically: adding the gradient regularizer improves average ASR by 5.3% for I-FGSM and 7.2% for MI-FGSM (from an Inc-v3 surrogate).
  - They describe this as "the first work that empirically validates that flat local maxima can result in good adversarial transferability". [PGN PDF](https://arxiv.org/pdf/2306.05225)
- NCS:
  - "Flat maxima result in better transferability." Adversarial examples in flat regions have "uniformly high loss and low curvature".
  - Appendix A.1 says "standard deviation being a more indicative metric" of flatness.
  - Section 6 admits that the theoretical basis is unexplored, and the correlation evidence uses 100 images. [NCS v1](https://arxiv.org/html/2405.16181v1)
- MEF, the journal NCS, later claims "the first theoretical foundation for flatness-based transferability". It proves that "enhancing zeroth-order average-case flatness minimizes cross-model discrepancies", and it argues that earlier flatness methods suffer from "over-exploration of sensitivity peaks or over-exploitation of local plateaus". [arXiv abs (MEF)](https://arxiv.org/abs/2405.16181)
- OPS's framing: the target model lies in a hypothesis-space neighbourhood of the surrogate, so OPS "augments" the surrogate (f' = f∘op, plus random perturbations) to maximize expected loss over neighbouring models (Eq. 4). OPS places VMI and GRA as momentum-based methods, and RAP, PGN and NCS as flatness methods. [OPS PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)

### Inferences
- In practice all four estimate a smoothed gradient: the gradient of the loss convolved with a uniform kernel of radius 1.5ε to 3.5ε. PGN and NCS additionally bias the estimate towards the low-loss side of the kernel.
- The large neighbourhood radii (β·ε well above ε) suggest that much of the gain comes from strong smoothing of the surrogate's loss surface rather than from local flatness in a strict sense.

### Gaps
- No source here isolates which ingredient (averaging, radius, or the descent shift) drives the gain at matched cost, beyond each paper's own ablations.

---

## Q4. Reported results with a ResNet-family surrogate

### Takeaway
- **OPS Table 1 uses ResNet-18, not ResNet-50, as surrogate.** On that surrogate the ranking is NCS > PGN ≈ GRA > VMI. NCS leads by roughly 9–11 points on CNNs and roughly 10 on ViTs.
- On a **ResNet-50** surrogate (NCS paper Table 1) the ranking is NCS > PGN > VMI.
- The original VMI, GRA and PGN papers report ResNet-101 (Res-101, v2) surrogates.

### Cited findings
**OPS Table 1** (surrogate ResNet-18, ASR %, ε = 16/255, T = 10; columns ResNet-18 / ResNet-101 / ResNeXt-50 / DenseNet-121 / ViT / PiT / Visformer / Swin) [OPS PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf):

| Attack | ResNet-18 | ResNet-101 | ResNeXt-50 | DenseNet-121 | ViT | PiT | Visformer | Swin |
|---|---|---|---|---|---|---|---|---|
| VMI (2021) | 100.0* | 62.2 | 65.7 | 89.5 | 28.3 | 39.4 | 53.2 | 59.1 |
| GRA ("2022") | 100.0* | 66.2 | 72.0 | 94.2 | 30.7 | 41.0 | 54.8 | 63.6 |
| PGN (2023) | 100.0* | 69.3 | 71.7 | 94.9 | 32.5 | 43.5 | 56.7 | 65.7 |
| NCS (2024) | 100.0* | 78.8 | 82.2 | 96.9 | 43.3 | 53.7 | 67.9 | 74.8 |
| OPS(10,5,5) | 99.8* | 88.8 | 90.3 | 98.6 | 58.7 | 68.1 | 81.4 | 82.1 |
| OPS(10,10,10) | 100.0* | 94.8 | 95.6 | 99.7 | 71.2 | 77.1 | 88.7 | 89.9 |
| OPS(10,30,30) | 100.0* | 97.1 | 97.5 | 99.9 | 76.3 | 82.1 | 92.6 | 93.6 |

- OPS says baseline parameters are "consistent with those in their respective papers", and that it ran them on TransferAttack with 1,000 ImageNet validation images and batch size 32. [OPS PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)

**OPS Table 2** (ResNet-18 surrogate against defences; columns ens3 / ens4 / IncRes-ens / RN50 fast-2px / RN50 fast-4px / RN50 RS / RN101 HGD / RN101 NRP) [OPS PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf):

| Attack | ens3 | ens4 | IncRes-ens | RN50 fast-2px | RN50 fast-4px | RN50 RS | RN101 HGD | RN101 NRP |
|---|---|---|---|---|---|---|---|---|
| VMI | 57.1 | 55.8 | 45.0 | 31.0 | 35.6 | 26.2 | 54.0 | 42.0 |
| GRA | 66.5 | 66.9 | 51.8 | 40.1 | 40.9 | 34.6 | 59.4 | 53.6 |
| PGN | 68.5 | 68.2 | 54.1 | 41.7 | 41.2 | 35.3 | 63.2 | 57.3 |
| NCS | 78.0 | 77.6 | 63.0 | 41.7 | 40.8 | 36.0 | 73.9 | 64.2 |
| OPS(10,5,5) | 89.9 | 91.4 | 85.0 | 51.1 | 47.1 | 42.7 | 90.6 | 69.7 |

**NCS paper Table 1 / Table 7** (surrogate **Res-50**, ASR %, mean over 10 runs; columns Inc-v3 / Inc-v4 / Res-50* / Res-101 / IncRes-v2 / VGG-19 / Dense-121) [NCS v1](https://arxiv.org/pdf/2405.16181v1):

| Attack | Inc-v3 | Inc-v4 | Res-50 | Res-101 | IncRes-v2 | VGG-19 | Dense-121 |
|---|---|---|---|---|---|---|---|
| MI | 50.9 | 45.8 | 100* | 93.3 | 34.7 | 79.3 | 86.3 |
| VMI | 73.5 | 71.3 | 100* | 98.2 | 64.1 | 91.3 | 95.8 |
| EMI | 74.8 | 70.5 | 100* | 99.4 | 74.8 | 95.1 | 97.3 |
| RAP | 68.1 | 62.3 | 100* | 97.8 | 56.0 | 91.3 | 94.2 |
| PGN | 86.8 | 83.9 | 100* | 99.2 | 78.5 | 95.8 | 97.8 |
| NCS | 90.2 | 89.3 | 100* | 99.4 | 86.4 | 97.5 | 98.5 |

- The NCS paper does not include GRA.

**Res-101 surrogates in the original papers:**
- VMI Table 1 (Res-101 against Inc-v3 / Inc-v4 / IncRes-v2 / ens3 / ens4 / IncRes-ens): [VMI PDF](https://arxiv.org/pdf/2103.15571)
  - MI-FGSM: 58.1 / 51.6 / 50.5 / 23.9 / 21.5 / 12.7
  - VMI-FGSM: 75.1 / 68.9 / 70.5 / 45.2 / 41.4 / 30.1
- GRA Table 1 (Res-101 against Inc-v3 / Inc-v4 / IncRes-v2 / ens3 / ens4 / IncRes-ens): [GRA PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhu_Boosting_Adversarial_Transferability_via_Gradient_Relevance_Attack_ICCV_2023_paper.pdf)
  - VTMI: 75.1 / 68.9 / 70.5 / 45.2 / 41.4 / 30.1, average 61.5
  - GRA: 87.1 / 83.0 / 83.8 / 72.3 / 68.4 / 57.8, average 78.8
- PGN Table 1 (Res-101 against Inc-v3 / Inc-v4 / IncRes-v2 / ens3 / ens4 / IncRes-ens): [PGN PDF](https://arxiv.org/pdf/2306.05225)
  - MI: 51.5 / 42.2 / 36.3 / 18.7 / 16.6 / 9.0
  - VMI: 75.0 / 69.2 / 63.0 / 35.9 / 35.7 / 24.1
  - RAP: 80.4 / 75.5 / 68.0 / 40.3 / 39.9 / 30.4
  - PGN: 86.2 / 83.3 / 77.8 / 63.1 / 62.9 / 50.8

### Inferences
- The gap from MI to VMI to PGN/NCS is large on CNN targets. Even so, NCS from ResNet-18 transfers to ViT at only 43.3%, against 58.7% for OPS(10,5,5) at similar cost. Neighbourhood gradient averaging alone appears to plateau for CNN-to-ViT transfer.

### Gaps
- No ResNet-50-surrogate GRA numbers were found in these sources. OPS reports no ResNet-50-surrogate numbers.

---

## Q5. How do they relate to each other and to OPS? Which ideas fit a latent Adam loop?

### Takeaway
- All four, and OPS's perturbation branch, are Monte Carlo estimates of the gradient at uniformly noised neighbours x + U(−r, r) of the current iterate.
- OPS differs by (i) composing each neighbour with an input-transformation operator and (ii) mixing several radii (0.5ε to 3ε) instead of one radius.
- Formally NCS contains RAP (N=1, γ=ξ) and PGN (small ξ, γ=0). VMI is MI plus lagged averaging. GRA is MI plus a similarity-weighted average.
- For an Adam latent loop:
  - The **gradient estimators** transfer directly: GRA's cosine blend, the PGN/NCS descent-shifted neighbours, and VMI's lagged variance term.
  - The **sign-step-specific parts** do not transfer directly: GRA's per-pixel step-decay mask and the L1 momentum normalization. Adam already provides adaptive per-coordinate steps.

### Cited findings
- NCS Theorem 1: "NCS degrades to RAP when: (1) N = 1, (2) γ = ξ". Theorem 2: "NCS degrades to PGN when: (1) ξ is small, (2) γ = 0". Remark: "PGN does not utilize conditional sampling in sub-regions". [NCS v1](https://arxiv.org/pdf/2405.16181v1)
- VMI with β = 0 reduces to MI-FGSM. [VMI PDF](https://arxiv.org/pdf/2103.15571) GRA calls its use of current-iteration neighbours "a major difference between our methods and previous variance tuning". [GRA PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhu_Boosting_Adversarial_Transferability_via_Gradient_Relevance_Attack_ICCV_2023_paper.pdf)
- OPS perturbation sampling: perturbations are sampled uniformly from open balls B_r = {δ : ‖δ‖_∞ < r} for r ∈ R_list = [0.5, …, 3.0]×ε, N_e per ball, giving the set D. Each iteration draws N_e perturbations from D and N_p operators from P (compositions of order k ∈ {1,2,3,4} of basic transforms). The gradient averages over the N_p×N_e (operator, perturbation) pairs plus one base gradient. [OPS PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Boosting_Adversarial_Transferability_through_Augmentation_in_Hypothesis_Space_CVPR_2025_paper.pdf)
- Radii used:
  - VMI: 1.5ε
  - GRA: 3.5ε
  - PGN: 3.0ε
  - NCS: 2.0ε plus a 0.15ε conditional shift
  - OPS: a mixture of 0.5ε to 3.0ε
  - Sources: the respective PDFs cited above.

### Inferences (for the user's SD-VAE latent / Adam / CW-margin / in-loop L-inf 16/255 / OPS 5×4 pipeline)
- **Where to inject the noise.** The four baselines define neighbours in pixel space at radius β·ε. In the latent pipeline the natural equivalent is to decode x = D(z), add pixel noise, and apply the operators, exactly as OPS does. Every method above can then be computed on decoded pixels with one decoder forward per iteration, and the gradient flows back to z through a single decoder backward if the sample losses are summed before backward. Latent-space neighbours (z + noise) would cost one decoder pass per sample and have no ε-radius meaning.
- **GRA cosine blend, cheap to add.** It needs the OPS base gradient G (the 1 in Np·Ne + 1) and the OPS mean Ḡ. Compute s = cos(G, Ḡ) per image and feed s·G + (1−s)·Ḡ to Adam. This adds zero extra gradient evaluations. One caveat: it requires G and Ḡ as separate tensors with respect to z (or with respect to the decoded image), so the base loss and the augmented losses need separate backward passes (or retained graphs) instead of one summed loss.
- **GRA decay indicator: probably redundant with Adam.** It is designed for fixed-size sign steps. Adam's second-moment normalization and the bias-corrected first moment already damp oscillating coordinates. A per-latent-coordinate sign-flip mask on the Adam update is possible but is not motivated by the paper.
- **VMI variance tuning: cheap but probably redundant.** Its estimator v_t = mean_neighbour_grad(t−1) − grad(t−1) is a lagged correction. With OPS averaging already in place, adding v_t to the current averaged gradient roughly double-counts the neighbour mean, so expect a small effect. It is easy to test because it costs no extra gradient evaluations.
- **NCS/PGIA conditional shift, the most promising flatness add-on at zero cost.** Keep the noise samples' "slots" across iterations (fixed i = 1..Ne). Before taking the gradient, shift each pixel-space neighbour by −γ·sign(g̃_{t−2,i} − g̃_{t−1,i}) with γ ≈ 0.15ε, or use the MEF accumulator form +κ·(norm(g_i) − 0.9·prev). The neighbours are resampled every iteration, so only the slot index persists; this is how both NCS and MEF do it. Effect: the OPS average is evaluated at locally worse (lower-loss) neighbours, i.e. maximin. The CW margin loss is compatible, because the gradient direction is all that matters.
- **PGN lookahead: twice the gradient cost.** Apply x* = x' − α·g'/mean|g'| per neighbour and blend (1−δ)g' + δg* with δ = 0.5. At OPS 5×4 this doubles the cost to about 41 per iteration. NCS reports that it beats PGN at half the cost, so PGIA is the better choice under a fixed budget.
- **Normalization interplay.** All the baselines L1-normalize the gradient before momentum, and the sign step then removes the magnitude. With Adam the raw magnitudes matter only through Adam's running statistics. Normalizing each sample's gradient before averaging (as in NCS Eq. 7 or MEF) can stop a few high-loss samples from dominating, and that is worth trying with the CW margin loss, whose gradients can vanish once the margin saturates at κ. This is an inference only.
- **Radius.** All baselines use neighbourhoods of 1.5ε to 3.5ε around the current image. The user's OPS already spans 0.5ε to 3ε, so none of the baselines suggests a radius outside the range OPS already covers.

### Gaps
- No source applies VMI, GRA, PGN or NCS to latent or generative attacks, or to Adam-based optimizers. Every integration point above is an untested inference.
- It is unconfirmed whether OPS's NCS row used the v1 hyperparameters (T=10, μ=1, ξ=2ε, γ=0.15ε) or the MEF code defaults (T=20, μ=0.5). OPS states T=10 and μ=1 for its own method and "consistent with their respective papers" for the baselines.
