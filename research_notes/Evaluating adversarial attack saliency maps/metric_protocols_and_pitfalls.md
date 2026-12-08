# Metric protocols and pitfalls for evaluating saliency / attribution maps (with focus on adversarial-attack-based attribution, ResNet-50 / ImageNet)

Verification legend. **[V]** means I checked it in this session against the primary source text or the official source code. **[R]** means I recalled it from the primary paper but could not re-open the text this session (several PDFs came back unreadable). Check [R] items before quoting exact numbers.

## Q1. Exact definitions and implementation choices of each metric

### Takeaway
Deletion/Insertion (RISE) is the main faithfulness protocol in adversarial-attribution papers (AGI, BIG, MFABA, AttEXplore). The reference implementation makes several silent choices that change the scores: softmax probability of the *predicted* class; deletion fills with `torch.zeros_like` on the *normalized* tensor, which is the ImageNet mean colour, not black; insertion starts from an 11x11, sigma=5 Gaussian blur; the step is 224 or 224*8 pixels; and the AUC is a trapezoid normalized to [0,1]. Every other metric (AOPC, ROAR/ROAD, INFD, max-sensitivity, MPRT, pointing game) also has toolkit-dependent defaults that need to be reported.

### Cited Findings

**Deletion / Insertion (Petsiuk, Das, Saenko, BMVC 2018)**
- [V] Definition: deletion "measures a decrease in the probability of the predicted class as more and more important pixels are removed... A sharp drop and thus a low area under the probability curve (as a function of the fraction of removed pixels) means a good explanation". Insertion "measures the increase in probability as more and more pixels are introduced, with higher AUC indicative of a better explanation." — [RISE paper](https://arxiv.org/abs/1806.07421)
- [V] Rationale for the baselines. Inserting onto a constant canvas creates spurious evidence: an oval region may be classified as "balloon". A blurred canvas avoids sharp edges, and "This strategy gives higher scores for all methods, so we adopt it for insertion." For deletion, blur "does not help" because "a good classifier is usually able to fill in the missing details ... from the small amount of low-frequency information left after blurring", so "we set the image regions to constant values when removing them for the deletion metric". — [RISE paper](https://arxiv.org/abs/1806.07421)
- [V] Algorithm 1 (Appendix A): "According to S, set next N pixels in I to 0", iterated until no pixels are left. The score is AreaUnderCurve(h_i vs i/n). Algorithm 2 starts from I' = Blur(I) and copies the next N pixels of I into I'. — [RISE paper](https://arxiv.org/abs/1806.07421)
- [V] Reference code: `auc(arr) = (arr.sum() - arr[0]/2 - arr[-1]/2) / (arr.shape[0]-1)`, a trapezoid rule over n_steps+1 points on x in [0,1]. Pixel order: `np.flip(np.argsort(explanation.reshape(-1, HW)))`, so most salient first, ordered per *pixel*, and all 3 channels are replaced together. `n_steps = (HW + step - 1)//step`. The tracked class is the top-1 predicted class of the *original* image (`torch.max(pred,1)`), held fixed across steps. — [RISE evaluation.py](https://raw.githubusercontent.com/eclique/RISE/master/evaluation.py)
- [V] Reference notebook: `model = nn.Sequential(models.resnet50(True), nn.Softmax(dim=1))`, so scores are softmax probabilities. Blur kernel `klen = 11; ksig = 5` (`gkern`), applied by conv2d on the normalized tensor. Single-image demo: `CausalMetric(model,'ins',224, substrate_fn=blur)` and `CausalMetric(model,'del',224, substrate_fn=torch.zeros_like)`. Batch evaluation uses `step = 224 * 8` (1792 pixels per step, i.e. 28 steps for 224x224). — [RISE Evaluation.ipynb](https://github.com/eclique/RISE/blob/master/Evaluation.ipynb)
- [V] Inferred from the code: `torch.zeros_like` acts on the ImageNet-normalized tensor, so a "deleted" pixel becomes the dataset-mean colour (~[0.485,0.456,0.406]), not black. Implementations that zero the [0,1] image (black) are not equivalent. — [RISE evaluation.py](https://raw.githubusercontent.com/eclique/RISE/master/evaluation.py), [Tomsett et al. 2020](https://ar5iv.labs.arxiv.org/html/1912.01451), which notes that mean replacement "effectively sets them to 0 after input standardization".
- [V] Reference numbers, ImageNet val, ResNet-50: Grad-CAM del 0.1232 / ins 0.6766; sliding window 0.1421 / 0.6618; LIME 0.1217 / 0.6940; RISE 0.1076±0.0005 / 0.7267±0.0006. VGG16: RISE 0.0980 / 0.6663. RISE used 8000 masks for ResNet-50 and a 7x7 grid at 224x224. — [RISE paper](https://arxiv.org/abs/1806.07421)
- [V] AttEXplore (ICLR 2024) reports Insertion Score, Deletion Score and an "INFD SCORE TESTS" appendix (Table 8) on Inception-v3, ResNet-50, VGG16 and ViT-B/16. On ViT-B/16 it reports AttEXplore ins 0.470 / del 0.062 and IG 0.346 / 0.051. — [AttEXplore supplementary](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Supplementary-Conference.pdf); code: [LMBTough/ATTEXPLORE](https://github.com/LMBTough/ATTEXPLORE)
- [V] The MFABA README only says "Insertion score (the higher the better), deletion score (the lower the better), and AUC (the higher the better)" and points to `example.ipynb`. It gives no parameters. — [MFABA repo](https://github.com/LMBTough/MFABA)

**Pixel flipping / MoRF / LeRF / AOPC**
- [R] Bach et al. 2015 (LRP, PLoS ONE): pixel flipping flips the most relevant pixels first and tracks the drop in classifier score. — [Bach et al. 2015](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0130140)
- [R] Samek et al. 2017 (IEEE TNNLS): region perturbation, MoRF order. AOPC = (1/(L+1)) * < sum_{k=0..L} [ f(x^(0)) - f(x^(k)) ] >_{p(x)}, with higher MoRF AOPC better. In the paper's setup, 9x9 non-overlapping regions are replaced by uniform random values, L = 100 steps, on ILSVRC2012, SUN397 and MIT Places. LeRF is the reverse order, and there a small drop is good. — [Samek et al., arXiv 1509.06321](https://arxiv.org/abs/1509.06321)
- [V] Tomsett et al. compute AOPC (MoRF/LeRF) with mean or random-RGB replacement. They use 100 random orderings as the baseline, and Faithfulness F (Pearson correlation between per-pixel relevance and output change, 100 random pixels). — [Tomsett et al. 2020](https://ar5iv.labs.arxiv.org/html/1912.01451)

**ROAR (Hooker et al., NeurIPS 2019)**
- [R] Replace the top-t fraction of pixels (t in {10,30,50,70,90}%) ranked by each attribution with the per-channel mean. Then *retrain* a ResNet-50 from scratch on the modified ImageNet train set (5 independent runs per point) and measure test accuracy on the modified test set. Retraining removes the train/test distribution shift. Finding: IG, gradient and GB were no better than a random ranking, while SmoothGrad-Squared and VarGrad were far better. — [Hooker et al., arXiv 1806.10758](https://arxiv.org/abs/1806.10758)

**ROAD (Rong et al., ICML 2022)**
- [V] Results "are strongly affected by information leakage through the shape of the removed pixels as opposed to their actual values". "The binary mask itself can leak class information". On CIFAR-10, a ResNet-18 trained only on binary masks reaches ~80% accuracy for IG-SG masks, versus ~85% on full images. — [ROAD paper](https://arxiv.org/html/2202.00449)
- [V] Noisy Linear Imputation: each removed pixel is the weighted mean of its neighbours (direct neighbours w=1/6, diagonals w=1/12), solved as a sparse linear system, plus noise σ=0.1. — [ROAD paper](https://arxiv.org/html/2202.00449)
- [V] With fixed (mean) imputation, rankings flip: "IG-SG is the worst in MoRF and the best in LeRF". Spearman correlation between MoRF and LeRF rankings is −0.01 (retrain, fixed) vs 0.61 (retrain, linear), and 0.01 vs 0.58 without retraining. Retrain vs no-retrain: MoRF 0.15 (fixed) vs 0.84 (lin), LeRF 0.09 vs 0.94. "Some inconsistencies still remain". — [ROAD paper](https://arxiv.org/html/2202.00449)
- [V] Cost (IG, GTX 2080Ti): ROAR 3903 s (100%), ROAD 33.3 s (0.9%). Removal fractions η ∈ {0,0.1,0.2,0.3,0.4,0.5,0.7,0.9}. The paper gives no recommended fraction. Main experiments are on CIFAR-10 / ResNet-18, with Food-101 / ResNet-50 for generalisation. **Not ImageNet.** — [ROAD paper](https://arxiv.org/html/2202.00449)

**Infidelity and sensitivity (Yeh et al., NeurIPS 2019)**
- [R] INFD(Φ,f,x) = E_{I∼μ_I}[ (Iᵀ Φ(f,x) − (f(x) − f(x − I)))² ]. Perturbation choices in the paper: Gaussian noisy baseline, and square-patch removal (the "Square" setting). SENS_MAX(Φ,f,x,r) = max_{‖y−x‖≤r} ‖Φ(f,y) − Φ(f,x)‖. Infidelity is minimised by an explanation that is optimal with respect to μ_I. Smoothing explanations (SmoothGrad-like) lowers both infidelity and sensitivity. — [Yeh et al., arXiv 1901.09392](https://arxiv.org/abs/1901.09392); reference code [infid_sen_utils.py](https://github.com/chihkuanyeh/saliency_evaluation/blob/master/infid_sen_utils.py)
- [V] Captum `infidelity`: no default `perturb_func` (the user must supply one), `n_perturb_samples=10`, `normalize=False`. When `normalize=True` it rescales by β = E[IᵀΦ(f(x)−f(x−I))]/E[(IᵀΦ)²] "so the infidelity value is invariant to constant scaling of the attribution values". Captum `sensitivity_max`: default perturbation is uniform in an L∞ ball with `perturb_radius=0.02`, `n_perturb_samples=10`, `norm_ord='fro'`. — [Captum metrics API](https://captum.ai/api/metrics.html)
- [V] Quantus `Infidelity`: square patches by default (`perturb_patch_sizes=[4]`), `perturb_baseline="black"`, `n_perturb_samples=10`, `loss_func="mse"`, `abs=False`, `normalise=False`, `softmax=False` (so logits by default). Quantus notes that the original code supports Gaussian noise and squared patches, "we use squared patches as the default option". — [Quantus infidelity.py](https://github.com/understandable-machine-intelligence-lab/Quantus/blob/main/quantus/metrics/faithfulness/infidelity.py)
- [V] Quantus `MaxSensitivity`: `nr_samples=200`, uniform noise with `lower_bound=0.2` (U[−0.2,0.2] when `upper_bound=None`), and the score is ‖Φ(x)−Φ(x')‖_F / ‖Φ(x)‖_F, i.e. normalised by the original map's norm. Quantus `LocalLipschitzEstimate`: `nr_samples=200`, Gaussian noise mean 0, std 0.1. — [Quantus max_sensitivity.py](https://github.com/understandable-machine-intelligence-lab/Quantus/blob/main/quantus/metrics/robustness/max_sensitivity.py), [local_lipschitz_estimate.py](https://github.com/understandable-machine-intelligence-lab/Quantus/blob/main/quantus/metrics/robustness/local_lipschitz_estimate.py), [perturb_func.py](https://github.com/understandable-machine-intelligence-lab/Quantus/blob/main/quantus/functions/perturb_func.py)
- [R] Local Lipschitz (Alvarez-Melis & Jaakkola 2018): L̂(x) = max_{x'∈B_ε(x)} ‖Φ(x)−Φ(x')‖₂ / ‖x−x'‖₂. — [arXiv 1806.08049](https://arxiv.org/abs/1806.08049)

**Sanity checks (Adebayo et al., NeurIPS 2018)**
- [R] Model parameter randomisation: cascading (top layer down to the input) and independent per-layer re-initialisation of Inception-v3 on ImageNet. Maps are compared with Spearman rank correlation (with and without absolute value), SSIM and HOG similarity. Data randomisation: retrain on permuted labels and compare. A method "passes" if its maps change substantially. Gradient and GradCAM pass; Guided Backprop and Guided GradCAM fail. — [Adebayo et al., arXiv 1810.03292](https://arxiv.org/abs/1810.03292)
- [V] Quantus `MPRT`: default similarity Spearman (the original paper "multiple distance measures... Spearman... HOG and SSIM. We have set Spearman as the default value"), `layer_order="top_down"`, `seed=42`, `abs=True`, `normalise=True` (normalise_by_max). — [Quantus mprt.py](https://github.com/understandable-machine-intelligence-lab/Quantus/blob/main/quantus/metrics/randomisation/mprt.py)
- [V, from abstract/snippets] Critique: Binder et al. (CVPR 2023) show that maps with zero pixel-wise covariance can score highly on top-down randomisation checks. Top-down randomisation also keeps activation scales, so explanations can only be expected to change to a limited degree. They conclude these checks are inadequate for ranking attribution methods. — [Binder et al., arXiv 2211.12486](https://arxiv.org/abs/2211.12486)
- [R] Further critiques: Yona & Greenfeld 2021, "Revisiting Sanity Checks for Saliency Maps" ([arXiv 2110.14297](https://arxiv.org/abs/2110.14297)); Hedström et al. 2023, "Sanity Checks Revisited", which proposes smooth MPRT and efficient MPRT (eMPRT) ([arXiv 2401.06465](https://arxiv.org/abs/2401.06465)). I did not verify their contents this session.

**Robustness / fragility of explanations**
- [V] Dombrowski et al. 2019 loss: L = ‖h(x_adv) − h_t‖² + γ‖g(x_adv) − g(x)‖², clamping x_adv to a valid image after each step. "We sum over the absolute values of the channels of the explanation map to get the relevance per pixel." "We normalize the sum of the explanation maps to be one and the images to have values between 0 and 1." Metrics: SSIM, PCC, MSE. Setup: 100 random image pairs per method, pretrained VGG-16, ImageNet, "a few thousand iterations of gradient descent". Remedy: β-smoothing (replace ReLU with softplus_β; smaller β gives provably more robust explanations). — [Dombrowski et al., arXiv 1906.07983](https://arxiv.org/abs/1906.07983)
- [R] Ghorbani, Abid, Zou (AAAI 2019): attacks are random-sign, top-k (reduce mass on the original top-k features) and mass-center shift, under an L∞ budget (ε up to 8/255 on ImageNet with SqueezeNet, from memory). Metrics: top-k intersection (k=1000 for ImageNet), Spearman rank correlation, and centre-of-mass L2 displacement. — [Ghorbani et al., arXiv 1710.10547](https://arxiv.org/abs/1710.10547)

**Localisation**
- [V] Pointing game as used by RISE: a hit if the highest-saliency point lies in a ground-truth box; accuracy = #Hits/(#Hits+#Misses), averaged over categories. — [RISE paper](https://arxiv.org/abs/1806.07421)
- [R] The original Zhang et al. (Excitation Backprop) protocol allows a 15-pixel tolerance around the annotation. — [Zhang et al., arXiv 1608.00507](https://arxiv.org/abs/1608.00507)
- [V] Quantus `PointingGame` has no pixel tolerance: a hit if any argmax pixel is in the mask. Its `weighted=True` option rewards small masks (1 − mask_area/image_area), and `normalise=True` is the default. — [Quantus pointing_game.py](https://github.com/understandable-machine-intelligence-lab/Quantus/blob/main/quantus/metrics/localisation/pointing_game.py)
- [R] Energy-based pointing game (Score-CAM, Wang et al. CVPRW 2020): Proportion = Σ_{(i,j)∈bbox} L(i,j) / Σ_{(i,j)} L(i,j). This is the fraction of saliency energy inside the box, with the map binarised by the box. — [Score-CAM, arXiv 1910.01279](https://arxiv.org/abs/1910.01279)
- [R] ImageNet bounding-box localisation (CAM / Grad-CAM): threshold the map (Grad-CAM uses 15% of max), take the box around the largest connected component, and count correct if IoU ≥ 0.5 with the ground truth. Report top-1/top-5 localisation error on ILSVRC val. — [Grad-CAM, arXiv 1610.02391](https://arxiv.org/abs/1610.02391)

### Inferences
- A faithful re-implementation of "RISE deletion/insertion" for ResNet-50 should use: softmax probability of the original top-1 class; per-pixel ordering of the channel-aggregated map; deletion filled with the normalized-space zero (mean colour); insertion from the 11x11, σ=5 Gaussian blur; trapezoid AUC over x∈[0,1]; and the step size reported (224 or 1792 pixels).
- Quantus defaults differ from the original papers (logits not softmax, black baseline, 4x4 patches, different noise magnitudes). Quantus numbers are therefore not directly comparable to paper-reported INFD or SENS values unless the parameters are pinned.

### Gaps
- I could not read the exact INFD settings (perturbation type, number of samples, scaling) used by AttEXplore/MFABA. The supplement PDF tables were unreadable after text extraction, and the README lacks them. They need to be checked in the repos' evaluation scripts.
- The number of ImageNet images used in AGI/BIG/MFABA/AttEXplore evaluations was not verified.
- The step size behind RISE's Table 1 (224 vs 1792) is not stated in the paper.

## Q2. Recommended settings and how results change with these choices

### Takeaway
No metric has a settled "correct" setting. The baseline or imputation choice, the ordering direction (MoRF vs LeRF), logits vs probability, and normalisation each change method *rankings*, not just absolute values. The recommended practice is to report several metrics, fix every parameter, average over many images, and include a random-map baseline.

### Cited Findings
- [V] Rankings depend on the perturbation method. AOPC_MoRF under random vs mean perturbation correlates only at ρ=0.58–0.77 across methods. LeRF rankings are roughly the reverse of MoRF rankings. Krippendorff's α across images is at most 0.48 (AOPC_MoRF, L=100, mean), below the 0.65 reliability threshold. Faithfulness F reaches only α=0.18. "saliency metrics can be statistically unreliable and inconsistent". "developers of saliency methods should not rely on a single metric". — [Tomsett et al. 2020](https://ar5iv.labs.arxiv.org/html/1912.01451)
- [V] An edge detector (model-independent) scores well on AOPC_LeRF. Tomsett et al. use this as an example of how metrics can be "tricked". — [Tomsett et al. 2020](https://ar5iv.labs.arxiv.org/html/1912.01451)
- [V] Imputation choice flips MoRF/LeRF agreement from ρ≈0 (fixed value) to ρ≈0.6 (noisy linear). ROAD is the cheap way to reduce the mask-shape leakage confound. — [ROAD paper](https://arxiv.org/html/2202.00449)
- [V] The blurred-canvas insertion "gives higher scores for all methods" than a constant canvas, so insertion numbers with different start images are not comparable. — [RISE paper](https://arxiv.org/abs/1806.07421)
- [V] RISE ran each method once (RISE itself 3 runs) over the ImageNet val split. — [RISE paper](https://arxiv.org/abs/1806.07421)
- [V] MetaQuantus evaluates metrics by "resilience to noise and reactivity to randomness" and is intended for estimator selection and hyperparameter tuning. Different quality estimators produce conflicting rankings "in the absence of ground truth explanation labels". — [Hedström et al., arXiv 2302.07265](https://arxiv.org/abs/2302.07265)
- [V] Captum's `normalize=True` makes infidelity invariant to scaling of the attribution. Without it, INFD depends on the attribution's magnitude, so methods with differently scaled outputs are not comparable. — [Captum metrics API](https://captum.ai/api/metrics.html)
- [V] Quantus max-sensitivity divides by ‖Φ(x)‖, Captum's does not. Their outputs differ in scale and meaning. — [Quantus max_sensitivity.py](https://github.com/understandable-machine-intelligence-lab/Quantus/blob/main/quantus/metrics/robustness/max_sensitivity.py), [Captum metrics API](https://captum.ai/api/metrics.html)

### Inferences
- A suggested ResNet-50 protocol:
  - Deletion/insertion with RISE settings, plus a random-map and a centre-Gaussian baseline row.
  - At least 1000 ImageNet val images (5000 is common), with mean ± standard error.
  - Steps of 224 pixels (full curve) or ≤1% of pixels per step.
  - ROAD MoRF and LeRF with noisy linear imputation at several fractions.
  - INFD with both square-patch and Gaussian perturbations, `normalize=True`.
  - Max-sensitivity at a stated radius on the [0,1] scale.
  - MPRT plus a check for sign or abs handling.
- Because adversarial-attribution maps are signed accumulations of gradient × Δx, state whether you rank on the raw signed sum, the channel-summed |·|, or the positive part. This changes deletion order.

### Gaps
- I found no primary-source study that systematically sweeps deletion step size on ImageNet ResNet-50. Its effect is believed small for AUC but is unquantified here.
- No canonical "number of images" recommendation was found.

## Q3. Which choices make cross-paper comparisons invalid; specific concerns for adversarial-perturbation saliency

### Takeaway
Numbers are not comparable across papers when any of the following differ: softmax vs logit, black vs mean vs blur fill, step size or number of steps, AUC normalisation, the tracked class (predicted vs ground-truth), image subset, preprocessing (fill applied before or after normalisation), or map post-processing (abs, channel-sum, smoothing, upsampling). Adversarial-attack maps add their own risks. They are high-frequency and sparse, which suits deletion curves with constant fills: they create off-manifold, edge-like evidence and inflate deletion by inducing adversarial-like effects rather than removing evidence. They are also fragile under the robustness metrics. Reconstruction or generator artifacts (e.g. VAE-decoded deltas) can align with model-independent image structure, which edge-detector controls and randomisation tests are meant to catch.

### Cited Findings
- [V] RISE warns that "Masking pixels independently may cause adversarial effects: a slight change in pixel values may cause significant variation in the model's confidence scores". This is why RISE upsamples smooth masks. — [RISE paper](https://arxiv.org/abs/1806.07421)
- [V] Removal results are confounded by mask shape (class leakage), and fixed-value imputation is trivially detectable. — [ROAD paper](https://arxiv.org/html/2202.00449)
- [V] Edge detection, a model-independent map, can score well on LeRF-type metrics. — [Tomsett et al. 2020](https://ar5iv.labs.arxiv.org/html/1912.01451)
- [V] Explanations can be arbitrarily manipulated by "visually hardly perceptible perturbations". Gradient-based maps are fragile because of high curvature, and β-smoothing helps. — [Dombrowski et al. 2019](https://arxiv.org/abs/1906.07983)
- [V] Uninformative maps (zero pixel-wise covariance) can pass top-down randomisation checks. — [Binder et al. 2023](https://arxiv.org/abs/2211.12486)
- [V] AttEXplore reports insertion and deletion separately per method, and deletion rankings sometimes disagree with insertion. On ViT-B/16, SG has the best deletion (0.035) while AttEXplore has the best insertion (0.470). — [AttEXplore supplementary](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Supplementary-Conference.pdf)
- [V] RISE tracks the predicted class of the clean image. Papers that track the ground-truth label, or the class at each perturbed step, produce different numbers. — [RISE evaluation.py](https://raw.githubusercontent.com/eclique/RISE/master/evaluation.py)

### Inferences
- Deletion with a constant fill rewards maps that pick high-frequency or edge pixels. Removing such pixels creates sharp artificial edges and off-manifold inputs, and the probability can collapse for reasons unrelated to the evidence. Always pair deletion with insertion, which starts from a blurred canvas and is less exposed to this. Also report ROAD (noisy linear imputation), which is built to remove shape and edge leakage. The more robust single summary is insertion − deletion (sometimes reported as "AUC"/"Overall" in this literature, as the MFABA README hints, though I did not confirm its exact definition).
- For latent-space or VAE-decoded perturbation maps: run an "attack-without-model" control (decode a random latent delta, or use the VAE reconstruction residual |x − D(E(x))|) as a saliency baseline. Any metric where this control is competitive is measuring image or decoder structure, not model reasoning. Add an edge-detector (Sobel) baseline, following Tomsett and Adebayo.
- Run MPRT or data randomisation on the attacked model. If the map barely changes after the classifier is randomised, it is dominated by generator or reconstruction artifacts. Binder et al.'s critique means passing is not proof of quality.
- Sensitivity and robustness: adversarial-attribution maps depend on a stochastic or iterative attack, so report seed variance (re-run the attack with a different seed and compute SSIM, PCC or Spearman between maps) next to max-sensitivity. Use Dombrowski's normalisation (channel-sum of |·|, sum-to-one) before computing SSIM, PCC or MSE.
- Before comparing deletion values to published ones, check that the map is upsampled to 224x224 and aggregated over channels the same way. A 7x7 or 14x14 map upsampled bilinearly has many ties, and tie order (argsort stability) then affects the curve.
- If an in-loop L∞ budget is used (e.g. `--linf-eps`), the resulting |Δx| map is clipped and saturates at ε. Many pixels then tie at the maximum, and ranking within ties becomes arbitrary. Rank on a pre-clip or accumulated attribution, or break ties with a secondary score.

### Gaps
- I found no primary study measuring how often adversarial-attribution maps (AGI, BIG, MFABA, AttEXplore) correlate with edge maps, nor any that applies ROAD to them on ImageNet. This is an open evaluation gap.
- I found no published protocol specific to VAE/latent-space-derived saliency maps.
