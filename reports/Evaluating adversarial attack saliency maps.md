# Score attack saliency against its own artifacts

Papers that build saliency maps from adversarial attacks almost all use one test: **Insertion and Deletion AUC (from RISE) on about 1,000 ImageNet images, run on Inception-v3, ResNet-50 and VGG16**, with ViT-B/16 or MaxViT-T added since 2024. The only extras are infidelity (INFD), throughput (FPS) and, more recently, pointing-game or energy localization. BIG is the one notable exception: it skips insertion and deletion and reports only bounding-box metrics. The numbers are much less solid than the tables suggest. The protocol lives in code rather than in the papers, and small changes to it move the results by more than the claimed gains. The same method (AGI on Inception-v3) scores anywhere from 0.42 to 0.63 insertion across papers. Deletion is so often lost to plain Integrated Gradients that the authors themselves call it unreliable. And the metrics can be gamed by maps that carry no information about the model. Work that uses the perturbation itself as the map (Perceptual Ball, Latent Shift, ACE) adds a stronger warning. On standard classifiers, a raw adversarial perturbation is high-frequency noise. Every positive result depended on a smoothing, perceptual or generative prior, and the one ablation that removed the prior lost pointing-game accuracy. For this project, the prior is the Stable Diffusion VAE. So |x_adv − x| from a ResNet-50 surrogate at 256×256 must be scored with the community's exact insertion/deletion code. It also needs controls that separate what the classifier relies on from what the VAE decoder imprints: the reconstruction residual, a decoded random latent, an edge map, and a randomized-model rerun. Without those controls, a good score cannot be read as faithfulness.

## Two lineages, and only one of them uses insertion/deletion

The AGI-to-FAMPE lineage defines the benchmark everyone else will compare to. AGI integrates gradients along PGD-style steepest-ascent paths toward randomly sampled false classes. It used **step size 0.05, up to 20 steps and 20 classes**, and reported "the average scores over 1000 test examples in ImageNet by InceptionV3 and ResNet152." The paper's sanity checks (model and label randomization) are qualitative only ([AGI paper](https://www.ijcai.org/proceedings/2021/0396.pdf)). The LMBTough group then built a series of follow-ups on this template:

- MFABA, with sign-gradient steps and early stopping ([arXiv 2312.13630](https://arxiv.org/html/2312.13630))
- AttEXplore, using a frequency-domain transfer attack with ε = 48/255, 10 steps and N = 20 ([ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf))
- ISA ([ICML 2024](https://proceedings.mlr.press/v235/zhu24a.html))
- LA ([arXiv 2408.07736](https://arxiv.org/html/2408.07736))
- AttEXplore++, which picks the best transfer attack per model ([arXiv 2412.19523](https://arxiv.org/html/2412.19523v1))
- FAMPE ([arXiv 2510.03245](https://arxiv.org/html/2510.03245))

Each reports Insertion and Deletion on **1,000 ImageNet images**. The baseline sets grow over time, from IG, SM, SG, DeepLIFT, BIG and AGI up to Guided-IG, Fast-IG, EG, MFABA and AttEXplore. Grad-CAM appears only in AttEXplore. There it nearly ties the proposed method on VGG16 (0.3169 against 0.3186 insertion), and later papers quietly dropped it ([AttEXplore](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)).

These papers share one stance on deletion. AttEXplore states that "the importance of the Insertion Score outweighs that of the Deletion Score" ([AttEXplore](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)). AGI says its worse deletion than IG comes from "adversarial effects" ([AGI paper](https://www.ijcai.org/proceedings/2021/0396.pdf)). The pattern recurs in the published tables:

| Paper | Model | Deletion result (lower is better) |
|---|---|---|
| AGI | ResNet152 | AGI-20 0.060 vs IG 0.030 ([AGI](https://www.ijcai.org/proceedings/2021/0396.pdf)) |
| MFABA | ResNet-50 | MFABA is never best; AGI also wins insertion (0.3695 vs 0.3237) ([MFABA](https://arxiv.org/html/2312.13630)) |
| ISA | Inception-v3 | ISA 0.0542 vs Guided-IG 0.0363 ([ISA](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhu24a/zhu24a.pdf)) |
| AttEXplore++ | 3 of 5 models | Worse deletion than AttEXplore ([arXiv 2412.19523](https://arxiv.org/html/2412.19523v1)) |

So the field ranks mainly on insertion, which happens to be the metric attack-path maps win.

Only a few papers add metrics beyond insertion and deletion. AttEXplore and ISA add INFD. On ResNet-50, AttEXplore scores 0.671 against IG's 85.834 ([AttEXplore](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)). FAMPE adds three things. Its pointing game puts a random map at 0.4952 and the best method at 0.7744, which shows how high the chance floor is. It adds an energy ratio. And it adds **paired bootstrap with 10,000 resamples and 95% CIs**, the only real statistical treatment in the lineage ([FAMPE](https://arxiv.org/html/2510.03245)).

BIG takes a different route. It integrates from the closest adversarial point found by a PGD/CW/AutoPGD ensemble. It reports only Loc., Energy Game, Positive Percentage and Concentration, on **1,500 correctly classified ImageNette images whose box covers under 80% of the frame**, using standard and ℓ2-robust ResNet-50 ([BIG](https://ar5iv.labs.arxiv.org/html/2103.11257)). Its standard-ResNet-50 margin over IG is small, 0.38 against 0.34 Loc. The robust model shifts every number upward (BIG Energy Game 0.74 against 0.54). That supports the wider finding that adversarial maps carry more meaning on robust models ([BIG](https://ar5iv.labs.arxiv.org/html/2103.11257)).

## The real protocol lives in `CausalMetric`, and its defaults are contested

The papers describe insertion as "starting from a blank image" ([AGI paper](https://www.ijcai.org/proceedings/2021/0396.pdf)), but the decisive details are only in the code. The AGI, MFABA, AttEXplore and LA repos all use RISE's `CausalMetric` with the following settings:

- **The substrate is `torch.zeros_like` for both deletion and insertion.** RISE defines a blur kernel, but it goes unused.
- **The step is 224 pixels**, giving 225 evaluations on a 224×224 image.
- **The tracked score is the softmax probability of the clean image's top-1 predicted class**, not the ground-truth label.
- **The score is a trapezoid AUC normalized to [0, 1].** AGI is the exception: it uses the plain curve mean, which differs from the AUC by about 0.001–0.002 ([AGI evaluator.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/evaluator.py), [MFABA utils.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/utils.py), [LA eval.py](https://raw.githubusercontent.com/LMBTough/LA/HEAD/eval.py)).

The LMBTough repos put the Normalize layer *inside* the model wrapper. A zero substrate there means a **black** image ([MFABA eval.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/eval.py)). The original RISE code applies the zeros to the *already-normalized* tensor, which makes deleted pixels the dataset-mean colour. RISE also starts insertion from an **11×11, σ = 5 Gaussian blur**, because a constant canvas creates spurious shape evidence, and its batch evaluation uses 1,792-pixel steps ([RISE evaluation.py](https://raw.githubusercontent.com/eclique/RISE/master/evaluation.py), [RISE notebook](https://github.com/eclique/RISE/blob/master/Evaluation.ipynb)). RISE notes that blur "gives higher scores for all methods" ([RISE paper](https://arxiv.org/abs/1806.07421)). Insertion numbers from the two code bases therefore cannot be compared directly. Neither the LMBTough nor the AGI papers say they filter to correctly classified images.

Pixel ranking also differs between repos, and those differences change the scores:

| Code base | How pixels are ranked |
|---|---|
| AGI | Ranks a channel-aggregated H×W map and replaces all three channels at once ([AGI evaluation.py](https://raw.githubusercontent.com/pd90506/AGI/HEAD/evaluation.py)) |
| MFABA, AttEXplore | Rank **each channel separately**, so each step changes different spatial locations per channel ([MFABA utils.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/utils.py)) |
| LA | Flattens all 3×H×W values into one ranking, calling this the fix ([LA evaluation.py](https://raw.githubusercontent.com/LMBTough/LA/HEAD/evaluation.py)) |

LA's own appendix shows its Inception-v3 insertion moving from 0.544 to 0.646 under "replicated protocols" ([LA](https://arxiv.org/html/2408.07736)). FAMPE uses a 101-point grid instead of 225 points ([FAMPE](https://arxiv.org/html/2510.03245)).

The practical rule follows: **no published number is a valid comparison unless the baselines are re-run in the same harness.** AGI's Inception-v3 insertion is reported at 0.561, 0.4629, 0.4243 and 0.6256 in four different papers ([AGI](https://www.ijcai.org/proceedings/2021/0396.pdf), [MFABA](https://arxiv.org/html/2312.13630), [AttEXplore](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf), [ISA](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhu24a/zhu24a.pdf)).

The broader metric literature says the variation is about more than absolute values. It changes **rankings**:

- Tomsett et al. find that AOPC rankings under random-fill and mean-fill correlate at only ρ = 0.58–0.77. Agreement across images (Krippendorff's α) stays at or below 0.48, under the 0.65 reliability threshold. **A model-independent edge detector scores well on LeRF** ([Tomsett et al.](https://ar5iv.labs.arxiv.org/html/1912.01451)).
- ROAD shows that removal metrics leak class information through the *shape* of the mask. With fixed-value imputation, the MoRF and LeRF rankings are uncorrelated (ρ ≈ −0.01). Noisy linear imputation raises that to ρ ≈ 0.6, at under 1% of ROAR's cost ([ROAD](https://arxiv.org/html/2202.00449)).
- Toolkit defaults diverge as well. Quantus Infidelity uses logits, a black baseline and 4×4 patches by default ([Quantus](https://github.com/understandable-machine-intelligence-lab/Quantus/blob/main/quantus/metrics/faithfulness/infidelity.py)). Captum's infidelity is invariant to attribution scale only with `normalize=True` ([Captum](https://captum.ai/api/metrics.html)).
- Sanity checks have their own critique: maps with zero pixel-wise covariance can pass top-down model randomization ([Binder et al.](https://arxiv.org/abs/2211.12486)).

## Raw perturbations need a prior, and the prior becomes the confound

Papers that use the perturbation itself as the explanation fall into two groups.

**Mask and perturbation-saliency papers** score the map like any other attribution, using weak localization, the pointing game and insertion/deletion.

- Meaningful Perturbation evaluates on 5,000 ImageNet images for deletion, about 50k for localization, and about 20k COCO images for the pointing game. Its masks are kept low-resolution, blurred and jittered because unregularized masks produce "sharp, unnatural" artifacts ([Fong & Vedaldi 2017](https://ar5iv.labs.arxiv.org/html/1704.03296)).
- The Perceptual Ball is the closest analogue to this project. It builds saliency from a regularized adversarial perturbation as the channel-mean squared difference, then a Gaussian blur, then normalization to [0, 1]. On 5,000 ImageNet val images with VGG19bn, it reaches **deletion 0.07 against Grad-CAM's 0.11**, but **insertion 0.63 against RISE's 0.65**. The blur σ trades one metric against the other: σ = 0 is best for deletion and σ = 5 for insertion. Removing the perceptual regularizer drops VOC07 pointing accuracy from 85.1/69.0 to **81.2/62.9** ([Elliott et al.](https://ar5iv.labs.arxiv.org/html/1912.09405)).

**Counterfactual-image papers** mostly score the image rather than a map. The DiME/ACE suite measures flip rate, L1/L2/LPIPS, FID/sFID, MNAC/CD, FVA and diversity ([DiME](https://ar5iv.labs.arxiv.org/html/2203.15636), [ACE](https://arxiv.org/html/2303.09962)). DVCE, at ImageNet 256×256, adds user studies and warns that "FID alone is unreliable," because a method that barely edits the image scores well ([DVCE](https://ar5iv.labs.arxiv.org/html/2210.11841)).

**Latent Shift** is the main exception that does score a latent-space difference map as a heatmap. It computes **|D(z) − D(z_λ)| against the autoencoder's own reconstruction, not against the input**, so reconstruction error does not show up as saliency. It then measures IoU after binarizing the map to the top p% of pixels, where p is the ground-truth mask area. It also runs a cascading-randomization check with Spearman correlation ([Latent Shift](https://ar5iv.labs.arxiv.org/html/2102.09475)).

The consensus on why priors are needed is consistent across these papers. For standard models, adversarial examples look like "noisy variants of the input image" ([Tsipras et al.](https://ar5iv.labs.arxiv.org/html/1805.12152)). ACE states plainly that "adversarial attacks cannot be used directly" as counterfactuals for undefended models ([ACE](https://arxiv.org/html/2303.09962)). DVCE needs a 30° cone around a robust model's gradient to produce class features at all ([DVCE](https://ar5iv.labs.arxiv.org/html/2210.11841)). On a standard ResNet-50, the SD-VAE is what turns noise into structure. But the VAE also adds structure of its own: texture and edge detail lost or redrawn by the decoder. That structure correlates with image content whatever the classifier is doing.

There is also a circularity concern. The attack is optimized to lower the predicted-class probability, so deletion partly measures what the attack already optimized. This is the reason the perturbation-mask literature calls deletion favorable to such maps ([Elliott et al.](https://ar5iv.labs.arxiv.org/html/1912.09405)), and why the RISE authors warn that independent pixel masking "may cause adversarial effects" ([RISE paper](https://arxiv.org/abs/1806.07421)).

## The evaluation this project should run

The table below turns the findings into a concrete setup for the |x_adv − x| maps. Two parts of the evidence are unsettled, and where the table relies on them it flags that. First, no published study applies ROAD or edge-map controls to attack-path maps on ImageNet. Second, no protocol exists for saliency derived from a VAE latent space. Both are open gaps, not settled practice ([metric notes: Tomsett](https://ar5iv.labs.arxiv.org/html/1912.01451), [ROAD](https://arxiv.org/html/2202.00449)).

| Design choice | Recommendation | Why |
|---|---|---|
| Data | 1,000 ImageNet val images under a fixed seed, sampled across classes. Keep only images ResNet-50 classifies correctly, and report the filter. Use ILSVRC val boxes for localization. | Matches the size of AGI and its successors. BIG's correct-only, box under 80% filter makes localization meaningful ([BIG](https://ar5iv.labs.arxiv.org/html/2103.11257)). |
| Resolution | State one choice and apply it to every method. Either resize maps and images to 224 and use step = 224, or stay at 256 and use step = 256 (256 steps plus the start). | The 224-pixel step is calibrated for 224×224 ([MFABA utils.py](https://raw.githubusercontent.com/LMBTough/MFABA/HEAD/utils.py)). |
| Insertion/deletion | Run the LMBTough `CausalMetric` unchanged: zero substrate in [0, 1] space (black), predicted-class softmax, trapezoid AUC. Add a second run with RISE settings: mean-colour deletion and blurred-canvas insertion. Report insertion, deletion and insertion − deletion. | Gives direct comparability with one lineage plus a robustness check against the other ([RISE](https://raw.githubusercontent.com/eclique/RISE/master/evaluation.py), [LA](https://raw.githubusercontent.com/LMBTough/LA/HEAD/eval.py)). |
| Map aggregation | Sum |Δ| over channels and rank per pixel, as AGI and RISE do. Also report the flattened 3×H×W ranking, as LA does. Never use a per-channel ranking without saying so. | Ranking choice moves scores by about 0.1 ([LA](https://arxiv.org/html/2408.07736)). |
| Ties | With `--linf-eps`, many pixels saturate at ε. Break ties with the pre-clip or accumulated delta, or with a small blur. | Arbitrary tie order corrupts the curve (inference from the protocol notes). |
| Attack-path baselines | Re-run AGI, BIG, MFABA and AttEXplore from their public repos on the same 1,000 images and the same ResNet-50 weights. | Published numbers are not comparable across harnesses ([AttEXplore repo](https://github.com/LMBTough/ATTEXPLORE)). |
| Standard baselines | IG, SmoothGrad, Grad-CAM, a random map and a centre Gaussian. | Grad-CAM is strong under this metric ([AttEXplore](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)). The random-map pointing game sits near 0.50 ([FAMPE](https://arxiv.org/html/2510.03245)). |
| VAE-artifact controls | (a) The reconstruction residual \|D(E(x)) − x\|. (b) \|D(E(x)+δ_rand) − D(E(x))\| with a random latent δ matched in norm. (c) A Sobel edge map. (d) The project's map recomputed against D(E(x)) instead of x, as Latent Shift does. (e) The \|δ\| from a plain pixel-space PGD attack. | If (a)–(c) score near the method, the metric is measuring the decoder or edges, not the model ([Tomsett](https://ar5iv.labs.arxiv.org/html/1912.01451), [Latent Shift](https://ar5iv.labs.arxiv.org/html/2102.09475)). |
| Localization | Pointing game with no tolerance and energy-in-box, both on ILSVRC val boxes. Optionally add top-p% IoU. | Complements removal metrics, as in BIG, FAMPE and the Perceptual Ball. |
| Removal robustness | ROAD MoRF and LeRF with noisy linear imputation at η ∈ {0.1, …, 0.9}. | Counters mask-shape leakage and the edge-friendly bias of constant fills ([ROAD](https://arxiv.org/html/2202.00449)). |
| Other faithfulness | INFD with Captum `normalize=True`, under both square-patch and Gaussian perturbations, with the settings stated. | Scale-invariant and comparable to AttEXplore's INFD table ([Captum](https://captum.ai/api/metrics.html)). |
| Sanity checks | Re-run the latent attack against a cascade-randomized ResNet-50 and compute Spearman and SSIM against the original maps. Add a robust-versus-standard ResNet-50 comparison. | A map that barely changes after randomization is dominated by the VAE. Read a pass cautiously ([Binder et al.](https://arxiv.org/abs/2211.12486), [Adebayo et al.](https://arxiv.org/abs/1810.03292)). |
| Stability and statistics | Run 3 or more attack seeds and report SSIM or Pearson between maps. Give paired bootstrap 95% CIs (10,000 resamples) for every comparison. | Follows AttEXplore++'s 3 seeds and FAMPE's bootstrap ([AttEXplore++](https://arxiv.org/html/2412.19523v1), [FAMPE](https://arxiv.org/html/2510.03245)). |
| Image-level report | Flip rate, L2/LPIPS of x_adv, and sFID if realism is claimed. | Shows the map comes from a valid, small change ([ACE](https://arxiv.org/html/2303.09962)). |

The project also uses a surrogate. Faithfulness should be scored on **the same ResNet-50 that generated the map**. Scoring on transfer targets measures something else, namely whether the features are shared across models. If that is reported, it needs its own label.

## Conclusion

The literature treats insertion/deletion as a solved benchmark, but it is not. It is a set of undocumented code defaults, and attack-based methods have benefited from both the choice of defaults and the decision to discount deletion. That cuts two ways for this project. Matching the LMBTough harness exactly is the cheapest way to produce numbers reviewers will recognize. But a strong insertion score alone would not show that |x_adv − x| explains ResNet-50. The VAE decoder is a prior that injects image structure, and every successful raw-perturbation explainer so far has been shown to depend on its prior.

The decisive experiments are therefore the controls, not the leaderboard. They are the reconstruction residual, the decoded random latent, the edge map and the randomized-surrogate rerun. If the latent-attack map clearly beats these controls under both substrate conventions and on ROAD, the project can make a claim no attack-path paper has tested. If it does not, the result is still publishable: it would quantify the confound the field has so far argued about only qualitatively.
