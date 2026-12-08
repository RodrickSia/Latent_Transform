# Evaluating Explanations Derived from Adversarial / Counterfactual Examples (perturbation or |x_cf - x| as the explanation)

Scope: papers where the explanation is a perturbation (pixel-space mask/delta, or a generative-model latent shift) or the difference map between a counterfactual and the input. Gradient path-integral methods (IG, AGI) are out of scope. All facts were extracted from primary full texts (arXiv/ar5iv HTML). Where the extraction could not confirm a detail, it is marked as uncertain or listed under Gaps.

---

## 1. Which metrics are used to evaluate perturbation/counterfactual explanations?

### Takeaway
There are two separate evaluation families. (a) Mask/perturbation-saliency papers (Fong & Vedaldi 2017/2019, Elliott et al. perceptual ball) score the map like any attribution: ImageNet weak localization (bbox IoU>=0.5 error), the pointing game (VOC07/COCO14), and deletion/insertion AUC. (b) Counterfactual-image papers (DiME, ACE, DVCE, StylEx, Latent Shift) score the counterfactual image itself: flip rate/validity, proximity (L1/L2/LPIPS), realism (FID/sFID), sparsity/attribute change (MNAC, CD via an oracle), identity (FVA/FS/S3), COUT, diversity (LPIPS), and human studies. Few papers in family (b) turn the difference map into a heatmap and score it against ground truth. Latent Shift (IoU with segmentation masks) is the main exception.

### Cited Findings

**Fong & Vedaldi 2017, "Meaningful Perturbation" (ICCV 2017)**
- How the mask is made. The method learns a mask m that "deletes" regions using a blur (sigma0=10, the default), a constant fill, or noise. It minimizes the target softmax score plus an L1 penalty on (1-m) and a TV penalty. Adam, lr 0.1, 300 iterations, lambda1=1e-4, lambda2=1e-2, beta=3. A 28x28 mask (GoogLeNet) is upsampled x8 and blurred with sigma=5, with random jitter up to 4 px per iteration. — [Fong & Vedaldi 2017](https://ar5iv.labs.arxiv.org/html/1704.03296)
- Deletion/representativeness test. Masks are thresholded at alpha in [0,0.95] and applied to 5,000 ImageNet images with the three perturbation types. Scores are normalized between the original image and a fully blurred one. A minimality test finds the smallest blurred box that gives 80/90/95/99% suppression (figure only, no numbers). — [Fong & Vedaldi 2017](https://ar5iv.labs.arxiv.org/html/1704.03296)
- ImageNet weak localization on about 50k val images (IoU>=0.5; value, energy and mean thresholding; thresholds tuned on a held-out set). Mask error: 44.0 (value) / 43.1 (energy) / 43.2 (mean). Comparisons: Grad 46.0/43.9/41.7, Grad-CAM 48.1/48.0/47.5, Occlusion 51.2/49.4/48.6, Excitation BP 46.1/38.7/39.0. The mask is best only under value thresholding. — [Fong & Vedaldi 2017](https://ar5iv.labs.arxiv.org/html/1704.03296)
- Pointing game on a COCO val subset (N about 20k), All/Diff precision: Mask 37.49/30.64, Grad-CAM 41.10/30.59, Occlusion 44.50 (All), Contrastive Excitation BP 50.95 (All). The authors say the method struggles on small objects because of the L1/TV regularization. — [Fong & Vedaldi 2017](https://ar5iv.labs.arxiv.org/html/1704.03296)
- Animal-part test: 3,558 images from 76 classes, scoring mean heatmap intensity at eye and foot keypoints. Example feet:eyes ratios: tigers (N=25) 3.82, bisons (N=22) 1.07. — [Fong & Vedaldi 2017](https://ar5iv.labs.arxiv.org/html/1704.03296)
- Adversarial-example experiment (one-step iterative method, eps=8). An AlexNet trained on mask heatmaps separates clean from adversarial images with 93.6% accuracy (4,000 train / 1,000 val). Applying the learned mask to 5,000 adversarial images restores the clean top-1 prediction 40.64% of the time. — [Fong & Vedaldi 2017](https://ar5iv.labs.arxiv.org/html/1704.03296)

**Fong, Patrick & Vedaldi 2019, "Extremal Perturbations" (ICCV 2019)**
- Definition. For a fixed area fraction a, the mask maximizes the model output. The area constraint is R_a(m)=||vecsort(m)-r_a||^2. Masks are made smooth by max-convolution / smooth-max of a low-resolution parameter map, and the perturbation is a blur pyramid. — [Fong et al. 2019](https://ar5iv.labs.arxiv.org/html/1910.08485)
- Pointing game, All/Difficult (%), averaged over 3 runs. VOC07 test (4,952 images): VGG16 88.0/76.1, ResNet50 88.9/78.7. COCO14 val (about 50k): VGG16 51.5/45.9, ResNet50 56.5/51.5. For comparison, Grad-CAM scores 86.6/74.0, 90.4/82.3, 54.2/49.0, 57.3/52.3 and RISE 86.9/75.1, 86.4/78.8, 50.8/45.3, 54.7/50.0. The method wins only on VOC07-VGG16. — [Fong et al. 2019](https://ar5iv.labs.arxiv.org/html/1910.08485)
- Monotonicity: the score is non-decreasing in area for 98.45% of ImageNet val images. The paper reports no deletion/insertion metric. The Adebayo weight-randomization sanity check is qualitative only. — [Fong et al. 2019](https://ar5iv.labs.arxiv.org/html/1910.08485)

**Elliott, Law & Russell, "Explaining Classifiers using Adversarial Perturbations on the Perceptual Ball" (CVPR 2021; arXiv 1912.09405)**. This is the closest match to "the PGD delta is the saliency map."
- How the map is made. An adversarial perturbation minimizes a margin loss plus a "perceptual" penalty on the norms of internal-layer activation changes, plus an L2 penalty. Saliency = per-pixel squared difference averaged over channels, then Gaussian blur (sigma), then normalization to [0,1] for localization. Settings: T=-2, lambda'=10000, lambda=1 for localization and insertion/deletion; T=-10, lambda'=1000 for the pointing game. Layer sets: ReLU 4-9 / 0-14 / 0-12; ReLU 9 (sigma=48) or ReLU 12 (sigma=30) for pointing. — [Elliott et al.](https://ar5iv.labs.arxiv.org/html/1912.09405)
- Weak localization (VGG19bn, first 2,000 ImageNet val images, value-threshold error, lower is better): Ours-guided 0.41, Ours-unguided 0.44, Grad-CAM 0.49, RISE 0.51, Extremal 0.55. — [Elliott et al.](https://ar5iv.labs.arxiv.org/html/1912.09405)
- Deletion/insertion (averaged over 5,000 ImageNet val images): deletion Ours (sigma=0) 0.07 vs Grad-CAM 0.11 and RISE 0.12, lower is better. Insertion: RISE 0.65, Grad-CAM 0.64, Ours (sigma=5) 0.63. Blurring the map trades deletion score for insertion score. — [Elliott et al.](https://ar5iv.labs.arxiv.org/html/1912.09405)
- Pointing game on VOC07 (multi-label VGG16), std/difficult: Extremal 88.0/77.3, Grad-CAM 86.6/74.0, RISE 86.7/75.4, Ours 85.1/69.0, Ours without the perceptual term ("NoPer") 81.2/62.9. — [Elliott et al.](https://ar5iv.labs.arxiv.org/html/1912.09405)

**DiME, Jeanneret, Simon & Jurie (ACCV 2022; arXiv 2203.15636)**. These are counterfactual-image metrics, and they became the standard CelebA protocol.
- FR = flip ratio. FID is computed on successful CEs only. FID+ uses an equal number of CEs per method, repeated 10 times. FVA = fraction of faces whose VGGFace2-ResNet50 cosine similarity to the CE is above 0.5. MNAC = mean number of attributes flipped by an oracle (VGGFace2 ResNet50 fine-tuned on CelebA). CD = sum over attributes of |c_qa - c_qa^M|, the gap between true attribute correlations and the oracle-measured change correlations. BKL = 1 - p(target). L1 is computed on successful CEs. Diversity = mean pairwise LPIPS over 5 runs. — [DiME](https://ar5iv.labs.arxiv.org/html/2203.15636)
- CelebA 128x128, DenseNet121 classifier, Smile and Young attributes. DiME results: Smile FID 3.17, FVA 98.3, MNAC 3.72; Young FID 4.15, FVA 95.3, MNAC 3.13. DiVE: Smile 29.4/97.3; Young 33.8/98.2/4.58. FR is 97.6% (Smile) and 98.9% (Young), versus DiVE 44.6% (Smile). LPIPS diversity: DiME 0.213 vs DiVE 0.044. CD: DiME 2.30 vs DiVE100 2.36. — [DiME](https://ar5iv.labs.arxiv.org/html/2203.15636)
- Ablation (Smile). Applying the classifier to noisy z_t ("Direct") gives FR 19.7. A naive per-step input gradient gives FR 70.0. With no guidance FR is 8.6. DiME costs about 1,800 DDPM calls per explanation. — [DiME](https://ar5iv.labs.arxiv.org/html/2203.15636)

**ACE, Jeanneret, Simon & Jurie, "Adversarial Counterfactual Visual Explanations" (CVPR 2023; arXiv 2303.09962)**
- Adds three things to the DiME set. sFID: split the data, generate counterfactuals for one half, compare against the other half, and average over 10 splits. S3: SimSiam cosine similarity, the non-face analogue of FS (face-encoder similarity). COUT: transition probabilities between input and CE. — [ACE](https://arxiv.org/html/2303.09962)
- Headline results. CelebA Smile FID: DiME 3.17, ACE-L1 1.27, ACE-L2 1.90. MNAC: DiME 3.72, ACE-L1 2.94. FVA: DiME 98.3, ACE 99.9. CelebA-HQ Smile FID: DiME 18.1, ACE-L1 3.21. CelebA-HQ Age FID: DiME 18.7, ACE-L1 5.31; DiME is better on sFID and on some COUT/CD values. BDD-OIA FID: DiME 13.70, ACE-L1 2.09; FR 91.68 vs 99.91 (L1) / 100.0 (L2). BDD100k FID: DiME 7.94, ACE-L1 1.02; FR 90.5 vs 99.9. — [ACE](https://arxiv.org/html/2303.09962)
- ImageNet (ResNet50, three binary class pairs) flip rates, L1 / L2: Zebra-Sorrel 47.0/81.0, Cheetah-Cougar 77.0/95.0, Egyptian-Persian cat 85.0/97.0. The authors say CE methods still need better testbeds for complex datasets. — [ACE](https://arxiv.org/html/2303.09962)
- Diversity: ACE sigma_L = 0.110 (0.1436 with re-spacing) vs DiME 0.213. The authors attribute part of DiME's diversity to background edits. — [ACE](https://arxiv.org/html/2303.09962)

**DVCE, Augustin, Boreiko, Croce & Hein (NeurIPS 2022; arXiv 2210.11841)**. ImageNet 256x256.
- Metrics: L1 / L1.5 / L2 distance, LPIPS, mean target confidence (validity), FID, plus a user study. On MNR-RN50 (robust ResNet-50): DVCE L1 12799, L1.5 293, L2 48, LPIPS 0.35, confidence 0.932, FID 17.6. L1.5-SVCE: 5139 / 139 / 26 / 0.20 / 0.945 / 25.6. Blended Diffusion: 35678 / 722 / 108 / 0.58 / 0.825 / 27.9. — [DVCE](https://ar5iv.labs.arxiv.org/html/2210.11841)
- The paper warns that "FID alone is unreliable" because a method that barely changes the image scores well. It therefore uses a cross-over FID scheme (details in the appendix). — [DVCE](https://ar5iv.labs.arxiv.org/html/2210.11841)
- User study, DVCE / L1.5-SVCE / BD. Meaningful: 62.0 / 48.4 / 38.7%. Realistic: 34.7 / 24.6 / 52.2%. Subtle: 45.0 / 50.6 / 31.0%. The extraction reported "2,020 users" as the participant count. This number is UNCERTAIN; it may be garbled or refer to something else, so verify in the paper's appendix. — [DVCE](https://ar5iv.labs.arxiv.org/html/2210.11841)

**StylEx, Lang et al., "Explaining in Style" (ICCV 2021; arXiv 2104.13369)**
- Attributes are StyleSpace coordinates chosen by AttFind, which greedily picks the coordinates with the largest mean logit change. Evaluation: (i) a user study that measures how accurately users identify an attribute from the top-6 list. Gender: StylEx 0.96 vs Wu et al. 0.783. Age: 0.983 vs 0.85. Plants: 0.916 vs 0.91. Cats/Dogs: 0.933 vs 0.65. (ii) Sufficiency: the % of 1,000 random images flipped by the top-10 attributes. Gender 83.2% vs 14.3%, Age 93.9% vs 16.9%, Cats/Dogs 25.0% vs 1.0% (94% needs 40 attributes), Wild cats 66.7%, Plants 91.2%, Retina 100% vs 0%. — [StylEx](https://ar5iv.labs.arxiv.org/html/2104.13369)
- Datasets: AFHQ, FFHQ (not CelebA-HQ), Plant-Village, retinal fundus, CUB-2011. MobileNet classifiers with at least 95% accuracy. GANalyze is compared only qualitatively. StylEx shows counterfactual pairs or GIFs and builds no difference heatmap. — [StylEx](https://ar5iv.labs.arxiv.org/html/2104.13369)

**Latent Shift, Cohen et al. (MIDL 2022; arXiv 2102.09475)**. This latent-space counterfactual is scored as a heatmap.
- Counterfactual: z_lambda = z + lambda * d f(D(z)) / dz in an independently trained ResNet autoencoder (ResNet101, 4608-dimensional bottleneck, elastic loss). lambda is searched until the prediction drops by 30% or rises by 5%. — [Latent Shift](https://ar5iv.labs.arxiv.org/html/2102.09475)
- Metrics. IoU with ground-truth pathology masks: the map is binarized to the top p% of pixels, where p equals the GT mask size, averaged over 80 samples. Baselines: grad, Guided BP, IG. An Adebayo cascading-randomization test uses Spearman correlation over 40 NIH images. A reader study had 2 radiologists rate 240 images (half false positives, 6 pathologies) on a 5-point confidence scale. — [Latent Shift](https://ar5iv.labs.arxiv.org/html/2102.09475)
- Results. Example IoU: Cardiomegaly 0.33±0.07 (AUC 0.90), Atelectasis 0.11±0.12, Pneumothorax 0.02±0.04. Under cascading randomization, Latent Shift decorrelates fastest while Guided BP stays correlated. Reader confidence rose by +0.15±0.95 on true positives (p=0.01, Wilcoxon) and by +0.04±1.06 on false positives (p=0.57, not significant). — [Latent Shift](https://ar5iv.labs.arxiv.org/html/2102.09475)

**Augustin, Meinke & Hein (ECCV 2020; arXiv 2003.09461)**. Adversarial attacks on robust models used as VCEs.
- A VCE is the point that maximizes target confidence within an L2 ball of radius eps, found with 500-step targeted Auto-PGD. Budgets: eps 0.5-3.0 on CIFAR-10/100 and SVHN, 3.5-21.0 on Restricted ImageNet. Evaluation is qualitative only: target confidence shown beside each image, and no distance metric or human study. Samples: 48 random CIFAR-10 images from the 70 that all models misclassify, and 48 of 199 for SVHN. — [Augustin et al. 2020](https://ar5iv.labs.arxiv.org/html/2003.09461)

**Santurkar et al. 2019 (NeurIPS; arXiv 1906.09453) and Tsipras et al. 2019 (ICLR; arXiv 1805.12152)**
- Santurkar et al. generate images with targeted L2 PGD on a robust ResNet-50: eps=40, 60 steps, step size 1 (ImageNet); eps=30 (CIFAR-10). Inception Score on ImageNet is 259.0±4 vs BigGAN 233.1, but FID is 36.0 vs BigGAN 7.4. There is no human study. The robust ImageNet model is only about 45% accurate. — [Santurkar et al.](https://ar5iv.labs.arxiv.org/html/1906.09453)
- Tsipras et al. evaluate only by visual inspection ("only exploratory", 10 random samples in Fig. 10), with no quantitative metric or human study. Visualization eps values: L2 = 4 (MNIST), 4.7 (CIFAR-10), 40 (Restricted ImageNet). — [Tsipras et al.](https://ar5iv.labs.arxiv.org/html/1805.12152)

### Inferences
- Pixel-delta saliency, such as a PGD delta, is usually scored with the Fong/Vedaldi-style protocol (weak localization, pointing game, deletion/insertion). Generative counterfactuals are scored with the DiME/ACE protocol. A project that turns a latent adversarial perturbation into |x_adv - x| maps could reasonably report both: the image-level metrics (FR, L1/L2/LPIPS, FID or sFID) and the map-level metrics (pointing game, IoU, deletion/insertion).
- Perturbation-based maps have not clearly beaten CAM-family methods on the pointing game. They do relatively better on deletion, which is expected because they are optimized to remove evidence. That makes deletion a somewhat circular metric for them.

### Gaps
- The exact per-experiment sample counts for ACE (the number of CelebA/CelebA-HQ/ImageNet images evaluated) were not stated in the extracted text. They are probably the full val/test split, but this is unverified.
- The DVCE participant count and the ImageNet evaluation sample size are in the appendix, which was not read.
- The Wang et al. ICCV 2023 "Counterfactual-based Saliency Map" full text returned 403. A search snippet says it uses sanity checks, a class deviation score and insertion/deletion ([ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Wang_Counterfactual-based_Saliency_Map_Towards_Visual_Contrastive_Explanations_for_Neural_Networks_ICCV_2023_paper.pdf)). No numbers were obtained.

---

## 2. How is the difference map computed and post-processed?

### Takeaway
Every source that builds a map uses the absolute (or squared) per-pixel difference, aggregates channels by sum or mean, and then normalizes and/or smooths. No source uses a signed map for scoring. Thresholding is either top-p% (matched to the GT area), a value threshold tuned on held-out data, or a fixed threshold after dilation (ACE).

### Cited Findings
- ACE mask: |x - x_pre| summed over channels, divided by its maximum, dilated with a 15-px square kernel, then thresholded. Thresholds: CelebA 0.15. CelebA-HQ smile 0.15 (L1) / 0.1 (L2), age 0.15 / 0.05. BDD 0.05 / 0.1. ImageNet 0.15. The mask is used for RePaint-style inpainting, so pixels outside it are kept identical to the input. — [ACE](https://arxiv.org/html/2303.09962)
- ACE pre-explanation: unbounded PGD, 50 steps, on L_CE(F_tau(x')) + lambda_d * d(x', x), where F_tau is DDPM noising and denoising at a few steps (for example 5/50 on CelebA). lambda_d = 0.001 (L1) or 0.1 (L2). — [ACE](https://arxiv.org/html/2303.09962)
- Perceptual ball: squared difference averaged over channels, then Gaussian blur with sigma up to 48, then normalization to [0,1]. Blur sigma noticeably changes insertion and deletion scores (sigma=0 is best for deletion, sigma=5 for insertion). — [Elliott et al.](https://ar5iv.labs.arxiv.org/html/1912.09405)
- Latent Shift ("latentshift-max"): per-pixel maximum over lambda of |D(z) - D(z_lambda)|, measured against the unshifted reconstruction rather than the raw input, which removes autoencoder reconstruction error. Mean, minmax and sliding-interval variants looked similar. For IoU the map is binarized to the top-p% of pixels with p equal to the GT area. — [Latent Shift](https://ar5iv.labs.arxiv.org/html/2102.09475)
- Fong & Vedaldi: the explanation is 1 - m, which is low resolution and smooth by design (upsampling plus blur). Localization uses value, energy or mean thresholds with optimal values chosen on held-out data, and the tightest box is taken. — [Fong & Vedaldi 2017](https://ar5iv.labs.arxiv.org/html/1704.03296)
- DVCE and StylEx report the counterfactual images (and Lp distances) and build no heatmap. — [DVCE](https://ar5iv.labs.arxiv.org/html/2210.11841); [StylEx](https://ar5iv.labs.arxiv.org/html/2104.13369)

### Inferences
- For latent (VAE) perturbations, the Latent Shift practice of differencing against the reconstruction D(z), not the input x, is important. Otherwise reconstruction error, such as SD-VAE detail loss, shows up as false saliency.
- Results depend on smoothing and threshold choices, so a fair comparison should fix these or sweep them, and report the sweep.

### Gaps
- No source compares channel-sum against channel-max, or abs against squared differences, in a controlled ablation.

---

## 3. Datasets, models and sample sizes

### Takeaway
Face benchmarks (CelebA 128, CelebA-HQ 256; DenseNet121; Smile and Young/Age) dominate the counterfactual work. Driving benchmarks (BDD100k/BDD-OIA; DenseNet121) and ImageNet (ResNet-50, robust in DVCE, or binary class pairs in ACE) are secondary. Saliency-map benchmarks use ImageNet val (2k-50k images), VOC07 test (4,952) and COCO14 val (about 50k) with VGG16/VGG19bn/ResNet50/GoogLeNet.

### Cited Findings
- DiME: CelebA 128x128 (about 200k images, 40 attributes), DenseNet121. The oracle and identity network is VGGFace2-ResNet50. The DDPM uses 500 steps, respaced to 200, with tau=60. — [DiME](https://ar5iv.labs.arxiv.org/html/2203.15636)
- ACE: CelebA 128, CelebA-HQ 256, and BDD100k/OIA 512x256 (forward vs slow down), all with DenseNet121. ImageNet uses ResNet50 on 3 class pairs. Sample sizes were not reported in the extracted text. — [ACE](https://arxiv.org/html/2303.09962)
- DVCE robust models: MNR-RN50, MNR-XCiT, MNR-DeiT. Non-robust models: Swin-TF, ConvNeXt (ImageNet-21k pretrained), Noisy-Student EfficientNet. — [DVCE](https://ar5iv.labs.arxiv.org/html/2210.11841)
- Fong & Vedaldi 2017: GoogLeNet. 5,000 ImageNet images (deletion), about 50k (localization), COCO about 20k (pointing). Fong et al. 2019: VGG16 and ResNet50, VOC07 4,952 and COCO14 about 50k. — [2017](https://ar5iv.labs.arxiv.org/html/1704.03296); [2019](https://ar5iv.labs.arxiv.org/html/1910.08485)
- Perceptual ball: VGG19bn on the first 2,000 ImageNet val images (localization) and 5,000 (insertion/deletion). VGG16 multi-label for VOC pointing. — [Elliott et al.](https://ar5iv.labs.arxiv.org/html/1912.09405)
- Latent Shift: chest X-ray DenseNet121 classifiers (XRV-all, XRV-mimic_ch, JF Healthcare). IoU on n=80, AUC on 2,048, 240 images for the reader study. — [Latent Shift](https://ar5iv.labs.arxiv.org/html/2102.09475)
- Etmann et al.: 16 MNIST CNNs and an ImageNet ResNet50 fine-tuned with double backpropagation (lambda from 1e4 to 1e7). 1,000 adversarial examples per model (Foolbox gradient, L2 iterative, CW-L2). — [Etmann et al.](https://ar5iv.labs.arxiv.org/html/1905.04172)

### Inferences
- A robust versus standard ResNet-50 comparison on ImageNet is the established setting for testing whether adversarial deltas are semantic (Tsipras, Santurkar, DVCE, Augustin).

### Gaps
- No source found evaluates PGD-delta saliency on CelebA against attribute segmentation masks such as CelebAMask-HQ. This looks like an open opportunity, but that is unverified.

---

## 4. Reported pitfalls: adversarial noise vs semantic change, and dependence on robustness

### Takeaway
There is broad agreement that, for standard (non-robust) classifiers, raw adversarial perturbations and gradients are high-frequency and noise-like, not semantic. For robust models they show class features. Every successful method adds a prior: a smooth/low-resolution mask, a perceptual or activation regularizer, a generative or diffusion filter, a robust-model gradient cone, or a latent space. The evaluation metrics themselves have known biases: FID is dominated by unchanged pixels, deletion is circular for perturbation-optimized maps, and IoU can be low even when AUC is good.

### Cited Findings
- Tsipras et al.: standard-model gradients "appear very noisy to humans", and their adversarial examples look like "noisy variants of the input image". Robust-model perturbations "tend to produce salient characteristics of another class." The evidence is visual only. — [Tsipras et al.](https://ar5iv.labs.arxiv.org/html/1805.12152)
- Augustin et al. 2020: for a plain model "only high-frequency noise appears because plain models are not robust". RATIO produces fewer artefacts than standard AT. — [Augustin et al. 2020](https://ar5iv.labs.arxiv.org/html/2003.09461)
- ACE: "adversarial attacks cannot be used directly in a counterfactual explanation perspective" for undefended models. Robustifying the model gives semantic changes but costs accuracy, so ACE filters the input through a DDPM and leaves the classifier unchanged. — [ACE](https://arxiv.org/html/2303.09962)
- DiME: adversarial examples "contain high-frequency noise indistinguishable for the human eye", while counterfactual changes "must be understandable." — [DiME](https://ar5iv.labs.arxiv.org/html/2203.15636)
- DVCE: guiding with a non-robust classifier (Swin-TF) produces "hardly any changes", similar to adversarial examples. DVCE therefore projects the gradient into a 30° cone around a robust model's gradient, and angles of 15° or less often fail to create class features. — [DVCE](https://ar5iv.labs.arxiv.org/html/2210.11841)
- Fong & Vedaldi 2017: unregularized constant or noise masks produce "sharp, unnatural" artifacts. Jitter, low-resolution masks and TV regularization stop the mask from co-adapting to network artifacts. Fong et al. 2019 restate that maximizing effect alone yields adversarial-like perturbations. — [2017](https://ar5iv.labs.arxiv.org/html/1704.03296); [2019](https://ar5iv.labs.arxiv.org/html/1910.08485)
- Perceptual ball: unregularized perturbations make "non-local changes" that often do not align with the object. Removing the perceptual term drops pointing-game accuracy from 85.1/69.0 to 81.2/62.9. This is a quantified negative result for the raw delta. — [Elliott et al.](https://ar5iv.labs.arxiv.org/html/1912.09405)
- Etmann et al.: alignment (the absolute cosine between input and gradient) increases with robustness in the median. However, "the connection is much less pronounced for individual points, especially on ImageNet." The link depends on how locally linear the model is. — [Etmann et al.](https://ar5iv.labs.arxiv.org/html/1905.04172)
- Santurkar et al.: images from a robust classifier have a high Inception Score but poor FID (36.0 vs 7.4). An L-inf-robust model did not yield plausible Horse-to-Zebra translations, so the effect depends on the norm. — [Santurkar et al.](https://ar5iv.labs.arxiv.org/html/1906.09453)
- Metric pitfalls:
  - ACE: FID is biased by untouched pixels, which motivated sFID. FVA applies only to faces and is thresholded. MNAC has limitations, which motivated CD. — [ACE](https://arxiv.org/html/2303.09962)
  - DVCE: a method that barely changes the image can score a good FID. — [DVCE](https://ar5iv.labs.arxiv.org/html/2210.11841)
  - Latent Shift: low IoU coexists with reasonable AUC, so the authors question IoU as a quality measure. — [Latent Shift](https://ar5iv.labs.arxiv.org/html/2102.09475)
  - An IJCV paper argues deletion/insertion is unreliable under distribution shift and proposes adversarial perturbations as the removal operator (search-snippet evidence only). — [IJCV 10.1007/s11263-024-02282-6](https://api.crossref.org/works/10.1007%2FS11263-024-02282-6)
- Reader-study pitfall: Latent Shift explanations did not significantly raise radiologist confidence on false positives (p=0.57). The authors note readers were sometimes overconfident. — [Latent Shift](https://ar5iv.labs.arxiv.org/html/2102.09475)

### Inferences
- An evaluation of latent-space adversarial deltas (for example through an SD VAE) should include the following controls:
  - A pixel-space PGD delta baseline. Expect noise-like, poorly localized maps on standard models.
  - A robust ResNet-50 versus standard comparison.
  - The pointing game or IoU against GT, plus deletion/insertion. Note that deletion favors perturbation-optimized maps.
  - The Adebayo randomization sanity check.
  - Image-level FR / LPIPS / FID-or-sFID, so that "semantic" changes are not just reconstruction artifacts.
- The literature does not establish that a raw adversarial delta is a faithful saliency map for standard models. The positive results all depend on regularization or a generative prior.

### Gaps
- I found no paper that directly reports pointing-game or deletion numbers for an unregularized PGD delta on standard vs robust ResNet-50 in the same table. The closest evidence is the perceptual-ball NoPer ablation, which uses VGG.
- The ICCV 2023 counterfactual-saliency (Wang et al.) and AIM (2026 preprint) protocols were not read in full.
- Some details come from automated extraction of HTML full texts and could be incomplete. Worth re-checking before final citation: DVCE participant count, ACE sample sizes, and the exact FID+ protocol.
