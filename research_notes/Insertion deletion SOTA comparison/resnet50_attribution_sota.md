# Published insertion / deletion AUC of attribution methods on ImageNet ResNet-50 (as of Nov 2026)

Evidence tags used below:
- [T] = number read by me from the table text of the paper PDF (downloaded from arXiv / CVF / ICLR, text-extracted with pdftotext).
- [C] = protocol read from released source code.
- [S] = seen only in a search-result snippet / abstract, table not opened. Treat as unverified.
- "Our protocol" = softmax probability of the clean top-1 class, black (zero) fill, ~1000 ImageNet-val images, 224x224, trapezoid AUC in [0,1].

All numbers are on a 0-1 scale unless the paper uses percent (stated per row). Percent values are converted in the cross-protocol table.

---

## 1. Table of published insertion/deletion AUC with protocol (ResNet-50 unless stated)

### Takeaway
Published ResNet-50 numbers span insertion 0.11-0.73 and deletion 0.018-0.38 depending almost entirely on protocol (fill, tracked class, steps, normalisation, image set). Only the AGI / MFABA / AttEXplore line of papers uses a protocol (black fill both ways, softmax of clean top-1, 1000 images, 224 steps) that matches ours. The "headline" CAM and RISE numbers (ins 0.53-0.73, del 0.11-0.15) use a blur insertion start and cannot be compared with ours.

### Cited Findings

#### A. Protocol-matched family (black/zero fill both directions, softmax of clean top-1, 1000 images, step 224). Closest to ours.
- Protocol [C]: model = Normalize -> net -> Softmax; `CausalMetric(model,'del',224, substrate_fn=torch.zeros_like)` and `CausalMetric(model,'ins',224, substrate_fn=torch.zeros_like)`; class c = argmax of the clean prediction, tracked as softmax prob; `auc = (sum - first/2 - last/2)/(n-1)`; step 224 pixels, so ~224 steps of 224 pixels (n_steps = (HW+step-1)//step). Because normalisation is inside the model, zeros are black in [0,1] pixel space and insertion starts from a black image (no blur). Per-pixel ordering of the (aggregated) map. — [ATTEXPLORE eval.py](https://raw.githubusercontent.com/LMBTough/ATTEXPLORE/main/eval.py), [ATTEXPLORE utils.py](https://raw.githubusercontent.com/LMBTough/ATTEXPLORE/main/utils.py)
- 1000 ImageNet samples, ResNet-50 (torchvision, `pretrained=True`), maps generated on the same model. — [AttEXplore, ICLR 2024, Sec 5.1](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)
- AttEXplore Table 1, ResNet-50 (Insertion / Deletion) [T]:
  - Grad-CAM 0.2541 / 0.0942
  - BIG 0.2272 / 0.0415
  - Saliency Map 0.2560 / 0.0480
  - DeepLift 0.1246 / 0.0256
  - Guided IG (GIG) 0.1308 / 0.0184
  - Expected Gradients (EG) 0.2560 / 0.2178
  - Fast-IG 0.0889 / 0.0315
  - IG 0.1136 / 0.0247
  - SmoothGrad (SG) 0.2357 / 0.0202
  - AGI 0.3796 / 0.0465
  - AttEXplore 0.4197 / 0.0293
  — [AttEXplore Table 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)
- Best in this protocol on ResNet-50: highest insertion = AttEXplore 0.4197 (ablation variants in the appendix: 0.4021 with its default attack, 0.3229 with TI-FGSM); lowest deletion = Guided IG 0.0184 (then SG 0.0202, IG 0.0247, DeepLift 0.0256, AttEXplore 0.0293). The paper's AttEXplore ablation shows "NoAttack" 0.2584 / 0.0457 and PGD variant 0.2901 / 0.0294. — [AttEXplore Table 1 and Appendix Table 6](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Supplementary-Conference.pdf)
- Caveat: the AGI-code `eval.py` I read is the AttEXplore repo's; I did not open the AGI (ICCV 2021) or MFABA (ECCV 2024) repos. MFABA's PDF text could not be extracted, so no MFABA numbers are reported here.

#### B. RISE protocol with blurred-insertion start (11x11, sigma 5), zero/black or gray deletion, softmax of predicted class, ~224 pixels per step
- RISE (BMVC 2018), ImageNet val, torchvision ResNet-50, Table 1 [T] (Deletion / Insertion): Grad-CAM 0.1232 / 0.6766; sliding window (64x64, stride 8) 0.1421 / 0.6618; LIME (1000 samples) 0.1217 / 0.6940; RISE 0.1076 +- 0.0005 / 0.7267 +- 0.0006 (8000 masks, 7x7 grid, 224x224, 3 runs). VGG16: Grad-CAM 0.1087/0.6149, LIME 0.1014/0.6167, RISE 0.0980/0.6663. The paper does not state the number of evaluated images or the step in the table. — [RISE arXiv 1806.07421](https://arxiv.org/abs/1806.07421)
- RISE reference code (from earlier notes, I re-verified only the metric class in this session via AttEXplore's copy): predicted-class softmax, deletion `zeros_like` on the normalised tensor (mean colour, not black), insertion from a Gaussian blur, batch step 224*8. — [RISE repo](https://github.com/eclique/RISE), [earlier notes](file:///home/duydo/WorkSpace/Latent_Transform/research_notes/Evaluating%20adversarial%20attack%20saliency%20maps/metric_protocols_and_pitfalls.md)
- Opti-CAM (Zhang, Torres, Sicre, Avrithis, Ayache), Table A5, ImageNet val, 224x224, ImageNet-normalised inputs, probability of the predicted class, 224 steps of 224 pixels, deletion sets pixels to zero, insertion starts from a Gaussian-blurred image. Column order read from the raw text: ResNet50 I/D, then VGG16 I/D. Percent. [T]:
  - Fake-CAM 50.7 / 28.1
  - Grad-CAM 66.3 / 14.7
  - Grad-CAM++ 66.0 / 14.7
  - Score-CAM 65.7 / 16.3
  - Ablation-CAM 65.9 / 14.6
  - XGrad-CAM 66.3 / 14.7
  - Layer-CAM 67.0 / 14.2
  - ExPerturbation 70.7 / 15.0
  - Opti-CAM 62.0 / 19.7
  VGG16: Grad-CAM 64.1/11.6, Layer-CAM 58.3/6.4, Opti-CAM 59.2/11.0. The authors say Opti-CAM "has low performance" on I/D and that I/D "favor smaller and more compact saliency maps". They also say that with input normalisation they cannot reproduce the published baseline numbers; results improve "dramatically" with normalisation. Number of images for Table A5 is stated only as "ImageNet validation set" (50,000; the 1,000-image subset is used for ablations/timing). — [Opti-CAM arXiv 2301.07002, App. B, Table A5](https://arxiv.org/abs/2301.07002)
- Group-CAM (Zhang et al., 2021) Table 1: ImageNet-1k val, all 50k images, 224x224 in [0,1] (no normalisation), 3.6% (224x8 pixels) per step, deletion replaces pixels with a *highly blurred* copy (not black), insertion restores from blurred; softmax score. **The paper states insertion/deletion tests use VGG19, not ResNet-50** ("We report the insertion and deletion test results using the pre-trained torchvision model VGG19 ... other results are on ResNet-50"). Insertion/Deletion (percent) [T]: Grad-CAM 53.5/13.3; Grad-CAM++ 50.0/14.8; RISE 54.0/11.7; XRAI 43.1/15.8; Score-CAM 55.1/11.5; Group-CAM 56.8/12.3. Note: some search snippets present this as ResNet-50; the paper text says otherwise. — [Group-CAM arXiv 2103.13859, Sec 4.1, Table 1](https://arxiv.org/abs/2103.13859)
- SESS (Tursun et al., ECCV 2022), Group-CAM protocol, 5000 random ImageNet-1k val images, ResNet-50, Insertion / Deletion (percent) [T]: Grad-CAM 68.1 / 12.1 (with SESS 68.6 / 11.3); Guided Backprop 47.8 / 11.0 (with SESS 53.0 / 12.0); Group-CAM 68.2 / 12.1 (with SESS 68.8 / 11.3). The same paper's VGG-16 numbers: Grad-CAM 60.6/9.1. So the Group-CAM protocol gives ~0.68 insertion for ResNet-50 versus 0.53 for Group-CAM's own VGG19 table. — [SESS arXiv 2207.01769, Table 1](https://arxiv.org/abs/2207.01769)
- Score-CAM (Wang et al., CVPRW 2020) Table 3: **VGG16**, 2000 random val images, zero fill for both removal and insertion, step 0.01 (1% of pixels), softmax. Insertion/Deletion: Grad-CAM 0.357/0.089; Grad-CAM++ 0.346/0.082; Score-CAM 0.386/0.077. No ResNet-50. — [Score-CAM arXiv 1910.01279](https://arxiv.org/abs/1910.01279)
- LIFT-CAM (Jung & Oh, ICCV 2021) Table 4: 1000 random ImageNet images, softmax, binarised map with delta in 0:0.025:1 (40 steps, percentile thresholds), **VGG16 in the main text** (ResNet-50 is in the supplement, which I did not obtain). Insertion/Deletion: Grad-CAM 0.4427/0.0891; Grad-CAM++ 0.4350/0.0969; XGrad-CAM 0.4457/0.0883; Score-CAM 0.4345/0.1002; Ablation-CAM 0.4685/0.0873; LIFT-CAM 0.4712/0.0866. Fill type is not stated in the text I read. — [LIFT-CAM arXiv 2102.05228](https://arxiv.org/abs/2102.05228)
- Poppi et al. (CVPRW 2021), ResNet-50, **entire 50k val set**, 224x224 center crop, Table 2 (percent, ADCC paper). Deletion / Insertion [T]: Fake-CAM 38.06 / 38.72; Grad-CAM 17.49 / 48.48; Grad-CAM++ 14.10 / 53.51; SmoothGrad-CAM++ 15.21 / 52.43; Score-CAM 13.33 / 54.16. ResNet-101: Score-CAM 14.63 / 59.57; ResNeXt-50: Score-CAM 15.59/57.92. The text I extracted does not specify fill, step or tracked class beyond "probability of the target class", "Area Under the Curve". — [Poppi et al., CVPRW 2021](https://openaccess.thecvf.com/content/CVPR2021W/RCV/papers/Poppi_Revisiting_the_Evaluation_of_Class_Activation_Mapping_for_Explainability_A_CVPRW_2021_paper.pdf)

#### C. Other protocols (different fill, tracked class, or logit)
- Fel et al., Sobol (NeurIPS 2021), **ResNet50V2 (Keras/TF)**, 2000 ImageNet val images, gray fill, target-class output; Deletion (Table 2) / Insertion (Table S3) [T]: Random 0.235 / 0.233; Saliency 0.174 / 0.363; Guided Backprop 0.142 / 0.377; DeconvNet 0.159 / 0.307; Gradient x Input 0.140 / 0.194; Integrated Gradients 0.123 / 0.264; SmoothGrad 0.130 / 0.445; Grad-CAM 0.141 / 0.524; Occlusion 0.350 / 0.154; RISE 0.127 / 0.546; Sobol 0.121 / 0.370. — [Sobol arXiv 2111.04138](https://arxiv.org/abs/2111.04138)
- Otsuki et al. (LRP with conservation property for ResNet, 2024), ImageNet, ResNet-50, 1000 samples (one run), ground-truth class, zero for removal and zero start for insertion (per the metric equation in the appendix), percent [T]: LRP-eps 9.5 / 8.3 (ins/del); IG 5.2 / 6.2; Guided BP 11.5 / 5.7; Grad-CAM 49.7 / 12.6; Score-CAM 48.8 / 13.3; their LRP variant (z+ rule) 56.3 / 1.8; their "mixture of rules" 64.6 / 0.2. Table 2 ablation variants 0.543-0.563 insertion with 0.018-0.036 deletion. This is the lowest ResNet-50 deletion I found (0.2% = 0.002), and it is on a protocol close to ours except the tracked class is ground truth. — [arXiv 2407.09115, Tables 1, 2, C and App. A](https://arxiv.org/abs/2407.09115)
- Akhtar/Jalwana et al. (ICML 2023, path attribution), ResNet-50, 2500 ImageNet val images, 150 integration steps, reports only AUC of (Insertion minus Deletion) curve (so not separable), black path baseline for IG: IG 0.3711; IG with Gaussian baseline 0.2997; IG with average-pixel baseline 0.4653; AGI 0.3995; EG 0.4004; their method 0.5311. — [arXiv 2305.14395, Table 1](https://arxiv.org/abs/2305.14395)
- Kowsar et al. (CVPRW 2026 XAI4CV), ResNet-50 torchvision IMAGENET1K_V1, ImageNet 5K val subset, maps min-max normalised, Table 3 (supplement) [T], Insertion AUC / Deletion AUC: Vanilla Grad 0.187/0.086; IG 0.320/0.055 (zero baseline, 50 steps); Grad-CAM 0.630/0.165; Guided Backprop 0.368/0.056; SmoothGrad 0.564/0.083; IG+SmoothGrad 0.501/0.058; IG-IDGI 0.377/0.063; Blur IG 0.259/0.049; Guided IG 0.279/0.038; Random Dir. IG 0.149/0.082; Occlusion (10x10, stride 10) 0.248/0.073. Fill, step and tracked-class settings are in the main paper, which I did not read; I only have the supplement. — [Kowsar et al. supplement](https://openaccess.thecvf.com/content/CVPR2026W/XAI4CV/supplemental/Kowsar_A_Benchmark_Study_CVPRW_2026_supplemental.pdf)
- Murphy & Shrestha (Reveal-IG, June 2026), ResNet-50 IMAGENET1K_V2, 1000 val images (one per class), **logit** tracking, Gaussian blur sigma 10 as both baselines, only Ins-minus-Del reported: IG 0.0798; SmoothGrad 0.1652; Guided IG 0.1329; IDG 0.1772; Blur-IG 0.1987; Reveal-IG 0.1960 (magnitude ranking). Positive-evidence ranking Reveal-IG 0.2343. Not comparable to AUC of probability. — [arXiv 2606.03885, Table 1](https://arxiv.org/abs/2606.03885)
- Weighted IG (WG, 2025), ResNet-50, Deletion AUC 0.029 +- 0.051 (WG) versus 0.044 +- 0.068 (Expected Gradients); the deletion procedure is a custom binary-search D_alpha based variant and I could not confirm the fill/steps, so treat as a different protocol. — [arXiv 2505.03201, Table 1](https://arxiv.org/abs/2505.03201)
- Nieradzik et al. (Nov 2024), five CNNs x three datasets averaged (ResNet-50 is one of five; not ImageNet-ResNet-50 specific), Del / Ins (black) / Ins (blur) [T]: Grad-CAM 0.310/0.694/0.786; Grad-CAM++ 0.321/0.679/0.772; LayerCAM 0.337/0.666/0.766; ScoreCAM 0.337/0.661/0.764; ReciproCAM 0.273/0.708/0.794; IG 0.295/0.532/0.712; Guided IG 0.294/0.505/0.697; SmoothGrad 0.295/0.561/0.707; Blur-IG 0.266/0.521/0.758. Mean across 15 dataset/model combos, not usable as ResNet-50 numbers. — [arXiv 2411.14946, Table 1](https://arxiv.org/abs/2411.14946)

#### D. Methods in the requested list with no ResNet-50 insertion/deletion AUC found
- Layer-CAM: no insertion/deletion table in its own paper that I located; the only ResNet-50 number is Opti-CAM's Table A5 (67.0 / 14.2 percent, blur-insertion protocol) and Nieradzik's averaged number above.
- XRAI and Guided IG: the original papers report PIC (Performance Information Curves) not insertion/deletion AUC. Group-CAM reports XRAI as 43.1 / 15.8 percent on VGG19; AttEXplore reports Guided IG 0.1308 / 0.0184; Kowsar reports 0.279/0.038.
- AttnLRP: designed for transformers/LLMs; I did not find a ResNet-50 insertion/deletion table. The closest ResNet-specific LRP result is Otsuki et al. above.
- ShapleyCAM ("CAMs as Shapley Value-based Explainers", arXiv 2501.06261, Jan 2025) and Shap-CAM (arXiv 2208.03608): evaluated on 12 networks with ADCC-style and drop metrics; I did not extract any insertion/deletion AUC value, so none is reported. [S] — [ShapleyCAM](https://arxiv.org/abs/2501.06261)
- A 2025 black-box attribution paper (arXiv 2504.00470, "Less is More") reports insertion/deletion on ResNet-101, not ResNet-50, and says IG gets the best deletion AUC. [S] — [arXiv 2504.00470](https://arxiv.org/abs/2504.00470)
- LIME: only RISE's 0.1217 / 0.6940 (blur protocol, ResNet-50). Shapley/others 2023-2026: no ResNet-50 AUC table with matching protocol found beyond those listed.

### Inferences
- The family closest to our protocol is AGI -> MFABA -> AttEXplore (black both ways, softmax of clean top-1, 224 steps, 1000 images, torchvision ResNet-50). Within it, the best insertion is 0.4197 (AttEXplore) and the lowest deletion is 0.0184 (Guided IG).
- Since our random-map reference is 0.069/0.069 in this protocol class, IG-family methods (deletion 0.018-0.025) and AttEXplore (0.029) sit well below the random deletion value, while insertion of 0.11-0.42 sits above it. I did not find a published random-map value in this exact protocol (see Q2).
- Group-CAM, SESS, RISE, Opti-CAM and Poppi numbers use a blurred insertion start. They show insertion 0.5-0.73; do not compare them with a black-start insertion.

### Gaps
- No ResNet-50 insertion/deletion AUC for Layer-CAM in its own paper, for LIFT-CAM on ResNet-50 (supplement not obtained), or for AttnLRP/Shapley-CAM 2023-2026 under any protocol.
- Exact fill/step/class for Poppi (ADCC) and Kowsar (main paper) not confirmed.
- MFABA (ECCV 2024) and AGI (ICCV 2021) tables not read (MFABA PDF text extraction failed; AGI not opened).
- I did not find a post-2024 paper that both claims SOTA and uses the black-fill/softmax/1000-image protocol on ResNet-50 other than AttEXplore (ICLR 2024) and Otsuki et al. (2024).

---

## 2. Random-order baseline values on ResNet-50 (reported or implied)

### Takeaway
There is no published random-map value for ResNet-50 under our exact protocol (black fill, softmax, clean top-1). Published random baselines are 0.233-0.235 for ResNet50V2 with gray fill, and for ResNet-18 on ImageNet 0.13 (deletion) and 0.13 (gray insertion) / 0.31 (blur insertion). Degenerate "Fake-CAM" maps give deletion 0.28-0.38 and insertion 0.39-0.51 on ResNet-50. So 0.069/0.069 is plausible for black fill but has no published anchor.

### Cited Findings
- Random pixel order, ResNet50V2 (Keras), 2000 val images, gray baseline: deletion 0.235, insertion 0.233 [T]. Same table for VGG16: 0.168 / 0.166; EfficientNet 0.124 / 0.115; MobileNetV2 0.137 / 0.138. — [Sobol, Table 2 and Table S3](https://arxiv.org/abs/2111.04138)
- Random Gaussian-noise map, ImageNet with **ResNet-18**: deletion 0.13, insertion (blur) 0.31, insertion (gray) 0.13 [T]; the authors conclude deletion "is uninformative in most cases, since most methods are as good (or worse) compared to a random mask". Same paper's Imagenette ResNet-50 (10-class subset): Random deletion 0.45, insertion (gray) 0.45 [T]. — [Gupta et al., arXiv 2211.02912, Tables 1 and 9](https://arxiv.org/abs/2211.02912)
- Fake-CAM (a degenerate map that is constant except one zeroed pixel, so the order is essentially arbitrary/raster-like) on ResNet-50: Opti-CAM protocol 50.7 insertion (blur start) / 28.1 deletion [T]; Poppi full-val protocol 38.72 insertion / 38.06 deletion [T]. Descriptions of Fake-CAM: "only masking one pixel" in Opti-CAM, top-left pixel zero in Poppi. — [Opti-CAM Table A5](https://arxiv.org/abs/2301.07002), [Poppi et al. Table 2 and Sec 3.1](https://openaccess.thecvf.com/content/CVPR2021W/RCV/papers/Poppi_Revisiting_the_Evaluation_of_Class_Activation_Mapping_for_Explainability_A_CVPRW_2021_paper.pdf)
- Uniform-random-noise map averaged over 3 datasets x 5 CNNs (ResNet-50 one of them): Del 0.302, Ins (black) 0.302, Ins (blur) 0.528 [T]. Canny edge map: 0.332 / 0.401 / 0.564. The authors note insertion/deletion "do not pass the baseline test" (Canny and Uniform should be worst but are not). — [Nieradzik et al., Table 1](https://arxiv.org/abs/2411.14946)
- Baseline-dependence of deletion rankings on ResNet50 (15 methods, >2000 val images): rankings change with the baseline value (zero, mean, noise, local mean, spectral). No numeric table read (figures). — [Picard et al., "Back to the Baseline", arXiv 2512.11433](https://arxiv.org/abs/2512.11433)

### Inferences
- The random level depends strongly on fill: gray/mean fill gives ~0.13-0.24 (ResNet-18 / ResNet50V2), black fill with softmax can be much lower because a black image is a poor input and the clean-class probability collapses quickly. A value near 0.069 is consistent in order of magnitude with IG deletion ~0.025 and IG insertion ~0.11 in the black protocol (AttEXplore Table 1), but cannot be confirmed from literature.
- Insertion/deletion with a random map is not a symmetric floor: random-order scores differ between deletion and insertion by up to 0.18 (blur) in the ResNet-18 table.

### Gaps
- No published random-map insertion/deletion on torchvision ResNet-50 with black fill and softmax-of-top-1 (the value to benchmark 0.069 against). Easiest fix: run a random map under the AttEXplore `eval.py` code on the same 1000 images.

---

## 3. Highest insertion and lowest deletion on ResNet-50, and how they change by protocol

### Takeaway
Highest insertion on ResNet-50: 0.7267 (RISE, blur start, 8000 masks, RISE paper). Highest insertion in the black-start protocol: 0.4197 (AttEXplore). Lowest deletion: 0.002 (Otsuki et al. LRP-mixture, zero fill, ground-truth class, 1000 images, 2024); lowest "standard-class" deletion in the matching family is 0.0184 (Guided IG, AttEXplore Table 1). CAM-family numbers lie at deletion 0.11-0.17.

### Cited Findings
- RISE blur protocol: best insertion on ResNet-50 = 0.7267, best deletion = 0.1076 (RISE itself); Grad-CAM 0.6766 / 0.1232. — [RISE Table 1](https://arxiv.org/abs/1806.07421)
- Opti-CAM blur protocol (percent): best insertion ExPerturbation 70.7, best CAM-family insertion Layer-CAM 67.0; best deletion Layer-CAM 14.2. — [Opti-CAM Table A5](https://arxiv.org/abs/2301.07002)
- SESS / Group-CAM-style protocol on ResNet-50: Grad-CAM/Group-CAM insertion 68.1-68.8 with deletion 11.3-12.1 (percent). — [SESS Table 1](https://arxiv.org/abs/2207.01769)
- Poppi full val set: Score-CAM insertion 54.16, deletion 13.33 (percent). — [Poppi Table 2](https://openaccess.thecvf.com/content/CVPR2021W/RCV/papers/Poppi_Revisiting_the_Evaluation_of_Class_Activation_Mapping_for_Explainability_A_CVPRW_2021_paper.pdf)
- AGI-family black-start protocol: insertion 0.1136 (IG) to 0.4197 (AttEXplore); deletion 0.0184 (Guided IG) to 0.2178 (EG); Grad-CAM 0.2541 / 0.0942. — [AttEXplore Table 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)
- Gray-fill TF ResNet50V2: IG deletion 0.123 (second best of white-box), RISE 0.127, Sobol 0.121; best insertion RISE 0.546 (Grad-CAM 0.524). — [Sobol Tables 2 and S3](https://arxiv.org/abs/2111.04138)
- Zero-fill ground-truth-class protocol (LRP-ResNet): Guided BP deletion 5.7, IG 6.2, Grad-CAM 12.6 (percent); their method 1.8, mixture variant 0.2. Kowsar (5K val, ResNet-50): lowest deletion Guided IG 0.038, highest insertion Grad-CAM 0.630. — [LRP-ResNet](https://arxiv.org/abs/2407.09115), [Kowsar supplement](https://openaccess.thecvf.com/content/CVPR2026W/XAI4CV/supplemental/Kowsar_A_Benchmark_Study_CVPRW_2026_supplemental.pdf)
- Ranking inversions across protocols: Grad-CAM has the highest insertion among IG-family/gradient methods in Kowsar (0.630) and Sobol (0.524) but the worst deletion; IG-family methods dominate deletion (0.018-0.055) but have low insertion (0.11-0.32) in AttEXplore/Kowsar. CAMs dominate insertion because they produce large smooth regions; gradient methods dominate deletion because their sparse high-frequency pixels drive deletion down. — [AttEXplore Table 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf), [Kowsar supplement](https://openaccess.thecvf.com/content/CVPR2026W/XAI4CV/supplemental/Kowsar_A_Benchmark_Study_CVPRW_2026_supplemental.pdf), [Sobol](https://arxiv.org/abs/2111.04138)
- Opti-CAM authors state I/D "favor smaller and more compact saliency maps". — [Opti-CAM App. B](https://arxiv.org/abs/2301.07002)

### Inferences
- "State of the art" has no single answer: for insertion with blur it is RISE at 0.727 (2018, never beaten in the tables I read for ResNet-50); in black-start insertion it is AttEXplore 0.42; for deletion, adversarial/IG-family and LRP methods reach 0.002-0.03.
- Very low deletion (0.002-0.03) from sparse maps with a constant fill likely reflects off-manifold inputs (consistent with the cautions in earlier notes), not necessarily better faithfulness.

### Gaps
- No single large benchmark re-ran RISE, Score-CAM, Layer-CAM, IG, Guided IG, AGI and LRP under one black-fill/softmax protocol on ResNet-50, so the cross-family ranking above is stitched from different papers.

---

## 4. Which numbers share our protocol and which do not

### Takeaway
Only the AttEXplore (and by code, AGI/MFABA-family) ResNet-50 numbers share our protocol almost exactly (softmax, clean top-1, black fill both ways, 1000 images, 224 steps, [0,1] input). Everything else differs in at least one of: blurred insertion start, gray/mean fill, ground-truth class, logit, image set, steps, or architecture.

### Cited Findings
- Matches ours: AttEXplore Table 1 / Table 6 ResNet-50 rows (code-verified). — [eval.py](https://raw.githubusercontent.com/LMBTough/ATTEXPLORE/main/eval.py), [AttEXplore](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf)
- Close but different tracked class (ground truth, not clean top-1): LRP-ResNet Table 1 (zero start, zero fill, 1000 images). — [arXiv 2407.09115](https://arxiv.org/abs/2407.09115)
- Different insertion start (blur): RISE, Opti-CAM, Group-CAM/SESS (blurred deletion fill too), Reveal-IG (sigma 10, logit), LIFT-CAM likely. — see Sec. 1B
- Different architecture: Group-CAM Table 1 (VGG19), Score-CAM Table 3 and LIFT-CAM Table 4 (VGG16), Sobol (ResNet50V2 Keras), Gupta et al. (ResNet-18), 2504.00470 (ResNet-101).
- Different image set: Poppi (50k), Opti-CAM (50k val for A5), SESS (5k), Kowsar (5k), Sobol (2k), ICML 2023 path attribution (2.5k, Ins-minus-Del only).
- Preprocessing matters: Opti-CAM report that applying ImageNet normalisation (zero = mean colour in the normalised space) improves baseline scores dramatically compared with published values. The RISE code's `zeros_like` on a normalised tensor is the mean colour, whereas AttEXplore's in-model normalisation yields black. — [Opti-CAM Sec 5.2](https://arxiv.org/abs/2301.07002), [ATTEXPLORE eval.py](https://raw.githubusercontent.com/LMBTough/ATTEXPLORE/main/eval.py)
- Baseline choice can reverse rankings on ResNet50 deletion. — [Picard et al.](https://arxiv.org/abs/2512.11433)

### Inferences
- For a fair comparison with our maps, rerun Grad-CAM, Score-CAM, Layer-CAM, IG, Guided IG, SmoothGrad, AGI and a random map through one shared evaluation (the AttEXplore `eval.py` is a ready, ResNet-50-compatible implementation) rather than copying numbers from papers.
- Only compare to published tables for the AGI family (Sec. 1A) and, with caveats, to LRP-ResNet (Sec. 1C).

### Gaps
- 2025-2026 methods claiming SOTA on insertion/deletion with ResNet-50 under this protocol were not found; searches returned Weighted IG (custom deletion), Reveal-IG (logit, blur, Ins-Del only), and 2504.00470 (ResNet-101).
