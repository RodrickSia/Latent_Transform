# Published insertion/deletion and perturbation AUC for attribution methods on ViT-B/16 (as of Nov 2026)

Legend: [T] = number read from a table in the paper text (full text was fetched, or PDF converted with pdftotext); [S] = seen only in a search snippet or a secondary summary; [P] = reused from the earlier project notes and not re-verified here.
Our setting for reference: ViT-B/16, 256x256 image, pixel-level steps of 256 px, black fill, softmax prob of the clean top-1 class, ~1000 ImageNet images. Deletion: attack map 0.180 vs random 0.175. Insertion: attack map 0.317 vs random 0.175.

## 1. Published insertion/deletion AUC on ViT-B/16 and the protocol next to each number

### Takeaway
No single published table is protocol-compatible with ours. Pixel-level Ins/Del on ViT-B/16 with the RISE-style probability curve appears in ViT-CX (Del 0.161 best / Ins 0.620 best-in-table, protocol largely unspecified), in GradSkip 2026 (only Ins-minus-Del reported, up to 0.49), and in SEAMS 2026 (pixel deletion only, a different definition). The Chefer-style "perturbation test" family reports top-1 accuracy AUC in percent, which is not comparable to a softmax-probability AUC. Published deletion values for ViT-B for good methods lie at 0.16-0.29, so our 0.180 (and our random 0.175) sits inside the published range of real methods.

### Cited Findings

**ViT-CX (Xie et al., IJCAI 2023), Table 1 [T via ar5iv], ViT-B/16, DeiT-B/16-distill, Swin-B**
- Source: [ViT-CX ar5iv](https://ar5iv.labs.arxiv.org/html/2211.03064). Lower Del and higher Ins is better.
- ViT-B Del / Ins: ViT-CX 0.161 / 0.620; TAM 0.180 / 0.556; Integrated Gradients 0.184 / 0.263; Smooth-Grad 0.174 / 0.438; CGW1 0.201 / 0.542; CGW2 0.209 / 0.549; Grad-CAM 0.212 / 0.456; RISE 0.234 / 0.581; Partial LRP 0.239 / 0.499; Rollout 0.251 / 0.517; Occlusion 0.291 / 0.571; Score-CAM 0.291 / 0.471.
- DeiT-B Del / Ins: ViT-CX 0.211 / 0.802; TAM 0.240 / 0.747; Grad-CAM 0.250 / 0.743; IG 0.259 / 0.362; Smooth-Grad 0.231 / 0.528; Rollout 0.406 / 0.642; RISE 0.366 / 0.759; Occlusion 0.380 / 0.801; Score-CAM 0.439 / 0.576.
- Swin-B Del / Ins: ViT-CX 0.271 / 0.761; Grad-CAM 0.356 / 0.693; RISE 0.416 / 0.727; Occlusion 0.448 / 0.752; Score-CAM 0.424 / 0.641; IG 0.420 / 0.483; Smooth-Grad 0.369 / 0.505.
- Protocol as stated in the paper: 5,000 randomly selected ILSVRC2012 val images; pixel-level removal / addition in descending saliency; saliency maps min-max normalised; score of the target class. The fetched text did NOT state step size, fill value, resolution, softmax vs logit, or AUC normalisation. Models: ViT-B/16, DeiT-B/16-distill, Swin-B.
- Best published ViT-B/16 Ins/Del of the classic RISE-protocol family: Del 0.161 (lowest) and Ins 0.620 (highest) are both ViT-CX. The paper table has no random-map row.
- Another summary quotes the same 0.161 / 0.620 vs TAM 0.180 / 0.556 [S, consistent with the table] — [liner/search summary](https://ar5iv.labs.arxiv.org/html/2211.03064)

**Chefer et al. Transformer Attribution (CVPR 2021) Table 1, and Generic Attention-model Explainability (ICCV 2021) Table 2: positive/negative perturbation AUC [T]**
- Sources: [Transformer Attribution, arXiv 2012.09838](https://arxiv.org/pdf/2012.09838) Table 1; [GAE, arXiv 2103.15679](https://arxiv.org/pdf/2103.15679) Table 2. Values in percent; ImageNet val (50K images); ViT-Base (the DeiT/ViT identification is not explicit in these papers; ViT-Base [9] is named in GAE text).
- Neg (higher better) / Pos (lower better), predicted class: rollout 53.10 / 20.05; raw attention 45.55 / 23.99; Grad-CAM 41.52 / 34.06; LRP 43.49 / 41.94; partial LRP 50.49 / 19.64; Transformer Attribution 54.16 / 17.03 (TA Table 1; GAE Table 2 repeats these but its column headed 'LRP' holds 50.49 / 19.64, which equals the TA paper's partial-LRP column, and its 'T. Attr' column reads 54.16 / 17.03).
- Target (ground-truth) class: Grad-CAM 42.02 / 33.56; partial LRP 50.49 / 19.64; Transformer Attribution 55.04 / 16.04. Rollout and raw attention are class-agnostic, so target-class scores are omitted.
- GAE ViT-Base (Table 2, 'Ours' column): predicted Neg/Pos 54.61 / 17.32; target 55.67 / 16.72 (GAE and Transformer Attribution differ only by using LRP for head averaging, per the GAE text).
- Protocol: "gradually mask out the pixels of the input image and measure the mean top-1 accuracy", positive = highest relevance first, negative = lowest first; AUC "for erasing between 10% - 90% of the pixels". Metric is top-1 accuracy in %, not a probability. Fill value and step count not stated. No random baseline in the table.
- Note: the 'LRP' label discrepancy between the two papers is described above.

**TokenTM (Wu et al., CVPR 2024), Table 4 [T via arXiv HTML]**
- Source: [arXiv 2403.14552](https://arxiv.org/html/2403.14552v1). AUC of top-1 accuracy (%), ImageNet, the pre-trained DeiT model (not ViT-B/16 specifically; ViT-B/ViT-L appear only in the AOPC/LOdds Table 5).
- Pred Neg / Pred Pos / GT Neg / GT Pos: raw attention 48.70 / 25.44 / 48.70 / 25.44; rollout 43.23 / 32.34 / 43.23 / 32.34; Chefer TA 57.48 / 19.00 / 58.26 / 18.38; AttCAT 32.34 / 31.71 / 33.59 / 30.68; GAE 57.53 / 15.88 / 58.85 / 15.20; TokenTM 58.12 / 15.75 / 59.36 / 15.09.
- Image count, steps and fill not stated in the fetched text.
- AttCAT numbers (a method referenced as "Att-CAT") appear here and in LibraGrad; the AttCAT paper itself (Qiang et al., NeurIPS 2022) was not read.

**LeGrad (Bousselham et al., ICCV 2025), Tables 6 and 8 [T via arXiv HTML v2]**
- Source: [arXiv 2404.03214v2](https://arxiv.org/html/2404.03214v2). Metric = area under the accuracy curve while erasing pixels 0-90% (accuracy, in %); both predicted-class and target-class maps; ImageNet val, ~50K images. Step count and fill not stated.
- Table 8, ViT-B/16 trained on ImageNet (weights not specified). Neg Pred / Neg Targ / Pos Pred / Pos Targ: rollout 53.10 / 53.10 / 20.06 / 20.06; raw attention 45.55 / 45.55 / 24.01 / 24.01; Grad-CAM 43.17 / 42.97 / 26.89 / 26.99; AttentionCAM 41.53 / 42.03 / 33.54 / 34.05; Transformer Attribution 54.19 / 55.09 / 17.01 / 16.36; Partial-LRP 50.28 / 50.29 / 19.82 / 19.80; Chefer CAM 54.68 / 55.70 / 17.30 / 16.75; LeGrad 54.72 / 56.43 / 15.20 / 14.13.
- Table 6, OpenCLIP ViT-B/16 (laion2b_s34b_b88k): rollout 44.36/44.36/23.03/23.03; raw attention 46.97/46.97/20.23/20.23; Grad-CAM 32.01/45.26/36.52/22.86; AttentionCAM 39.56/39.68/34.28/34.12; Chefer CAM 47.91/49.28/18.66/17.70; TextSpan 50.92/52.81/15.10/14.26; LeGrad 50.24/52.27/15.06/13.97.
- Lowest Pos (best) on ViT-B/16 in the Chefer-style family: LeGrad 13.97 (target class, OpenCLIP) / 14.13 (target, ImageNet ViT-B/16); highest Neg 56.43 (LeGrad, target, ImageNet ViT-B/16).

**AttnLRP (Achtibat et al., ICML 2024), Table 1 and Appendix Table B.7 [T via pdftotext]**
- Source: [arXiv 2402.05602](https://arxiv.org/pdf/2402.05602). ViT-B-16 ImageNet, 3,200 random samples (Fig. B.5 caption). Metric is the Blucher et al. area-between-curves, delta A = A_LeRF - A_MoRF (higher better), computed on the model output f_j (softmax removed: "we attribute all methods without the softmax"), so it is in logit units and unnormalised; zero baseline on input pixels, pixel-level flipping. Number of steps not given in the sections read.
- delta A (ViT-B-16): Random 0.01 +/- 0.01; Input x Grad 0.80; IG 1.54; SmoothGrad -0.04; Grad-CAM 0.27; AttnRoll 1.31; Grad x AttnRoll (Chefer) 2.60; AtMan 0.70; KernelSHAP 4.71; CP-LRP (eps) 2.53; CP-LRP (gamma rule, proposed) 6.06; AttnLRP 6.19 +/- 0.02.
- Table B.7 gives the two curves separately (logit-area units): Random A_MoRF 4.71 and A_LeRF 4.71; AttnLRP (best) A_MoRF 1.48 and A_LeRF 7.67; Grad x AttnRoll 4.01 / 6.22; Grad-CAM 5.35 / 5.63; Integrated Gradients 2.55 / 4.10.
- This is the only source I read that reports a random-order row for ViT-B/16, and it shows that random's MoRF and LeRF curves coincide (delta A ~ 0.01).

**LibraGrad (NeurIPS 2025 / arXiv 2411.16760), Tables 36 and 38 and Table 6 [T via pdftotext]**
- Source: [arXiv 2411.16760](https://arxiv.org/pdf/2411.16760). Metric: Most-Influential-First deletion, accuracy or AOPC (change in target-class probability), predicted or GT labels, over a range of occlusion fractions, normalised as 100 - MIF (higher better). Step schedule and fill not retrieved.
- ViT-B, ImageNet, predicted labels, MIF accuracy (normalised, higher better): Random 34.5; RawAtt 50.1; Attention Rollout 41.9; AliLRP 39.8; AttnLRP 44.5; DecompX 44.0; IG 46.9; Input x Grad 40.4; AttCAT 50.4; Libra AttCAT 66.4; GenAtt 61.9; TokenTM 60.6; GradCAM+ 50.5; HiResCAM 50.4; XGradCAM+ 44.0; FullGrad+ 48.2; Libra FullGrad+ 66.1; Libra XGradCAM+ 67.4; Libra GradCAM+ 65.3.
- ViT-B ImageNet MIF AOPC (normalised): Random 12.3; RawAtt 25.0; Rollout 18.8; AttnLRP 20.8; IG 22.5; AttCAT 25.3; GenAtt 34.2; TokenTM 33.8; Libra AttCAT 37.5; Libra FullGrad+ 37.2; Libra XGradCAM+ 37.7; Libra GradCAM+ 35.9.
- The "Random" row is non-trivial: random ordering reaches 34.5 on this normalised accuracy scale, and the best method 67.4, i.e. the whole useful range is about 33 points above random for ViT-B. (How much of the curve this averages over is not confirmed.)
- Larger models, Table 6: ViT-L random 29.5, best Libra FullGrad+ 62.4; EVA2-S random 21.2, Libra FullGrad+ 71.7.

**GradSkip (Buratti et al., arXiv 2607.10365, 11 Jul 2026), Table 1 [T via pdftotext]**
- Source: [arXiv 2607.10365](https://arxiv.org/pdf/2607.10365). Reports only "Insertion - Deletion" (Ins minus Del, higher better) on ViT-Base and DeiT-Base, ImageNet1K (random 5,000 val images), with three fills (Mean / Black / Random). Pixel-level. Step count and normalisation not retrieved.
- ViT-Base, Ins-Del Mean / Black / Random-fill: GradSkip 0.45 / 0.44 / 0.45; MUTEX 0.43 / 0.43 / 0.40; TIS 0.42 / 0.40 / 0.38; Finer-CAM 0.37 / 0.37 / 0.31; Pe-LRP 0.32 / 0.29 / 0.33; RISE 0.30 / 0.30 / 0.31; Chefer1 0.29 / 0.29 / 0.29; ViT-CX 0.28 / 0.31 / 0.35; AttnLRP 0.29 / 0.26 / 0.30; TAM 0.27 / 0.26 / 0.26; AH+LN 0.26 / 0.28 / 0.25.
- DeiT-Base Black: GradSkip 0.49; MUTEX 0.44; TIS 0.42. The paper claims state-of-the-art faithfulness (very recent, preprint, not peer reviewed as far as I saw).
- Note the ViT-CX gap in this paper (Ins-Del about 0.28-0.35) vs ViT-CX's own paper (0.620 - 0.161 = 0.459). Different protocol, same model family; this shows how much protocol choice moves the number.

**SEAMS (Tredowicz et al., arXiv 2607.09164v2, 27 Oct 2026), Tables 1-3 [T via pdftotext]**
- Source: [arXiv 2607.09164](https://arxiv.org/pdf/2607.09164). Standard pixel deletion: pixels ranked and "progressively removed from least to most relevant" (i.e. an LeRF-style curve, higher is better) with channel-wise mean fill, 224x224 bicubic, target-class probability, integrated 0-90% masking, in %. ViT-B/16 / DeiT-III-B/16: IxG 41.7 / 28.3; SmoothGrad 40.2 / 45.1; IntGrad 54.0 / 44.7; A-LRP 54.8 / 46.1; C-LRP 55.7 / -; LeGrad 56.4 / 63.4; DAVE 61.9 / 62.1; Extremal Pert. 55.7 / 56.5; iGOS++ 59.3 / 65.3; SEAMS 68.1 / 71.6.
- ROAD 10%-kept sufficiency (target prob %), ViT-B/16: IxG 27.5; IntGrad 51.0; A-LRP 54.8; LeGrad 26.0; DAVE 56.4; iGOS++ 42.8; SEAMS 74.2.
- The standard insertion/deletion table (Table 1) was seen for ViT-S/16 only in the text read: SEAMS class-probability target 0.822 insertion / 0.257 deletion (grey baseline for insertion). SEAMS is an optimisation (mask-learning) method, not a post-hoc attribution; its numbers are not like-for-like.

**CAAP (Izadi et al., arXiv 2603.13652v3, 10 Nov 2026), Tables 1 and 3 [T via pdftotext]**
- Source: [arXiv 2603.13652](https://arxiv.org/pdf/2603.13652). Activation-patching, patch-level method. Deletion: top-ranked pixels replaced by a constant reference; Insertion: start from a blurred image; tracked quantity f(.)_y (target class score). Numbers in percent.
- ViT-L/16 on ImageNet (Table 1), Del / Ins: RISE 55.53 / 71.83; Grad-CAM 48.99 / 70.40; Rollout 67.69 / 56.11; T-Attr 53.99 / 68.75; ViT-CX 48.57 / 71.36; TAM 49.86 / 69.52; MDA 57.02 / 62.12; MUTEX 50.84 / 68.60; CAAP 42.67 / 73.42.
- ViT-B/16 only on other datasets (Table 3). Oxford-IIIT-Pet Del / Ins: RISE 62.15 / 85.08; T-Attr 53.37 / 84.32; ViT-CX 47.79 / 85.26; CAAP 46.77 / 87.79. ImageNet-Hard: CAAP 10.37 / 30.70. Food-101: CAAP 39.11 / 71.50.
- Deletion values of ~42-68% on ViT-L/16 are far higher than the ViT-CX table's 0.16-0.29 on ViT-B; I could not determine why (the paper reports what its authors call "pixels (patches)", so patch-level masking may be involved). Treat as a different protocol.

**LIMA / "Less is More" (arXiv 2504.00470), Table 4 [T via pdftotext]**
- Source: [arXiv 2504.00470](https://arxiv.org/pdf/2504.00470). ViT-L (not B/16) and Swin-L, ImageNet, 5 correctly predicted images per class = 5,000 images; baseline value x0 = 0 (zero); trapezoid AUC divided by input size. Del / Ins on ViT-L: Saliency 0.3499 / 0.3544; IG 0.1530 / 0.2402; Kernel SHAP 0.4155 / 0.4942; RISE 0.1947 / 0.6177; HSIC-Attribution 0.1898 / 0.5253; LIMA (previous work) 0.1268 / 0.6715; LIMA (w/ SLICO) 0.0994 / 0.7405. Swin-L: RISE 0.3338 / 0.5655; LIMA 0.1371 / 0.7627.
- The lowest deletion and highest insertion AUC in the 0-1 probability-style scale that I found for a ViT-scale model: LIMA ViT-L 0.0994 / 0.7405. It is a black-box superpixel-subset search method (up to 1,660 forward passes), so it is not a cheap attribution method.

**Prior-note numbers reused (not re-verified in this pass) [P]**
- AttEXplore (ICLR 2024) on ViT-B/16: ins 0.470 / del 0.062 and IG 0.346 / 0.051; per the earlier note SG has best deletion 0.035 on ViT-B/16 — [AttEXplore supplementary](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Supplementary-Conference.pdf), via /home/duydo/WorkSpace/Latent_Transform/research_notes/Evaluating adversarial attack saliency maps/metric_protocols_and_pitfalls.md. These are the adversarial/path-attribution family (RISE reference-code protocol: zeros after normalisation = mean colour, 224-pixel steps or 224*8). This is probably the closest published protocol to ours, and its deletion values (0.035-0.062) are far lower than ours (0.175-0.180).

**Not found / not read**
- ViT-CX protocol details (the Evaluation folder in the [repo](https://github.com/vaynexie/CausalX-ViT) was not readable via the README fetch).
- Att-CAT original paper, a direct Ins/Del table for it on ViT-B/16 (only appears via TokenTM Table 4 on DeiT and LibraGrad), TokenTM's own AOPC Table 5, Guided IG on ViT, Score-CAM-on-ViT beyond the ViT-CX table.
- Raw-attention and rollout Ins/Del in the Ins/Del (not perturbation-accuracy) form beyond ViT-CX (rollout 0.251 / 0.517 on ViT-B).

### Inferences
- Cross-paper numbers are not comparable. The same family of methods on ViT-B gets Ins-Del about 0.28-0.35 in GradSkip but 0.46 in ViT-CX's own paper, and ViT-L/16 deletion of about 49% in CAAP vs 0.16-0.29 in ViT-CX, so fill, tracked quantity and patch vs pixel masking dominate.
- On the RISE-style probability scale, the best ViT-B/16 deletion in a table I read is 0.161 (ViT-CX; 0.174 Smooth-Grad, 0.180 TAM) and the best insertion 0.620 (ViT-CX), except AttEXplore [P] at del 0.062 / ins 0.470 under a different (RISE reference-code, mean fill) setup.
- Our deletion 0.180 is numerically level with ViT-CX/TAM, and the best published deletion tables for ViT-B/16 do not have a random row, so one cannot say from the literature whether 0.18 is better than random under their protocols; ours at 0.175 random indicates it is not.
- Our insertion 0.317 sits between published IG (0.263) and Occlusion/Rollout-type (0.5-0.57) numbers; it is below nearly every published attention/CAM method (0.456-0.620).

## 2. Random-baseline AUC for ViT-B/16 and whether the high ViT random baseline is known

### Takeaway
I found no paper that tabulates a random-order Ins/Del AUC for ViT-B/16 on the probability scale, so our random 0.175 / 0.175 cannot be checked against a published number. What is published: AttnLRP's random row on ViT-B-16 (logit scale, zero fill, pixels) has MoRF and LeRF curve areas both 4.71, ie random MoRF equals random LeRF as expected; and LibraGrad's random MIF row for ViT-B is 34.5 (accuracy) / 12.3 (AOPC) on a normalised scale where the best method reaches about 67 / 37.

### Cited Findings
- AttnLRP: Random ViT-B-16 delta A = 0.01 +/- 0.01, A_MoRF = A_LeRF = 4.71 (logit scale; 3,200 images; zero baseline) — [arXiv 2402.05602 Table 1 and B.7](https://arxiv.org/pdf/2402.05602)
- LibraGrad: Random ViT-B ImageNet MIF accuracy 34.5, AOPC 12.3 (normalised 100-MIF scale); ViT-L random 29.5; EVA2-S random 21.2 — [arXiv 2411.16760 Tables 6, 36, 38](https://arxiv.org/pdf/2411.16760)
- Back to the Baseline (Picard et al., Dec 2025): on a pre-trained ViT with patch size 16 (vit_keras), "Insertion is slightly unstable in the ViT, and Deletion is as unreliable as with the ResNet50"; on ResNet-50, deletion rankings vary strongly with the baseline and about 80% of the Insertion score is accumulated in the early, mostly-baseline (out-of-distribution) regime; the ViT results are given as figures only (no numeric table recovered) — [arXiv 2512.11433](https://arxiv.org/pdf/2512.11433), Appendix D
- Back to the Baseline also states that, for some baselines, the model "predicts with a high softmax score" on baseline-only images, which contradicts information removal (text in appendix; exact baselines not read in detail) — [arXiv 2512.11433](https://arxiv.org/pdf/2512.11433)
- ICLR 2026 "Faithfulness Under the Distribution" argues that zeroing/masking Ins/Del pushes samples off-manifold; on ViT-B/16 (ImageNet-1k, 1,000 images) the intermediate Ins/Del samples are detectable as OOD with energy-detector AUROC 0.8784 [S, page summary, not the paper's tables] — [papernotes summary](https://en.papernotes.org/ICLR2026/interpretability/faithfulness_under_the_distribution_a_new_look_at_attribution_evaluation/)
- SEAMS notes constant-value masking introduces distribution shift and so adds a ROAD in-distribution imputation protocol — [arXiv 2607.09164](https://arxiv.org/pdf/2607.09164)
- A 2026 industrial-inspection paper reports a random-pixel-permutation deletion baseline of 0.480 for ViT-Tiny, against Rollout 0.221 [S, search snippet only, not verified] — [arXiv 2605.14255](https://arxiv.org/pdf/2605.14255)
- A CVPRW 2024 supplement notes that painting a mostly black patch black does not remove information [S, search snippet] — [SkipPLUS supplement](https://openaccess.thecvf.com/content/CVPR2024W/TCV2024/supplemental/Mehri_SkipPLUS_Skip_the_CVPRW_2024_supplemental.pdf)

### Inferences
- The finding that random ordering of pixels keeps ViTs far from the floor (random insertion 0.175; AttnLRP random curves areas of 4.71 vs 7.67 best; LibraGrad random 34.5 vs best 67) is consistent with ViT robustness to scattered pixel dropout: pixel-level random masking spreads the removal over every patch token, and the ViT can still use the surviving pixels; but I did not find a paper stating this explicitly for ViT-B/16. Ours (random Del 0.175, Ins 0.175) is a hypothesis for the ResNet-50 vs ViT difference (0.069 vs 0.175), not a documented fact.
- Under random order Del and Ins should be approximately equal (both traverse the same random mask path from opposite ends) -- exactly the 0.175/0.175 we see, and AttnLRP's random MoRF = LeRF = 4.71. So the useful signal is deletion gap = random - method and insertion gap = method - random. By that measure our deletion gap is -0.005 (no better than random) and our insertion gap is +0.142.
- Published methods barely beat random on deletion once random is known: LibraGrad's best-vs-random MIF gap is about 33 points on a 100-point scale; AttnLRP best vs random about 6.2 logit-area units on a random level of 4.7.

### Gaps
- No ViT-B/16 random-order Ins/Del on the softmax-probability scale was found; the ViT-CX, Chefer, LeGrad, TokenTM and GradSkip tables have no random row.
- Back to the Baseline ViT appendix figures were not converted to numbers.

## 3. Highest insertion / lowest deletion on ViT-B/16, and the SOTA methods

### Takeaway
By source and scale: highest probability-scale insertion 0.620 and lowest deletion 0.161 for ViT-B/16 in the ViT-CX table (the lowest ViT-B/16 deletion I saw anywhere is 0.062 from AttEXplore [P], under a different protocol); best Chefer-style positive perturbation 13.97 (LeGrad, target class), best negative 59.36 (TokenTM, DeiT GT) or 56.43 (LeGrad, ViT-B/16); 2026 preprints GradSkip (ViT-Base Ins-Del 0.44-0.49) and SEAMS/CAAP claim SOTA on their own protocols.

### Cited Findings
- ViT-CX: ViT-B Del 0.161 / Ins 0.620; DeiT-B 0.211 / 0.802 (Occlusion 0.801 Ins close); Swin-B 0.271 / 0.761 — [ViT-CX Table 1](https://ar5iv.labs.arxiv.org/html/2211.03064)
- LeGrad: positive perturbation 15.20 pred / 14.13 target; negative 54.72 / 56.43 on ViT-B/16 ImageNet — [arXiv 2404.03214 Table 8](https://arxiv.org/html/2404.03214v2)
- TokenTM: DeiT neg 58.12 pred / 59.36 GT, pos 15.75 pred / 15.09 GT — [arXiv 2403.14552 Table 4](https://arxiv.org/html/2403.14552v1)
- AttnLRP: highest delta A on ViT-B-16 among attribution methods 6.19 (gamma-CP-LRP 6.06 close), KernelSHAP 4.71 — [arXiv 2402.05602 Table 1](https://arxiv.org/pdf/2402.05602)
- GradSkip: best Ins-Del on ViT-Base 0.44-0.45 (Black / Mean) — [arXiv 2607.10365 Table 1](https://arxiv.org/pdf/2607.10365)
- LibraGrad variants: highest ViT-B MIF accuracy 67.4 (Libra XGradCAM+), AOPC 37.7 — [arXiv 2411.16760 Tables 36, 38](https://arxiv.org/pdf/2411.16760)
- LIMA (ViT-L, not B/16): Del 0.0994 / Ins 0.7405 — [arXiv 2504.00470 Table 4](https://arxiv.org/pdf/2504.00470)
- SEAMS (pixel deletion LeRF-style, ViT-B/16): 68.1, vs LeGrad 56.4 — [arXiv 2607.09164 Table 2](https://arxiv.org/pdf/2607.09164)

### Inferences
- If our numbers are to be compared with a single ViT-B/16 published row, ViT-CX Table 1 (Del / Ins at 0.161 / 0.620) and the AttEXplore row [P] are the only ones on the same probability scale; the ViT-CX numbers should be taken as ranges, since fill and steps are unspecified.

### Gaps
- Guided IG on ViT, Score-CAM variants other than ViT-CX Table 1, and any 2025-2026 ViT-B/16 table beyond those above were not found. The Att-CAT original and MDA (ICLR 2025) papers were not read directly (MDA appears only inside CAAP's tables, ViT-L/16 Del 57.02 / Ins 62.12).

## 4. Protocols closest to ours

### Takeaway
Closest are (a) the RISE-reference-code-style pixel Ins/Del used by the attack-path attribution family (AttEXplore and ViT-CX style; softmax probability, pixel-level, normalised AUC in [0,1], one 5,000-image or 1,000-image subset), and (b) ViT-CX Table 1. The Chefer-family perturbation tests (accuracy AUC over 10-90% erased, in percent) and AttnLRP (logit, zero fill, difference of two curves) are different quantities.

### Cited Findings
- ViT-CX: pixel-level, target class score, 5,000 ImageNet val images, saliency min-max normalised — [ar5iv](https://ar5iv.labs.arxiv.org/html/2211.03064)
- AttEXplore / attack-based attribution on ViT-B/16 with ins 0.470 / del 0.062 [P] — [supplement](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Supplementary-Conference.pdf)
- Chefer et al., LeGrad, TokenTM: top-1 accuracy AUC, pixel erasing 10-90% (TA/GAE) or 0-90% (LeGrad), ImageNet val — see Section 1
- AttnLRP: pixel-level flipping, zero baseline, logit scale, 3,200 images — [arXiv 2402.05602](https://arxiv.org/pdf/2402.05602)
- LIMA: baseline 0, trapezoid AUC divided by input size, 5,000 images — [arXiv 2504.00470](https://arxiv.org/pdf/2504.00470)
- GradSkip: mean, black and random fills, pixel-level, 5,000 ImageNet val images — [arXiv 2607.10365](https://arxiv.org/pdf/2607.10365)
- CAAP: deletion with constant fill and insertion from a blurred image, target-class score — [arXiv 2603.13652](https://arxiv.org/pdf/2603.13652)

### Inferences
- Patch-level versus pixel-level: CAAP, ViT-based activation work and ROAD-style protocols treat patches/tokens, and their numbers differ strongly from pixel-level ones (Del 42-68% on ViT-L/16 in CAAP vs 0.16-0.29 in ViT-CX), so compare to our pixel-level protocol only against pixel-level papers (ViT-CX, GradSkip, AttnLRP, AttEXplore, LIMA).
- Recommended for like-for-like comparison with our figures: report our numbers with a random-map row, the same maps scored under black / mean / blur fills, and ViT-B/16 insertion also from a blurred start (as CAAP and RISE do), since GradSkip shows fill choices change Ins-Del by up to 0.10 for the same method (e.g. ViT-CX Mean 0.28 vs Random-fill 0.35).

### Gaps
- Steps and fill for ViT-CX, step counts for AttnLRP / TokenTM / LeGrad were not stated in the text I read.
- Whether published papers use a 224x224 vs 256x256 input and the model weights (timm augreg vs original) is mostly unreported.
