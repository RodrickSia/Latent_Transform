# Adversarial-perturbation / attack-path attribution maps scored with insertion/deletion (ResNet-50, ViT-B/16)

Status key: [T] = number read from a fetched table/full text in this session; [P] = from a previous-notes file (already verified there from primary text; see /home/duydo/WorkSpace/Latent_Transform/research_notes/Evaluating adversarial attack saliency maps/attack_path_attribution_methods.md); [S] = search snippet only, not verified.

## Q1. Which 2023-2026 papers treat the perturbation or attack path as the saliency map, and what are their ResNet-50 / ViT-B/16 / DeiT / Swin numbers?

### Takeaway
Every paper in this family (AGI, BIG, MFABA, AttEXplore, ISA, LA, AttEXplore++, FAMPE) integrates gradients along an attack path. None uses a one-shot perturbation magnitude. Only AttEXplore (ICLR 2024), AttEXplore++ and FAMPE report any ViT (ViT-B/16; LA and AttEXplore++ also MaxViT-T). I found no attack-path attribution paper reporting DeiT or Swin. My additional searches surfaced no new 2025-2026 paper in this exact family beyond AttEXplore++ (arXiv Dec 2024, journal version in Pattern Recognition 2026) and FAMPE (Oct 2025).

### Cited Findings
- ResNet-50 insertion/deletion, 1000 ImageNet images [P]: AttEXplore 0.4197/0.0293 ([ICLR 2024 PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ef26da2f5b7a2d5d374dd13464c781-Paper-Conference.pdf), Table 1); AGI 0.3796/0.0465 (same table); LA 0.5196/0.0486 vs best baseline AGI 0.4148/0.0622 ([LA arXiv 2408.07736](https://arxiv.org/html/2408.07736)); AttEXplore++ 0.4377/0.0353, AttEXplore 0.4116/0.0310 ([arXiv 2412.19523](https://arxiv.org/html/2412.19523v1)); MFABA-sharp 0.3237/0.0566, AGI 0.3695/0.0383, IG 0.1467/0.0302 ([MFABA arXiv](https://arxiv.org/html/2312.13630)). ISA reports a different-scale number (0.6065 on ResNet-50, quantity as recorded in earlier notes, [ISA PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhu24a/zhu24a.pdf)); do not compare it with the others, protocols differ.
- ViT-B/16 insertion/deletion, 1000 ImageNet images [T], [AttEXplore++ arXiv HTML Table II](https://arxiv.org/html/2412.19523v1): BIG 0.4221/0.0928; DeepLIFT 0.2964/0.0632; EG 0.3607/0.3293; FIG 0.2157/0.0709; GIG 0.3354/0.0461; IG 0.3458/0.0513; MFABA 0.3651/0.1253; SG 0.4282/0.0346; SM 0.3731/0.1246; AGI 0.4251/0.0692; AttEXplore 0.4724/0.0610; AttEXplore++ 0.4977/0.0795.
- Same paper, Table III [T]: AttEXplore+ with different transferable attacks on ViT-B/16 (ins/del): BIM 0.3555/0.1143; PGD 0.3669/0.1013; MIM 0.3255/0.1272; DIM 0.3598/0.1779; SIA 0.3610/0.1451; SI-NIM 0.3570/0.0817; TIM 0.3868/0.1627; MIG 0.4977/0.0795; GRA 0.4096/0.0555. Note a plain PGD path is only 0.3669/0.1013, i.e. attack choice matters a lot.
- Earlier ICLR AttEXplore paper gave ViT-B/16 (appendix Table 7) as AttEXplore 0.470/0.062, AGI 0.425/0.069, SG 0.428/0.035, BIG 0.422/0.093 [P]. These agree with the AttEXplore++ Table II values within rounding (0.4724/0.0610 vs 0.470/0.062 is a small mismatch; both come from the same group).
- MaxViT-T (a hybrid transformer) [P]: LA 0.6715/0.2333; AttEXplore++ 0.6368/0.1750; AttEXplore 0.5882/0.1293 ([LA](https://arxiv.org/html/2408.07736), [AttEXplore++](https://arxiv.org/html/2412.19523v1)). Deletion on ViT-type models is roughly 3-5x worse than on CNNs across the whole family.
- FAMPE (arXiv 2510.03245), mean over 5 models incl. ViT-B/16 [P]: insertion/deletion AttEXplore 0.4031/0.1411, FAMPE selected-alpha 0.4600/0.1231, AGI 0.3341/0.1558, IG 0.2219/0.1853; per-model ViT-B/16 numbers not extracted ([FAMPE](https://arxiv.org/html/2510.03245)).
- Reproducibility warning on AttEXplore++: the paper gives no formal criterion for picking the best attack per model ("most optimal strategy", MIG for ViT-B/16); the choice matches the highest insertion in Table III, i.e. it is selected on the evaluation metric. The paper's text (Sec. V-F) attributes the 0.4977 ViT insertion to GRA but Table III lists it under MIG (internal inconsistency) [T] ([arXiv](https://arxiv.org/html/2412.19523v1)). A search snippet says the same about oracle-style selection [S] ([ScienceDirect journal version](https://www.sciencedirect.com/science/article/pii/S0031320326014603)).
- Other 2025-2026 ViT attribution papers found, NOT attack-path based (only relevant as ViT insertion/deletion references): CoIBA (CVPR 2025, DeiT-B/Swin, [PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Hong_Comprehensive_Information_Bottleneck_for_Unveiling_Universal_Attribution_to_Interpret_Vision_CVPR_2025_paper.pdf)) [S]; CAAP (arXiv 2603.13652, activation patching) [S]; DAVE (arXiv 2602.06613) [S]; HiLRP (arXiv 2609.01282) [S]. Numbers not read.
- eXIAA (arXiv 2511.10088) uses explanations (saliency/IG/DeepLIFT) to guide attacks on ViT-B16: the reverse direction (explanation -> attack), not attack -> explanation [S] ([arXiv](https://arxiv.org/html/2511.10088)).

### Inferences
- The closest published setting to ours is the AttEXplore/LA line on ResNet-50 and ViT-B/16 with RISE-style CausalMetric, 1000 ImageNet images, which is the same image count as ours. Our one-shot |delta| map is a much weaker object than their path-integrated maps (they integrate gradients over 10-20 attack steps, with eps up to 48/255 in AttEXplore).
- Best-reported ResNet-50: LA 0.5196/0.0486 (ins/del); best ViT-B/16: AttEXplore++ 0.4977/0.0795 for insertion, SG 0.0346 for deletion (SG is not an attack-path method).

### Gaps
- No DeiT or Swin results from an attack-path method were found.
- Per-model ViT-B/16 FAMPE numbers and the ScienceDirect journal numbers not retrieved.
- Exact protocol for ViT-B/16 in AttEXplore++ (baseline, step, resolution) is unspecified in the paper [T]. For the code protocol of the LMBTough repos (zeros substrate, 224, softmax, batch 100) see the earlier notes [P].

## Q2. Do any report insertion/deletion for a plain perturbation magnitude |x_adv - x| (not an integrated path)?

### Takeaway
I found none. The nearest published analogue is the "blurDiff" baseline in the Perceptual Ball paper (L2 distance between image and a blurred copy of itself), which is an input-difference map, not an adversarial delta.

### Cited Findings
- Perceptual Ball (Elliott et al.) builds its saliency from an adversarial perturbation (squared perturbation averaged across channels, then Gaussian blur). ImageNet val, 5000 images, VGG19bn, RISE implementation, deletion fills with gray, insertion starts from a blurred image. Table 2 [T] ([ar5iv](https://ar5iv.labs.arxiv.org/html/1912.09405)), deletion/insertion: Gradient 0.19/0.51; GuidedBP 0.14/0.57; Grad-CAM 0.11/0.64; RISE 0.12/0.65; NormGrad 0.09/0.58; blurDiff(sigma 2.5) 0.14/0.59; "Us" (perturbation-based) sigma 0.0: 0.07/0.54; sigma 1.0: 0.09/0.61; sigma 2.5: 0.11/0.62; sigma 5.0: 0.12/0.63; "Us NoPer" sigma 0.0: 0.10/0.42. No random-map row in the table.
- In that paper, blurring the map raises insertion and worsens deletion (deletion 0.07 -> 0.12 as sigma 0 -> 5; insertion 0.54 -> 0.63). Authors state it as an observation without explanation [T] ([ar5iv](https://ar5iv.labs.arxiv.org/html/1912.09405)).
- Meaningful-perturbation-type papers (Fong & Vedaldi) are covered in the earlier notes; they do not report a raw-delta baseline either.
- Search for "|x_adv - x| saliency baseline insertion deletion" returned no paper reporting it [S].

### Inferences
- Our |x_adv - x| + random-order comparison appears to be a genuinely unreported baseline; a comparison with the Perceptual Ball's unblurred perturbation (insertion 0.54 only after the perceptual regularizer; "NoPer" 0.42) is the best available reference, but it is on VGG19bn with blur insertion, not comparable to black-start insertion.

### Gaps
- No ResNet-50/ViT-B/16 numbers for a raw perturbation-magnitude map exist in anything I found.

## Q3. Best-reported insertion/deletion in this family and under which protocol

### Takeaway
See Q1 numbers. Protocols differ by paper, so cross-paper comparison is unsafe.

### Cited Findings
- Common protocol (AGI, MFABA, AttEXplore, LA, ISA code) [P]: RISE CausalMetric, 224x224, softmax probability of the target class, zeros substrate for both insertion and deletion, 1000 ImageNet images, ~225-point grid (step 224), model wrapped with normalization inside. AttEXplore++ and FAMPE do not specify the substrate; FAMPE mentions a 101-point grid [P].
- Baselines for the same-paper comparisons are quoted from that paper's own tables; AGI's insertion on Inception-v3 is reported as 0.561 (AGI), 0.4629 (MFABA), 0.4243 (AttEXplore), 0.6256 (ISA), showing the same method gets different numbers across papers [P].
- Perceptual Ball protocol differs (gray deletion, blurred-image insertion, VGG19bn, 5000 images) [T].
- iGOS++ metrics section says insertion/deletion must be read jointly [T] ([iGOS++](https://arxiv.org/html/2012.15783v1)).

### Inferences
- With black start for insertion and black fill for deletion (ours), numbers sit on the same footing as the LMBTough-code numbers, provided we use softmax probability of the clean top-1 class and the same grid.

### Gaps
- LA and AttEXplore++ code protocol not checked.

## Q4. Do these papers observe weak deletion with strong insertion for attack-derived maps (ours: del 0.075 vs random 0.069; ins 0.13 vs random 0.069 on ResNet-50)? Any explanation?

### Takeaway
Not as a finding about attack-derived maps. The only related remarks go in the opposite direction or are about different objects. Within the attack-path family, weak deletion on ViT-type models is visible in tables but not discussed as an anomaly.

### Cited Findings
- iGOS++ states that "adversarial examples can break the deletion metric with ease and achieve near perfect score" but "usually do poorly on the insertion score", and concludes insertion indicates whether a generated mask is adversarial (Sec. 5.1/5.2) [T] ([iGOS++](https://arxiv.org/html/2012.15783v1)). This is about optimized masks that behave adversarially (deletion collapses probability with tiny, non-semantic pixel sets), not about |x_adv - x| rankings. It is the opposite pattern from ours (our deletion is not near perfect).
- In the family tables, deletion is noticeably worse on ViT/MaxViT (0.06-0.33 ViT-B/16; 0.13-0.24 MaxViT-T) than CNNs (0.03-0.06), and AttEXplore++ has worse deletion than AttEXplore on 3 of 5 models; SG/GIG beat it on ViT-B/16 deletion (0.0346/0.0461 vs 0.0795) [T]/[P]. The authors do not explain this.
- 2411.14946 argues insertion/deletion are affected by distribution shift from the pixel modification and proposes adversarial-perturbation-based evaluation [S] ([arXiv](https://arxiv.org/html/2411.14946v1)); it is a potential explanation for odd deletion behavior, not a measurement of it.

### Inferences
- A plausible (untested by any source) explanation for our result: a CW-margin perturbation at eps 8-20/255 is high-frequency and spread over the image, so top-|delta| pixels are not the evidence-bearing pixels; blackening scattered pixels is weakly harmful (del ~ random), whereas inserting top-|delta| pixels onto black concentrates on high-gradient/edge/textured regions, which carry more information than random pixels (ins 0.13 > 0.069). The Perceptual Ball finding that smoother maps raise insertion but hurt deletion is consistent in spirit. A blur or low-pass of |delta|, a random-latent-delta control, and an image-gradient/edge-magnitude baseline would test this.

### Gaps
- No paper reports random-baseline rows alongside attack-derived maps for deletion on ResNet-50 or ViT-B/16, so our deletion-vs-random observation has no published comparison.
- Search coverage was limited (approx. 12 tool calls); the 2026 literature may contain papers my queries missed.
