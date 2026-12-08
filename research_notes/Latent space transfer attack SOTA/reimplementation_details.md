# Re-implementing the strongest diffusion / VAE-latent transfer attacks in the LTA codebase (SD-1.5 VAE fp16, ResNet-50 surrogate, 9 targets, RTX 2080 Ti 11 GB), as of Nov 2026

Scope and provenance. This file adds to `research_notes/Generative transfer attack SOTA/diffusion_based_attacks.md` and `latent_space_attacks.md`. It does not repeat their full ASR tables (DiffAttack Table 1, IDATA Table 1, ACA Table 1, TRAIL, NatADiff, AdvAD, TransferAttack README); it only cites the rows needed here. The new material is **code-level**: I shallow-cloned the official repos (DiffAttack, ACA, APA, Diff-PGD, AdvAD, and the TransferAttack `generation/diffattack.py` port) and read the attack loops and argparse defaults directly. Hyperparameters marked [CODE] come from those files. [PAPER] means taken from the paper or an earlier note's table read. [FETCH] means a WebFetch summary of the paper HTML (not checked line by line). [INFERENCE] means my own estimate.

Shortlist by "has official code + strongest numbers + fits the user's pipeline":
1. **APA** (NeurIPS 2025): SD-**1.5**, strongest published ResNet-50-surrogate transfer (88.02 avg ASR), code public.
2. **DiffAttack** (TPAMI 2024): the de-facto baseline. Third-party numbers exist on exactly the user's TransferAttack target set.
3. **ACA** (NeurIPS 2023): the simplest loop (skip-gradient, no backprop through the UNet). APA's Stage-2 is built on it.
4. **Diff-PGD** (NeurIPS 2023): the only one with an eps=16/255 budget built in, but it uses a pixel-space ADM model, not SD.
AdvAD (NeurIPS 2024) has code but is pixel-space and imperceptibility-first (transfer 15-44%), so it is a poor fit. IDATA (MM 2026) and TRAIL (2025) have the best numbers among their families, but I found no public code for either.

---

## Q1. Per-candidate re-implementation details: repo, license, checkpoints, attack loop, hyperparameters, memory and time, fit in 11 GB

### Takeaway
All four candidates with code are small loops around a diffusers `StableDiffusionPipeline` (or an ADM model for Diff-PGD), and none needs training except APA's per-image LoRA. They differ in two ways: (i) whether the gradient goes through the UNet chain (DiffAttack: through 5 steps with CFG; APA-GC: through ~10 checkpointed steps) or skips it (ACA, APA-SG: the gradient with respect to the final latent z_0 is applied to the inverted noise latent x_T); (ii) the resolution (DiffAttack 224 native; ACA/APA 512, then downsampled to 224 for the classifier). DiffAttack is fp32 and needs about 14 GB, so it will not fit on 11 GB as released. ACA and APA-SG only need inference-mode UNet passes plus one VAE-decoder backward, so they should fit easily.

### Cited Findings

**A. DiffAttack (Chen et al., TPAMI 2024; arXiv 2305.08192)**
- Repo: https://github.com/WindVChen/DiffAttack. License **Apache-2.0** [CODE: LICENSE]. The README says "GPU: 1x high-end NVIDIA GPU with at least 16GB memory". The code supports the latest diffusers (0.30.3), but the authors say results may differ slightly and recommend `diffusers==0.9.0` with the backup script `diff_latent_attack-0.9.0.py` to reproduce the paper — [README](https://github.com/WindVChen/DiffAttack).
- Checkpoint: **Stable Diffusion 2.0 base** (`stabilityai/stable-diffusion-2-base`), not SD-1.5. The README notes the original HF repo "has been retracted or set to private". The default is now the mirror `Manojb/stable-diffusion-2-base` [CODE: README + main.py `--pretrained_diffusion_path`]. The pipeline loads in default dtype (fp32) with `DDIMScheduler.from_config` [CODE: main.py].
- argparse defaults [CODE: main.py]: `--diffusion_steps 20` (total DDIM steps), `--start_step 15`, `--iterations 30`, `--res 224` (asserted to be a multiple of 32 and >= 96), `--guidance 2.5`, `--attack_loss_weight 10`, `--cross_attn_loss_weight 10000`, `--self_attn_loss_weight 100`, `--is_apply_mask False`, `--is_hard_mask False`. Seed 42, cudnn deterministic. The README advises raising `--start_step` (weaker inversion) or using `--is_apply_mask` for images that distort too much.
- Loop, from `diff_latent_attack.py::diffattack` [CODE]:
  1. Prompt = the refined ImageNet class name of the ground-truth label (`dataset_caption/imagenet_label.refined_Label`), duplicated for batch 2 (original branch + adversarial branch).
  2. DDIM inversion with guidance 0 (`ddim_reverse_sample(..., num_inference_steps, 0, res)`). It takes the inverted latent at index `start_step-1`, so denoising runs over `timesteps[15:]`, i.e. **5 of 20 DDIM steps** (the inversion goes about 25% of the way to noise).
  3. Null-text style optimisation of the unconditional embedding: AdamW lr 1e-1, MSE against the inversion trajectory, `10 + 2*ind` inner steps at each of the 5 timesteps. It stores one uncond embedding per step.
  4. Registers Prompt-to-Prompt attention hooks (`AttentionControlEdit`, `self_replace_steps=1.0`, so the self-attention loss is on for all steps). It only stores maps with at most `(res//16)^2` tokens (196 at 224, i.e. the 14x14 and 7x7 layers). Cross-attention is aggregated at `res//32` = 7x7 from the "up" and "down" blocks.
  5. **Optimised tensor: the inverted latent x_t** (shape 1x4x28x28 at 224), AdamW lr **1e-2**, 30 iterations. Each iteration runs the full 5-step denoise **with gradient** on `cat([original_latent, latent])` under CFG 2.5 (4 UNet streams per step), decodes `vae.decode(latents/0.18215)[1:]`, maps to [0,1], ImageNet-normalises and classifies.
  6. Loss = `self_attn_loss*100 + (-CE(pred,label))*10 + var(cross_attn_map_of_true_label_tokens_after)*10000`. The self-attention loss is the MSE between the adversarial branch's self-attention maps and the original branch's, summed over hooked layers and steps. The cross-attention term is the **variance** of the adversarial branch's cross-attention map on the label tokens. Minimising it spreads attention out ("deceiving" the diffusion model) [CODE].
  7. No L-p projection anywhere. The output is decoded at 224 and saved as uint8 PNG [CODE].
- Cost [PAPER, App. M Table 16, via earlier note]: 29.9 s/image and 14083 MB on an RTX 3090 (fp32). NatADiff measured 14.2 s/sample — [arXiv 2305.08192](https://arxiv.org/pdf/2305.08192), [NatADiff 2505.20934](https://arxiv.org/pdf/2505.20934).
- TransferAttack port (Trustworthy-AI-Group, MIT license): `transferattack/generation/diffattack.py` keeps the same defaults (20 / 15 / 30 / 224 / 2.5 / 10 / 10000 / 100) and SD-2-base. It prints that it "ignores epsilon, alpha, epoch, and decay. Resolution is fixed at 224. Batch size must be 1 to avoid OOM errors". It also warns that TransferAttack loads torchvision **IMAGENET1K_V2** weights while the original uses **V1**, "This will cause performance differences from the paper" [CODE] — [repo](https://github.com/Trustworthy-AI-Group/TransferAttack).

**B. ACA (Adversarial Content Attack; Chen, Li, Wu, Jiang, Ding, Zhang, NeurIPS 2023; arXiv 2305.10665)**
- Repo: https://github.com/Omenzychen/Adversarial_Content_Attack (APA's README links to it as "ACA"). License text: "only free for academic research purposes but has no authorization for commerce" (no SPDX file seen). Part of the code comes from Prompt-to-Prompt [CODE: README]. Pinned env: Python 3.8, torch 1.12.1, timm 0.9.5, TensorFlow 2.11 (for some target models), `diffusers == 0.3.0`, pyiqa 0.1.6.3 [CODE: README].
- Pipeline [CODE: README + scripts]: (1) `generate_prompts.py` makes a caption per image with **BLIP-2**. (2) `image_latent_mapping.py` runs **null-text inversion** on **CompVis/stable-diffusion-v1-4**, `NUM_DDIM_STEPS = 50`, `GUIDANCE_SCALE = 7.5`, `num_inner_steps=10`, `early_stop_epsilon=1e-5`, offline, and stores x_T plus 50 uncond embeddings (77x768) per image. (3) `adversarial_latent_optimization.py` does the attack. DDIM scheduler `beta_start=0.00085, beta_end=0.012, scaled_linear, clip_sample=False, set_alpha_to_one=False`. Resolution 512x512.
- Attack defaults [CODE: argparse; README command]: `--steps 10 --alpha 0.04 --eps 0.1 --beta 0.1 --norm 2 --mu 1 --lp linf`. The loop [CODE]: for k in 10 steps, run the **full 50-step CFG-7.5 denoise without gradient** from `adv_latents` (= x_T + delta). Then take `latents_last` (the final z_0) as the leaf, decode, clamp, `F.interpolate` to the classifier size and normalise. The loss is `CE(outputs,label) - 0.1*||image_m - raw_img||_2` (MSE term on normalised pixels). Backprop goes **only through the VAE decoder and classifier**. The gradient with respect to z_0 is L1-normalised, accumulated as momentum (`mu=1`), and applied **to x_T** as `adv = adv + 0.04*sign(m)`, then clamped to `|adv - x_T|_inf <= 0.1` in latent units. This is a "skip gradient" approximation. It keeps the last iterate that fooled the surrogate.
- Cost [PAPER Table 4, via earlier note]: 60.0 s mapping + 65.33 s attack = 125.33 s/image on an A100. NatADiff measured 96.8 s — [arXiv 2305.10665](https://arxiv.org/pdf/2305.10665).

**C. APA (Adversary Preferences Alignment; Jiang, Chen, ..., Bo Li, Wenqiang Zhang; NeurIPS 2025; arXiv 2506.01511)**
- Venue confirmed: NeurIPS 2025 main track — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f539e9461f89a12caea30645605eef51-Abstract-Conference.html). The paper says code "will be available". The repo https://github.com/deep-kaixun/APA is now public and cloneable (Nov 2026). **I saw no LICENSE file** in the clone, so the license is unknown [CODE].
- Requirements: torch >= 2.1, diffusers, peft, transformers, accelerate. Checkpoints come via ACA's download script (`resnet50-0676ba61.pth`, `mobilenet_v2-b0353104.pth`; I believe these are the torchvision V1 files, unverified — see Q4 Gaps). The dataset is the NCF / ImageNet-compatible 1000 images [CODE: README, model_ckpt/download.sh].
- SD model: `--sd_name runwayml/stable-diffusion-v1-5` by default (alternative `stabilityai/stable-diffusion-2-1-base`) [CODE]. This is **the same SD-1.5 VAE the user already uses**.
- **Stage 1, Visual Consistency Alignment** (`visual_alignment.py`) [CODE]: a **per-image LoRA** on the UNet, `rank 8`, `lora_alpha 8`, gaussian init, AdamW `lr 1e-4`, `n_epochs 200` (= 200 steps, batch 1), `noise_offset 0.1`, `max_grad_norm 1.0`. It is trained with the standard denoising loss on the single image + class-name prompt, at random t in [0,1000). The paper describes it as rule-based similarity reward alignment [FETCH].
- **Stage 2, Attack Effectiveness Alignment** (`attack_alignment.py` + `pipe_ours.py`) [CODE defaults]: `--niters 10 --alpha 0.04 --eps 0.4 --index_cond 40 --use_noise_optim True --use_da True --inversion_step 10 --gradient_back skip-gradient`. Prompt = class name, `guidance_scale=1.0` (no CFG, one UNet stream), DDIM 50. The image is loaded at **512** (`get_img(resolution=512)`) and resized to **224** for the classifier.
  - **APA-SG** (skip-gradient): full 50-step DDIM inversion to x_T. Each outer iteration does a 50-step denoise. At each of the last 10 steps (`i >= index_cond=40`), a step-wise "reward" adjusts the noise prediction: `noise_pred -= sqrt(1-abar_t) * sign(m)`, where m accumulates the L1-normalised gradient of CE with respect to x_t through the predicted x0. The predicted x0 is blended with the clean latent by `sqrt(1-abar_t)`, decoded, resized to 224 and classified. Those step x0-preds are also stored for **diffusion augmentation**: each decoded x0-pred is averaged with the final image, then randomly resized and padded (`ori_trans`; a SIA variant also exists). Trajectory-level step: gradient of CE over the augmented batch with respect to the final z_0, L1-normalised, momentum, `x_T += 0.04*sign(m)`, clamp `|x_T' - x_T|_inf <= 0.4` [CODE].
  - **APA-GC** (gradient checkpoint): invert only `inversion_step=10` of 50 steps. Then the remaining ~10 denoising steps run under `torch.utils.checkpoint` (`use_reentrant=False`) with **true backprop** to the partially inverted latent, plus the same step-wise guidance [CODE]. The paper's settings are "T = 50 for APA-SG, T = 10 for APA-GC, T_a = 10, N = 10, mu = 0.04, eps_a = 0.4" [FETCH].
- Cost: the paper gives no seconds or memory in the main text (it says APA-GC trades time for memory) [FETCH]. Per image, by my count of the code, the work is 200 LoRA steps + 50 inversion UNet calls + 10 x (50 UNet calls + 10 VAE-decoder backwards + 1 augmented batch backward) [INFERENCE].

**D. Diff-PGD (Xue, Araujo, Hu, Chen, NeurIPS 2023; arXiv 2305.16494)**
- Repo: https://github.com/xavihart/Diff-PGD. **No LICENSE file** in the clone [CODE]. The diffusion model is **OpenAI guided-diffusion 256x256 unconditional ADM** (`256x256_diffusion_uncond.pt`), pixel space, **not Stable Diffusion** [CODE: README].
- Defaults [CODE: `code/attack_global.py`, last active line]: `Attack_Global('resnet50', 0, 'ddim50', t=3, eps=16, iter=10, alpha=2, version='v2')`. The model is respaced to 50 DDIM steps, and SDEdit adds noise to respaced step t=3 then denoises 3+1 steps. eps=16/255 and alpha=2/255 L-inf. The paper reports about 7 s/sample (v1) and about 4 s (v2) on an RTX A6000, and 99.6% white-box ResNet-50 success at 16/255 [PAPER, via earlier note].
- Loop [CODE]: v1 = advertorch `LinfPGDAttack` (rand_init, CE sum) on `classifier(SDEdit(x+delta))`, with exact backprop through the denoiser. v2 = run `SDEdit(x+delta)` without gradient, take the gradient of CE at the SDEdit output, and apply its sign to delta (a straight-through / BPDA approximation). Then `delta=clamp(delta,-eps,eps)`. The label is the surrogate's clean prediction. **The released adversarial sample is `x_adv_diff = SDEdit(x+delta)`**, which is not exactly inside the eps-ball of x. The code saves both `x_adv` and `x_adv_diff` [CODE].

**E. AdvAD (Li, He, Luo, Hu, Wang, Kang, NeurIPS 2024; arXiv 2503.09124)**
- Repo: https://github.com/XianguiKang/AdvAD. No LICENSE file seen. torch 1.12.1 [CODE]. It is **non-parametric**: no diffusion network is loaded. Fixed noise and a DDIM-1000 linear schedule are combined with classifier-gradient guidance (`eps = eps_ori - classifier_scale*sqrt(1-abar)*grad`). The pixel-constraint clamps `eps - eps_ori` to `factor*budget_Xi*2/255`. Defaults: `timestep_respacing="ddim1000"`, `budget_Xi=8`, `image_size=224`, `batch_size=50`, `classifier_scale=1`, `eta=0` [CODE: `main_AdvAD.py`, `attacks/AdvAD.py`]. It uses 1000 classifier forward/backward passes per image, has no latent, and fits easily. Its transfer is low (Mob-V2 18.3% at T=1000) [PAPER Table 4, via earlier note].

**F. No public code found**: IDATA (arXiv 2608.08734, ACM MM 2026). Its peak-memory claim is 37.9 GB to 13.1 GB with the invertible module, settings SD v2.0, DDIM T=50, tau=20, 20 iterations, step 0.01 [PAPER, via earlier note]. The search returned only the paper — [arXiv](https://arxiv.org/pdf/2608.08734). TRAIL (arXiv 2505.16166) also has no repository link on arXiv or in search results — [arXiv](https://arxiv.org/abs/2505.16166v1). ScoreAdv has a repo (`6tonystark6/ScoreAdv`), but it contains guided_diffusion (ADM) and face-recognition code (`fr_model`, `get_lfw_image.py`) [CODE: clone listing]. It is not an SD-latent method, so I did not analyse it further.

### Inferences
- **Fit on 11 GB (RTX 2080 Ti, no bf16)** [INFERENCE]:
  - ACA and APA-SG: the UNet only runs under `no_grad`. SD-1.5 UNet in fp16 is about 1.7 GB of weights, the text encoder about 0.25 GB and the VAE about 0.17 GB. The only backward pass is VAE-decoder(64x64 latent to 512x512) + ResNet-50. That should fit comfortably in fp16, and probably in fp32 too. APA-SG's step-wise guidance does 10 extra decoder backwards per iteration, which costs time, not memory.
  - DiffAttack: 14 GB in fp32 at 224 on a 3090 [PAPER]. To fit in 11 GB, run the UNet in fp16 (roughly halves activations), wrap each UNet call in `torch.utils.checkpoint`, or both. Keeping the 4-stream CFG batch (original + adversarial, times uncond/cond) is required for the self-attention loss. One option is to precompute the original branch's attention maps once, since the original latent never changes, and drop it from the batch. That halves the activations, but it departs from the official code.
  - APA-GC: the official code checkpoints 10 UNet steps at 512 with batch 1 and no CFG. In fp16 this is probably within 11 GB, but I found no measurement.
- **Time on a 2080 Ti** is likely 1.5-2.5x the 3090/A100 figures [INFERENCE: the 2080 Ti has roughly half the fp16 tensor throughput of an A100]. Rough estimates: DiffAttack about 45-75 s/image, ACA about 3-5 min/image (null-text inversion dominates), APA about 4-8 min/image including the 200-step LoRA. For 1000 images, ACA/APA are multi-day jobs on one GPU.

### Gaps
- No measured peak memory for ACA, APA-SG or APA-GC; no seconds for APA (appendix not read).
- APA license unknown (no LICENSE file); Diff-PGD and AdvAD also have none.
- I did not diff `diff_latent_attack.py` against `diff_latent_attack-0.9.0.py`, so the exact behavioural differences between diffusers versions are unknown.

---

## Q2. Reported ASR and image quality: surrogate, targets, image set; overlap with the user's 9 models

### Takeaway
The only ResNet-50-surrogate numbers on **exactly the user's ViT/PiT/Visformer/Swin-T + VGG-16/MobileNet-V2/Inc-v3 set** are the TransferAttack maintainers' DiffAttack row: 51.3 / 51.3 / 47.1 / 30.7 / 44.3 / 44.5 / 47.1. APA-GC has the highest reported numbers (88.02 avg over 9 black-box targets, including MN-v2 97.6, Inc-v3 93.5, RN-152 98.4, ViT-B 75.6, Swin-B 63.8), but on the ACA protocol at 512, and unrestricted. All of these use the 1000-image ImageNet-compatible (NIPS'17) set.

### Cited Findings
- **APA Table 1 (ResNet-50 surrogate, ASR %, ImageNet-compatible 1000)** [FETCH] — [arXiv HTML](https://arxiv.org/html/2506.01511v1):

| Attack | MN-v2 | Inc-v3 | RN-50* | Dense-161 | RN-152 | EF-b7 | MobViT-s | ViT-B | Swin-B | PVT-v2 | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Clean | 12.1 | 4.8 | 7.0 | 6.3 | 5.6 | 8.7 | 7.8 | 8.9 | 3.5 | 3.6 | 6.83 |
| NCF | 71.2 | 33.6 | 91.4* | 48.5 | 60.5 | 32.4 | 52.6 | 36.8 | 19.8 | 21.7 | 41.90 |
| DiffPGD-MI | 75.2 | 60.6 | 96.8* | 75 | 78.9 | 55.3 | 67.5 | 30.3 | 26.5 | 48.5 | 57.53 |
| ACA | 69.3 | 61.6 | 88.3* | 61.9 | 61.7 | 60.3 | 62.6 | 52.9 | 51.9 | 53.2 | 59.49 |
| APA-SG | 89.0 | 83.4 | 99.6* | 89.6 | 90.1 | 77.3 | 76.7 | 58.5 | 45.7 | 67.6 | 75.32 |
| APA-GC | 97.6 | 93.5 | 99.7* | 97.6 | 98.4 | 91.1 | 90.9 | 75.6 | 63.8 | 83.7 | 88.02 |

  APA does not compare against DiffAttack. Its quality table (Table 3), LPIPS / SSIM / CLIP / NIMA-AVA / CNN-IQA: DiffPGD-MI 0.29 / 0.71 / 0.85 / 4.69 / 0.61; ACA 0.37 / 0.61 / 0.79 / 5.38 / 0.65; APA-SG 0.25 / 0.67 / 0.86 / 5.29 / 0.62; APA-GC 0.23 / 0.69 / 0.83 / 5.39 / 0.67; **APA-GC-P** (a perceptual-constrained variant) 0.09 / 0.82 / 0.91 / 5.22 / 0.63 at only 62.08 avg ASR. No FID or PSNR [FETCH].
- **TransferAttack README (ResNet-50 surrogate, the user's set; numbers from the maintainers' DiffAttack port, unrestricted; ImageNet-compatible 1000 PNGs at 224; torchvision V2 weights)**: RN-50* 92.3, VGG-16 51.3, MobileNet-V2 51.3, Inception-V3 47.1, ViT(-B/16) 30.7, PiT(-B) 44.3, Visformer(-S) 44.5, Swin(-T) 47.1. Defenses: AT 45.7, HGD 39.0, RS 39.7, NRP 59.2, DiffPure 34.3 [TABLE, via earlier note]. The README states the dataset is "an academic-standard ImageNet-compatible dataset comprising 1,000 PNG images". `utils.py` fixes 224x224 and lists the ViT models as `vit_base_patch16_224`, `pit_b_224`, `visformer_small`, `swin_tiny_patch4_window7_224` [CODE] — [repo](https://github.com/Trustworthy-AI-Group/TransferAttack). For comparison, the same table has L-inf 16/255 MI-FGSM at 57.9/53.4/37.4/14.5/22.5/26.2/28.1, BSR at 96.8/95.6/90.8/54.3/79.9/89.3/84.7, and OPS at 98.8/98.6/98.7/90.6/95.3/97.1/96.3 [TABLE, earlier note].
- **DiffAttack paper (ResNet-50 surrogate, 224)**: overlap with the user's set is Mob-v2, Inc-v3 and ViT-B (VGG-19 not VGG-16; Swin-B not Swin-T). As accuracy: Mob-v2 22.9, Inc-v3 31.0, ViT-B 48.8, i.e. ASR = 100-acc: 77.1 / 69.0 / 51.2. FID 62.6, LPIPS 0.137 [PAPER Table 1/10, earlier note] — [arXiv](https://arxiv.org/pdf/2305.08192). The paper numbers are much higher than the TransferAttack port (Mob-v2 77.1 vs 51.3; ViT-B 51.2 vs 30.7), consistent with the V1-vs-V2 weight warning and the "simplified" port [CODE warning text].
- **ACA paper (ResNet-50 surrogate)**: overlap is MN-v2 69.3, Inc-v3 61.6, RN-152 61.7, ViT-B 52.9, Swin-B 51.9 (avg 59.49), plus NIMA/HyperIQA/MUSIQ quality scores [PAPER, earlier note].
- **Diff-PGD**: its own paper reports mainly white-box and anti-purification results [PAPER, earlier note]. The only ResNet-50 transfer row I have is APA's re-run of the momentum variant "DiffPGD-MI" above, which APA describes as "first applies L_p-norm perturbations, then performs diffusion-based image translation", with no eps stated [FETCH].

### Inferences
- For the user's 9 models, the closest-protocol external reference is TransferAttack's DiffAttack row (7 of 9 models match; ResNet-152 is missing). APA/ACA overlap on 5 models: MN-v2, Inc-v3, RN-152, ViT-B (patch 16 in ACA/APA? see Gaps) and Swin (B, not T).
- APA's numbers are the strongest, but they come with a 512-resolution SD pipeline, unrestricted output with LPIPS 0.23, and the authors' own baseline runs. The gap to ACA (+28.5 avg) should be checked independently before relying on it.

### Gaps
- No third-party reproduction of APA was found.
- APA/ACA ViT-B patch size (16 or 32) is not given in what I read. TRAIL explicitly uses ViT-B-32.
- No PSNR is reported for DiffAttack, ACA or APA.

---

## Q3. How later papers re-ran these as baselines (ResNet-50, eps=16/255) and what they got

### Takeaway
No paper I found re-runs DiffAttack, ACA or APA **under an L-inf 16/255 constraint**. Every re-run (TransferAttack, IDATA, TRAIL, NatADiff, APA) keeps them unrestricted, and their numbers vary a lot with the harness (DiffAttack avg ASR with ResNet-50: 60.9 in IDATA's re-run vs 67.3 in TRAIL's vs 47.2 in NatADiff's vs about 45 on TransferAttack's targets). A budget-matched comparison with the user's eps=16/255 latent attack would therefore be new work.

### Cited Findings
- TransferAttack's DiffAttack "ignores epsilon, alpha, epoch, and decay" [CODE] — [repo](https://github.com/Trustworthy-AI-Group/TransferAttack). Its row (above) sits under the eps=16/255 headline note of the README, but it is unrestricted.
- IDATA re-ran (or copied) DiffAttack, ACA, DiffAdvMAP and VENOM with "official or default" settings on the DiffAttack protocol. The ResNet-50 averages were DiffAttack 60.9, ACA 60.5, DiffAdvMAP 60.9 and IDATA 62.7. The DiffAttack row equals 100 minus DiffAttack's own accuracies, so it was likely copied [PAPER, earlier note] — [arXiv](https://arxiv.org/pdf/2608.08734).
- TRAIL (ResNet-50, 299 input, ViT-B-32): DiffAttack 67.3, ACA 63.3, TRAIL 75.1 [PAPER, earlier note]. NatADiff (includes adversarially-trained targets and ViT-H): DiffAttack 47.2, ACA 52.9 [PAPER, earlier note].
- A search for a 16/255-bounded re-run of DiffAttack/ACA found none. The DiffAttack paper reports the L-inf size of its own perturbations instead of enforcing a budget [search, no confirming source] — [arXiv 2305.08192v2](https://arxiv.org/html/2305.08192v2).

### Inferences
- DiffAttack's ranking against pixel attacks flips with the harness. In its own paper it beats 10-step MI/DI/TI/PI-FGSM. In TransferAttack it is below MI-FGSM on CNN targets (VGG-16 51.3 vs 57.9) and above it on ViTs (ViT 30.7 vs 14.5; Swin 47.1 vs 28.1), and far below BSR/OPS everywhere.
- A fair protocol for the user would report each method twice: (a) official, unrestricted, as published; (b) the same output projected into the eps=16/255 ball (`clip(x + clip(x_adv - x, -eps, eps), 0, 1)`), with the budget also enforced in-loop through the user's tanh bound. Expect a large drop for (b), since DiffAttack/ACA/APA perturbations are semantic and not norm-limited [INFERENCE].

### Gaps
- No published eps-bounded numbers for any SD-latent method on ImageNet with a ResNet-50 surrogate.

---

## Q4. Minimal-change path into the LTA codebase (SD-1.5 VAE encode/decode, latent Adam loop, tanh L-inf bound, margin/CE, 9-model eval)

### Takeaway
The cheapest high-value additions are **ACA-style and APA-SG-style skip-gradient attacks**. They need only a UNet, text encoder, DDIM scheduler and inversion on top of the existing VAE, no attention hooks and no backprop through the UNet, so they fit 11 GB easily. **DiffAttack** needs Prompt-to-Prompt-style attention processors plus backprop through 5 UNet steps (fp16 + checkpointing to fit 11 GB). It also uses SD-2-base, so a faithful port means loading a different UNet/text encoder; an SD-1.5 port is a variant. Diff-PGD needs a separate pixel ADM checkpoint and is mostly independent of the VAE code.

### Cited Findings (code facts that drive the port)
- The user's loop (`src/vae/generate_adversarial_image.py`) encodes with the fp16 SD VAE (`AutoencoderKL.from_pretrained(cfg.VAE_MODEL, subfolder="vae", torch_dtype=torch.float16)`). It optimises z with `torch.optim.Adam`. Its optional in-loop budget is `clamp(x0 + eps*tanh((D(z)-D(z0))/eps), 0, 1)`, measured against the VAE reconstruction [CODE: local repo].
- DiffAttack's latent scale is `latents/0.18215` before `vae.decode`. ACA and APA use the same 0.18215 / `vae.config.scaling_factor`. APA's `image2latent` uses `latent_dist.mean` [CODE]. ACA's eps=0.1 and APA's eps=0.4 L-inf are in **scaled latent units at x_T** (noise space), not pixel units [CODE].
- DiffAttack's hooks replace `CrossAttention.forward` (old diffusers API) and capture `attn` probabilities. The newer-diffusers port came via PRs #15 / #28 [CODE + README].
- APA-GC uses `torch.utils.checkpoint.checkpoint(self.unet, ..., use_reentrant=False)` per step [CODE].

### Required new components per method
1. **Shared diffusion core** (needed by ACA, APA, DiffAttack): load `UNet2DConditionModel`, `CLIPTextModel` + tokenizer and `DDIMScheduler` from SD-1.5 (`runwayml/stable-diffusion-v1-5`, the same repo as the existing VAE, so no new VAE). Add a DDIM inversion function (APA's `ddim_inversion` is about 25 lines, deterministic, guidance 1) [CODE]. Add a `denoise(z_t, t_start, cond, guidance)` loop.
2. **ACA port**: null-text inversion (50 steps x up to 10 inner Adam steps on the uncond embedding, CFG 7.5). The BLIP-2 prompt can be swapped for the class name to save the BLIP-2 dependency, but that changes the method. Then the 10-step MI-sign update on x_T (alpha 0.04, eps 0.1, mu 1), with the gradient taken at the final z_0 through `vae_decode` + surrogate. The existing `margin`/`CE` objective and the 0.1·L2 fidelity term slot in. Replacing sign-MI with the user's Adam is a variant, not ACA [CODE].
3. **APA-SG port**: (a) per-image LoRA via `peft.LoraConfig(r=8, lora_alpha=8)`, 200 steps at lr 1e-4 with noise_offset 0.1. This is the expensive part, and skipping it gives an "APA w/o VCA" ablation. (b) The 50-step inversion and denoise with the step-wise guidance in the last 10 steps, diffusion augmentation (resize/pad of averaged x0-preds) and the trajectory MI-sign update with alpha 0.04, eps 0.4 [CODE].
4. **DiffAttack port**: a custom `AttnProcessor` that returns the attention probabilities. It must avoid `F.scaled_dot_product_attention`/xformers, because those never materialise the attention matrix. Add a controller that accumulates the self-attention MSE (adversarial vs original branch) and the label-token cross-attention maps at 7x7 (224 input), the uncond-embedding optimisation, and a 5-of-20-step differentiable denoise with CFG 2.5. Use AdamW lr 1e-2 for 30 iterations, loss weights 10 / 10000 / 100. The label-token indices come from tokenising the class name (`tokenizer.encode`, tokens 1..len-1) [CODE].
5. **Diff-PGD port**: load the ADM 256 uncond checkpoint with guided_diffusion (vendored in the repo) and run SDEdit at t=3 of 50 respaced steps. The user's images are 224, so resize to 256 or pad. Then 10 PGD-sign steps at 2/255 inside 16/255 [CODE].

### Pitfalls
- **SD version**: DiffAttack's official model is SD-2-base (OpenCLIP-H text encoder, 1024-d context; ACA's stored uncond embeddings are 77x768 for SD-1.4) [CODE]. Using SD-1.5 for DiffAttack is a deviation and should be labelled. I believe SD-1.x and SD-2.x share the same KL-f8 VAE architecture and scaling factor 0.18215, which would make the user's VAE code reusable for both, but I have not verified that the SD-2 weights match [INFERENCE].
- **Resolution**: DiffAttack runs SD natively at 224 (latent 28x28, attention 14x14/7x7). ACA and APA run at 512 and `F.interpolate` down to 224 for the classifier [CODE]. The user's 224 pipeline matches DiffAttack. For ACA/APA, either keep 512 (faithful; perturbation partly averaged out by downsampling) or run at 224 (cheaper, off-distribution for SD, worse inversion). Report which one you used. The 0.1/0.4 latent eps were tuned for 64x64 latents [INFERENCE].
- **fp16**: the user's VAE is fp16. For UNet backprop (DiffAttack, APA-GC), keep the optimised latent and the loss accumulation in fp32, cast the inputs to the fp16 UNet, and watch for vanishing gradients in the 10000-weighted variance term. APA computes inversion under `torch.autocast(dtype=float32)` [CODE]. DDIM inversion drifts more in fp16, so consider an fp32 UNet for inversion only [INFERENCE].
- **Weights V1 vs V2**: DiffAttack paper = torchvision V1; TransferAttack = V2 (it explicitly warns about this); APA/ACA ResNet-50 = `resnet50-0676ba61.pth` (probably V1; see Gaps) [CODE]. Match the surrogate weights to the user's harness and state them.
- **Budget**: none of DiffAttack, ACA or APA bound the pixel change. Enforcing eps=16/255 through the user's tanh wrapper on the decoded image changes the method. Also report the unrestricted runs and LPIPS/FID alongside, as the papers do [CODE + INFERENCE].
- **Diff-PGD output**: the released `x_adv_diff` is SDEdit(x+delta), not x+delta. Decide which one to evaluate; only `x_adv` is strictly inside 16/255 [CODE].
- **Labels**: Diff-PGD attacks the surrogate's predicted label. DiffAttack and APA use the ground-truth label (DiffAttack's label file is 1-indexed, with `-1` applied) [CODE].

### Gaps
- Not verified whether `resnet50-0676ba61.pth` is torchvision V1 or V2. I believe V1's file is `resnet50-0676ba61.pth` and V2's is `resnet50-11ad3fa6.pth`, which would make APA/ACA V1, but I have no source for this.
- No measured peak memory for an fp16 SD-1.5 DiffAttack port at 224 on 11 GB; it needs a quick empirical test.
