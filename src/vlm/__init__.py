"""LTA latent attack on CLIP-style vision-language models.

models.py    registry of surrogates / targets (open_clip + FG-CLIP), ZeroShotHead, RetrievalHead
text.py      cached zero-shot class embeddings and caption embeddings
data.py      ImageNet eval set and the Flickr30k / COCO retrieval test sets
main.py      attack driver (python -m vlm.main)
evaluate.py  zero-shot ASR and TR/IR recall on target models (python -m vlm.evaluate)
"""
