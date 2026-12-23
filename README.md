# Vision-Language Model and CLIP Fine-Tuning

Generates image-question-answer data from scene metadata, trains a small CLIP model from
scratch, and LoRA fine-tunes an open vision-language model (SmolVLM) on the generated QA.

```
vqa/scenes.py      random scenes of colored shapes -> rendered image, caption, 10 QA types
vqa/clip.py        CNN image encoder + Transformer text encoder, symmetric InfoNCE loss
train_clip.py      train CLIP; report image->text recall@1 and a hard multiple-choice test
finetune_vlm.py    LoRA fine-tune SmolVLM-256M; accuracy per question type before/after
```

```bash
pip install -r requirements.txt
python train_clip.py --train 20000 --epochs 10
python finetune_vlm.py --train 3000 --epochs 1
python -m pytest -q
```

The multiple-choice test pairs each image with its true caption and a copy where one object's
color is changed, so the model cannot pass by counting objects alone.

> This code is an independent implementation written for this portfolio. It is separate from my graded course submission: it uses its own synthetic or public data and its own design, and contains no course starter code, datasets or handouts.

## Background: the coursework version

I first built this as graded coursework in the UT Austin M.S. in Artificial Intelligence. Results in this section come from that version; its code stays private as the course requires.

Fine-tuned a small multimodal LLM to answer questions about SuperTuxKart racing frames, using
training data generated automatically from the game's structured scene metadata instead of
hand labels, and trained a CLIP-style model for image-text matching.

### What I built

- **Synthetic data pipeline**: turns per-frame metadata (karts, positions, track) into grounded
  question-answer pairs and captions across **10 question types**: ego kart, kart count, track
  name, left/right, front/behind, relative position and counts in each direction. Labels are
  correct by construction, so there is no label noise.
- **VLM fine-tuning**: LoRA fine-tuning of **SmolVLM-256M** for visual question answering, with
  resumable training.
- **CLIP model**: a contrastive image-text model trained on the generated captions and used for
  multiple-choice answering.

### Tech

PyTorch, Hugging Face Transformers, PEFT/LoRA, SmolVLM, contrastive learning.

## License

MIT, see `LICENSE`.
