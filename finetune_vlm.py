"""LoRA fine-tune a small open vision-language model on the generated QA, and evaluate per question type.

    python finetune_vlm.py --model HuggingFaceTB/SmolVLM-256M-Instruct --train 3000 --epochs 1
"""
import argparse
from collections import defaultdict

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForVision2Seq, AutoProcessor

from vqa.scenes import make_dataset

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def chat(processor, question, answer=None):
    msgs = [{"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": question + " Answer with one word or number."}]}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return processor.apply_chat_template(msgs, add_generation_prompt=answer is None)


def flatten(n, seed):
    return [(d["image"], t, q, ans) for d in make_dataset(n, seed) for t, q, ans in d["qa"]]


def train(model, processor, data, epochs, bs=8, lr=1e-4):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(data)).tolist()
        for s in range(0, len(data), bs):
            batch = [data[i] for i in perm[s : s + bs]]
            texts = [chat(processor, q, a) for _, _, q, a in batch]
            prompts = [chat(processor, q) for _, _, q, _ in batch]
            enc = processor(text=texts, images=[[img] for img, *_ in batch], return_tensors="pt", padding=True).to(DEV)
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            for k, p in enumerate(prompts):  # mask the prompt (incl. image tokens): loss on the answer only
                n_prompt = len(processor(text=[p], images=[[batch[k][0]]], return_tensors="pt")["input_ids"][0])
                start = (enc["attention_mask"][k] == 1).nonzero()[0].item()
                labels[k, start : start + n_prompt] = -100
            loss = model(**enc, labels=labels).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (s // bs) % 50 == 0:
                print(f"epoch {ep} step {s // bs} loss {loss.item():.4f}")


@torch.no_grad()
def evaluate(model, processor, data):
    model.eval()
    hits, totals = defaultdict(int), defaultdict(int)
    for img, qtype, q, ans in data:
        enc = processor(text=[chat(processor, q)], images=[[img]], return_tensors="pt").to(DEV)
        out = model.generate(**enc, max_new_tokens=6, do_sample=False)
        pred = processor.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        hits[qtype] += pred.strip().lower().rstrip(".") == ans
        totals[qtype] += 1
    for t in sorted(totals):
        print(f"{t:<16} {hits[t] / totals[t]:.3f} ({totals[t]})")
    print(f"{'overall':<16} {sum(hits.values()) / sum(totals.values()):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolVLM-256M-Instruct")
    ap.add_argument("--train", type=int, default=3000, help="number of scenes (each gives ~10 questions)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--out", default="vlm_lora")
    a = ap.parse_args()
    processor = AutoProcessor.from_pretrained(a.model)
    processor.tokenizer.padding_side = "right"
    model = AutoModelForVision2Seq.from_pretrained(a.model, torch_dtype=torch.float32).to(DEV)
    test = flatten(100, seed=123)
    print("before fine-tuning:")
    evaluate(model, processor, test)
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    train(model, processor, flatten(a.train, seed=0), a.epochs)
    model.save_pretrained(a.out)
    print("after fine-tuning:")
    evaluate(model, processor, test)


if __name__ == "__main__":
    main()
