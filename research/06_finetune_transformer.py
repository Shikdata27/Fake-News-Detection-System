"""Experiment 6 (GPU): fine-tune a multilingual transformer with source-held-out evaluation.

Designed for free Colab / Kaggle GPUs (see notebooks/colab_finetune.md).  Mirrors experiment 3 so
numbers are directly comparable with the TF-IDF baselines: train on every dataset of the chosen
languages except the held-out one, test on the held-out one.

    python research/06_finetune_transformer.py --model google/muril-base-cased --lang hi,en \
        --holdout constraint_hi --epochs 3
    python research/06_finetune_transformer.py --smoke        # 1-minute CPU wiring check

Models worth comparing: google/muril-base-cased (Indian languages + transliteration),
xlm-roberta-base, intfloat/multilingual-e5-base (fine-tuned as a classifier).
Out: results/finetune_<model>_<holdout>.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from fakenews.config import DATA_PROC, RESULTS, SEED
from fakenews.eval.metrics import evaluate
from fakenews.eval.splits import cap, group_split, has_both, random_split

CONTENT_DATASETS = ["isot", "opensources", "claimreview", "xfact", "constraint_hi",
                    "banfakenews", "urdu_fake"]


def build_frames(langs: list[str], holdout: str, cap_n: int):
    corpus = pd.read_parquet(DATA_PROC / "corpus.parquet")
    corpus = corpus[corpus.lang.isin(langs) & corpus.dataset.isin(CONTENT_DATASETS)]
    held = corpus[corpus.dataset == holdout]
    if not has_both(held, 50):
        raise SystemExit(f"{holdout} has too few examples of one class for lang(s) {langs}")
    train = pd.concat([cap(g, cap_n) for n, g in corpus.groupby(["dataset", "lang"])
                       if n[0] != holdout and has_both(g, 50)])
    fit, val = group_split(train, test_size=0.1)
    test = random_split(cap(held, cap_n))[1]
    return fit, val, test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/muril-base-cased")
    ap.add_argument("--lang", default="hi,en")
    ap.add_argument("--holdout", default="constraint_hi")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--cap", type=int, default=6000, help="rows per dataset-language cell")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    if a.smoke:
        a.model, a.cap, a.epochs, a.max_len = "hf-internal-testing/tiny-random-bert", 64, 1, 32
        a.lang, a.holdout = "en", "isot"
    torch.manual_seed(SEED)
    langs = a.lang.split(",")
    fit, val, test = build_frames(langs, a.holdout, a.cap)
    print(f"train {len(fit)}  val {len(val)}  test({a.holdout}) {len(test)}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)

    class DS(Dataset):
        def __init__(self, df):
            self.t, self.y = df.text.tolist(), df.y_fake.tolist()

        def __len__(self):
            return len(self.t)

        def __getitem__(self, i):
            return self.t[i], self.y[i]

    def collate(b):
        enc = tok([x for x, _ in b], truncation=True, max_length=a.max_len, padding=True,
                  return_tensors="pt")
        enc["labels"] = torch.tensor([y for _, y in b])
        return enc

    def predict(df) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad():
            for batch in DataLoader(DS(df), batch_size=64, collate_fn=collate):
                batch = {k: v.to(dev) for k, v in batch.items() if k != "labels"}
                out.append(torch.softmax(model(**batch).logits.float(), -1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    loader = DataLoader(DS(fit), batch_size=a.batch, shuffle=True, collate_fn=collate)
    steps = int(len(loader) * a.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    step, t0 = 0, time.time()
    model.train()
    while step < steps:
        for batch in loader:
            batch = {k: v.to(dev) for k, v in batch.items()}
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad()
            model.train()
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
            if step >= steps:
                break

    res = dict(model=a.model, langs=langs, holdout=a.holdout, n_train=len(fit),
               val_publisher_held_out=evaluate(val.y_fake, predict(val)),
               test_held_out_dataset=evaluate(test.y_fake, predict(test)))
    print(json.dumps(res, indent=1))
    if not a.smoke:
        out = RESULTS / f"finetune_{a.model.replace('/', '_')}_{a.holdout}.json"
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
