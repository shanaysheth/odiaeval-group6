# =============================================================================
# OdiaEval / Group 6 — Native Odia training (v2): shared code
# -----------------------------------------------------------------------------
# Used by nv2_1_cv.py, nv2_2_final.py, nv2_3_test.py.
#
# PRE-REGISTERED DECISIONS (fixed before any result was seen):
#   * Model: ai4bharat/IndicBERTv2-MLM-only, downloaded fresh from the Hub.
#     No earlier checkpoint, no benchmark (IndicAlign / MT) data.
#   * Training data: native_train.jsonl only. The test file is opened by
#     nv2_3_test.py alone, once, after training.
#   * Primary metric: binary macro-F1, HATE = {hateful};
#     NON_HATE = {offensive, neither}  (same mapping as our earlier native eval).
#     Secondary: binary macro-F1 with HATE = {hateful, offensive}; 3-class macro-F1.
#   * Selected by 5-fold stratified CV on the training file:
#       label scheme {3class, binary} x LR {2e-5, 3e-5} x epochs 1..10
#   * Fixed: batch 32, AdamW wd 0.01, linear schedule over 10 epochs with 10%
#     warmup (training stops at the selected epoch), grad clip 1.0, fp16 autocast,
#     class-weighted CE with weights sqrt(N / (K * count_c)), argmax decisions
#     (no threshold tuning anywhere).
#   * Final system: 3 seeds (42, 43, 44) trained on all 1,590 rows; primary
#     result = ensemble (mean of softmax probabilities); per-seed mean +/- sd
#     also reported.
# =============================================================================

import json, math, os, random, shutil, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "native_v2"
TRAIN_FILE = DATA / "native_train.jsonl"
TEST_FILE = DATA / "native_test.jsonl"          # opened ONLY by nv2_3_test.py
ART = ROOT / "artifacts" / "native_v2"
CKPT = ROOT / "checkpoints" / "native_v2"
ART.mkdir(parents=True, exist_ok=True)

MODEL = os.environ.get("NV2_MODEL", "ai4bharat/IndicBERTv2-MLM-only")
TEXT_COL, LABEL_COL = "text", "label"

LABELS3 = ["neither", "offensive", "hateful"]
SCHEMES = {"3class": LABELS3, "binary": ["non_hate", "hateful"]}

FIXED = {
    "batch_size": 32,
    "eval_batch_size": 128,
    "weight_decay": 0.01,
    "warmup_frac": 0.10,
    "max_grad_norm": 1.0,
    "schedule_epochs": 10,
    "class_weight": "sqrt(N/(K*count))",
    "fp16_autocast": True,
    "decision": "argmax (no threshold tuning)",
}
GRID = [("3class", 2e-5), ("3class", 3e-5), ("binary", 2e-5), ("binary", 3e-5)]
N_FOLDS, CV_SEED = 5, 42
FINAL_SEEDS = [42, 43, 44]
N_BOOT = 2000

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def banner(m):
    print("\n" + "=" * 72)
    print(m)
    print("=" * 72, flush=True)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_train():
    df = pd.read_json(TRAIN_FILE, lines=True)
    df[TEXT_COL] = df[TEXT_COL].astype(str)
    assert set(df[LABEL_COL]) <= set(LABELS3), set(df[LABEL_COL])
    assert df["id"].is_unique
    return df.reset_index(drop=True)


def encode(raw, scheme):
    raw = list(raw)
    if scheme == "3class":
        return np.array([LABELS3.index(x) for x in raw])
    return np.array([1 if x == "hateful" else 0 for x in raw])


def label_dist(raw):
    vc = pd.Series(list(raw)).value_counts()
    return {k: int(vc.get(k, 0)) for k in LABELS3}


def class_weights(y, k):
    counts = np.bincount(y, minlength=k).astype(float)
    return np.sqrt(len(y) / (k * counts))


def choose_max_len(tok, texts):
    lens = np.array([len(tok(t, truncation=False)["input_ids"]) for t in texts])
    p99 = float(np.percentile(lens, 99))
    max_len = int(min(256, max(64, math.ceil(p99 / 32) * 32)))
    stats = {"median": float(np.median(lens)), "p90": float(np.percentile(lens, 90)),
             "p99": p99, "max": int(lens.max()), "chosen_max_len": max_len,
             "truncated_frac": float((lens > max_len).mean())}
    return max_len, stats


# --- prediction -> decisions -------------------------------------------------
def decisions(probs, scheme):
    """argmax -> raw label names. Binary scheme's NON_HATE is rendered 'neither'."""
    a = probs.argmax(1)
    if scheme == "3class":
        return np.array([LABELS3[i] for i in a])
    return np.array(["hateful" if i == 1 else "neither" for i in a])


def bin_metrics(y, p):
    y = np.asarray(y).astype(int); p = np.asarray(p).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=[1], zero_division=0)
    return {"n": int(len(y)), "n_pos": int(y.sum()), "pred_pos": int(p.sum()),
            "accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)),
            "hate_precision": float(pr[0]), "hate_recall": float(rc[0]), "hate_f1": float(f1[0]),
            "confusion": confusion_matrix(y, p, labels=[0, 1]).tolist()}


def score(gold_raw, probs, scheme):
    gold = np.asarray(list(gold_raw)); pred = decisions(probs, scheme)
    out = {
        "primary": bin_metrics(gold == "hateful", pred == "hateful"),
        "sensitivity": bin_metrics(np.isin(gold, ["hateful", "offensive"]),
                                   np.isin(pred, ["hateful", "offensive"])),
    }
    if scheme == "3class":
        out["three_class_macro_f1"] = float(f1_score(gold, pred, labels=LABELS3,
                                                     average="macro", zero_division=0))
    return out


# --- training ----------------------------------------------------------------
def make_loader(tok, texts, labels, bs, max_len, shuffle, seed=0):
    items = list(zip(texts, labels))

    def collate(batch):
        t, l = zip(*batch)
        enc = tok(list(t), padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt")
        enc["labels"] = torch.tensor(l, dtype=torch.long)
        return enc

    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(items, batch_size=bs, shuffle=shuffle, collate_fn=collate,
                      generator=g if shuffle else None)


@torch.no_grad()
def predict(model, tok, texts, max_len):
    model.eval()
    dl = make_loader(tok, texts, [0] * len(texts), FIXED["eval_batch_size"], max_len, False)
    out = []
    for b in dl:
        b.pop("labels")
        b = {k: v.to(DEV) for k, v in b.items()}
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
            logits = model(**b).logits
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def train_model(tok, texts, y, scheme, lr, seed, max_len, stop_epoch,
                eval_texts=None, on_epoch=None, log_prefix=""):
    """Linear schedule spans FIXED['schedule_epochs']; training stops after
    stop_epoch. CV and final training therefore see the identical LR curve."""
    from transformers import (AutoModelForSequenceClassification,
                              get_linear_schedule_with_warmup)
    seed_all(seed)
    k = len(SCHEMES[scheme])
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=k, dtype=torch.float32).to(DEV)

    dl = make_loader(tok, list(texts), list(y), FIXED["batch_size"], max_len, True, seed)
    nd = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(x in n for x in nd)],
         "weight_decay": FIXED["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if any(x in n for x in nd)],
         "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=lr)
    total = len(dl) * FIXED["schedule_epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(total * FIXED["warmup_frac"]), total)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda"))
    w = torch.tensor(class_weights(np.asarray(y), k), dtype=torch.float32, device=DEV)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)

    for ep in range(1, stop_epoch + 1):
        model.train(); run, nb = 0.0, 0
        for b in dl:
            labels = b.pop("labels").to(DEV)
            b = {kk: v.to(DEV) for kk, v in b.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                logits = model(**b).logits
            loss = loss_fn(logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), FIXED["max_grad_norm"])
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item(); nb += 1
        msg = f"{log_prefix} epoch {ep:2d}  train loss {run / max(nb, 1):.4f}"
        if eval_texts is not None and on_epoch is not None:
            msg += "  " + on_epoch(ep, predict(model, tok, eval_texts, max_len))
        print(msg, flush=True)
    return model


def dump(obj, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, path)
