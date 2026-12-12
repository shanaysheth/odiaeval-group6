# =============================================================================
# OdiaEval / Group 6 — Task 3 REDO: Native Odia training with the Task 1 recipe
# -----------------------------------------------------------------------------
# Professor's instruction (06 Dec 2026): redo Task 3 with the SAME training
# settings as Task 1 — preprocessing, LR, batch size, epochs, max sequence
# length, seed, optimizer and checkpoint-selection metric. Only the training
# data changes. Validation comes only from the Native Odia training pool; the
# supplied test set stays unchanged and is used once, at the end.
#
# Task 1 recipe (from finetune_5ep.py / train_results.json, 90.02 MT macro-F1):
#   model ai4bharat/IndicBERTv2-MLM-only (fresh from the Hub), binary
#   NON_HATE/HATE head, max_length 256, batch 32, LR 2e-5, 5 epochs, AdamW
#   (wd 0.01, no decay on bias/LayerNorm), linear schedule with 10% warmup,
#   grad clip 1.0, fp16 autocast, plain cross-entropy, seed 42, validation
#   macro-F1 checked twice per epoch, best checkpoint kept, argmax decisions.
# Task 1 preprocessing: text = NFC + strip; dedup on normalised text
#   (NFC, lowercase, punctuation removed, whitespace collapsed), keeping the
#   lowest id per group.
#
# Native-data specifics (decided before any result was seen):
#   * Labels: HATE = hateful; NON_HATE = offensive + neither (the binary task
#     Task 1 trained on; same primary mapping as our earlier native eval).
#   * Validation: 1/9 of the deduplicated train pool (Task 1's 80:10
#     train:validation ratio), stratified on the 3-way label, seed 42.
#     Task 1's hash split would leave only 3 hateful rows in validation; it
#     was designed for a 50/50 balanced dataset where stratification is moot.
#   * Test file: read only after training, never deduplicated or filtered.
# =============================================================================

import hashlib, json, re, sys, time, unicodedata, random
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
import os

ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = ROOT / "data" / "native_v2" / "native_train.jsonl"
TEST_FILE = ROOT / "data" / "native_v2" / "native_test.jsonl"
RUN_SEED = int(os.environ.get("NV3_SEED", "42"))   # training seed; split stays seed 42
ART = ROOT / "artifacts" / ("native_v3" if RUN_SEED == 42 else f"native_v3_seed{RUN_SEED}"); ART.mkdir(parents=True, exist_ok=True)
CKPT = ROOT / "checkpoints" / ("native_v3" if RUN_SEED == 42 else f"native_v3_seed{RUN_SEED}") / "best"
OUT = ART / "results.json"
if OUT.exists() and "--force" not in sys.argv:
    sys.exit(f"{OUT} exists — this run has already read the test set. Not re-running.")

TRAIN = {   # identical to Task 1 (finetune_5ep.py)
    "model": os.environ.get("NV3_MODEL", "ai4bharat/IndicBERTv2-MLM-only"),
    "max_length": 256, "batch_size": 32, "eval_batch_size": 128, "lr": 2e-5,
    "epochs": 5, "warmup_frac": 0.10, "weight_decay": 0.01, "max_grad_norm": 1.0,
    "evals_per_epoch": 2, "seed": RUN_SEED,
}
VAL_FRAC = 1 / 9
SEED = TRAIN["seed"]
TASK1_MT_MACRO_F1 = 0.9002          # Task 1, held-out MT test
BENCH_MODEL_NATIVE_MACRO_F1 = 0.5122  # Task 1 model evaluated on native test
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def banner(m):
    print("\n" + "=" * 72); print(m); print("=" * 72, flush=True)


# --- Task 1 preprocessing ----------------------------------------------------
def norm_text(s):
    return unicodedata.normalize("NFC", s).strip()

_ws, _punct = re.compile(r"\s+"), re.compile(r"[^\w\s]", re.UNICODE)

def dedup_key(s):
    s = unicodedata.normalize("NFC", s).lower()
    s = _punct.sub("", s); s = _ws.sub(" ", s).strip()
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def dist(df):
    return {k: int((df.label_raw == k).sum()) for k in ("neither", "offensive", "hateful")}


banner(f"TASK 3 REDO — Task 1 recipe on Native Odia   device {dev}"
       f"{' ' + torch.cuda.get_device_name(0) if dev == 'cuda' else ''}")

pool = pd.read_json(TRAIN_FILE, lines=True)
pool["label_raw"] = pool["label"]
pool["text"] = pool["text"].astype(str).map(norm_text)
pool["dedup_group"] = pool["text"].map(dedup_key)
n_in = len(pool)
pool = pool.sort_values("id").drop_duplicates("dedup_group", keep="first").reset_index(drop=True)
print(f"  train pool {n_in:,} -> {len(pool):,} after Task 1 dedup (removed {n_in - len(pool)})")
pool["y"] = (pool.label_raw == "hateful").astype(int)

tr, va = train_test_split(pool, test_size=VAL_FRAC, stratify=pool.label_raw, random_state=42)
tr, va = tr.reset_index(drop=True), va.reset_index(drop=True)
assert not set(tr.dedup_group) & set(va.dedup_group)
for name, d in (("train", tr), ("validation", va)):
    print(f"  {name:10s} {len(d):5,}  {dist(d)}   -> HATE {int(d.y.sum())} / NON_HATE {int((d.y == 0).sum())}")
pd.concat([tr.assign(split="train"), va.assign(split="validation")])[["id", "split", "label_raw"]] \
  .to_csv(ART / "split_membership.csv", index=False)

# --- model / data ------------------------------------------------------------
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)
tok = AutoTokenizer.from_pretrained(TRAIN["model"])


def loader(texts, labels, bs, shuffle):
    items = list(zip(texts, labels))
    def collate(b):
        t, l = zip(*b)
        enc = tok(list(t), padding=True, truncation=True, max_length=TRAIN["max_length"],
                  return_tensors="pt")
        enc["labels"] = torch.tensor(l, dtype=torch.long); return enc
    g = torch.Generator(); g.manual_seed(SEED)
    return DataLoader(items, batch_size=bs, shuffle=shuffle, collate_fn=collate,
                      generator=g if shuffle else None)


dl_tr = loader(tr.text.tolist(), tr.y.tolist(), TRAIN["batch_size"], True)
dl_va = loader(va.text.tolist(), va.y.tolist(), TRAIN["eval_batch_size"], False)

model = AutoModelForSequenceClassification.from_pretrained(
    TRAIN["model"], num_labels=2, id2label={0: "NON_HATE", 1: "HATE"},
    label2id={"NON_HATE": 0, "HATE": 1}, dtype=torch.float32).to(dev)
nd = ("bias", "LayerNorm.weight")
opt = torch.optim.AdamW([
    {"params": [p for n, p in model.named_parameters() if not any(k in n for k in nd)],
     "weight_decay": TRAIN["weight_decay"]},
    {"params": [p for n, p in model.named_parameters() if any(k in n for k in nd)],
     "weight_decay": 0.0}], lr=TRAIN["lr"])
total = len(dl_tr) * TRAIN["epochs"]
sched = get_linear_schedule_with_warmup(opt, int(total * TRAIN["warmup_frac"]), total)
scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))


def bin_metrics(y, p):
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=[1], zero_division=0)
    return {"n": int(len(y)), "n_hate": int(y.sum()), "pred_hate": int(p.sum()),
            "accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)),
            "hate_precision": float(pr[0]), "hate_recall": float(rc[0]), "hate_f1": float(f1[0]),
            "confusion": confusion_matrix(y, p, labels=[0, 1]).tolist()}


@torch.no_grad()
def predict(dl):
    model.eval(); P = []
    for b in dl:
        b.pop("labels"); b = {k: v.to(dev) for k, v in b.items()}
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            logits = model(**b).logits
        P.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(P)


# --- train (Task 1 loop) -----------------------------------------------------
eval_every = max(1, len(dl_tr) // TRAIN["evals_per_epoch"])
best, history, step, t0 = {"macro_f1": -1.0}, [], 0, time.time()
print(f"\n  {len(dl_tr)} steps/epoch x {TRAIN['epochs']} = {total} steps, validation every {eval_every}")
for ep in range(TRAIN["epochs"]):
    model.train(); run, nb = 0.0, 0
    for b in dl_tr:
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            loss = model(**b).loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN["max_grad_norm"])
        scaler.step(opt); scaler.update(); sched.step()
        run += loss.item(); nb += 1; step += 1
        if step % eval_every == 0 or step == total:
            m = bin_metrics(va.y, predict(dl_va) >= 0.5)
            history.append({"step": step, "epoch": ep + 1, "train_loss": run / nb,
                            **{k: v for k, v in m.items() if k != "confusion"}})
            flag = ""
            if m["macro_f1"] > best["macro_f1"]:
                best = {"macro_f1": m["macro_f1"], "step": step, "epoch": ep + 1}
                model.save_pretrained(CKPT); tok.save_pretrained(CKPT); flag = "  <-- best, saved"
            print(f"  ep{ep + 1} step {step:4d}  loss {run / nb:.4f}  VAL macroF1 {m['macro_f1'] * 100:5.2f}"
                  f"  predHATE {m['pred_hate']}/{m['n_hate']}{flag}", flush=True)
            model.train()
print(f"\n  trained in {(time.time() - t0) / 60:.1f} min; best val macro-F1 "
      f"{best['macro_f1'] * 100:.2f} at step {best['step']} (epoch {best['epoch']})")

# --- TEST: read once, unchanged ----------------------------------------------
banner("TEST — supplied Native Odia test set (unchanged), read once")
te = pd.read_json(TEST_FILE, lines=True)
assert not set(te["id"]) & set(pool["id"]), "train/test id overlap"
model = AutoModelForSequenceClassification.from_pretrained(CKPT, dtype=torch.float32).to(dev)
te_texts = te["text"].astype(str).map(norm_text).tolist()   # same text normalisation as training
p_hate = predict(loader(te_texts, [0] * len(te), TRAIN["eval_batch_size"], False))
pred = (p_hate >= 0.5).astype(int)
gold = te["label"].values
prim = bin_metrics(gold == "hateful", pred)
sens = bin_metrics(np.isin(gold, ["hateful", "offensive"]), pred)

rng, bp = np.random.RandomState(42), []
yp = (gold == "hateful").astype(int)
for _ in range(2000):
    i = rng.randint(0, len(te), len(te)); bp.append(bin_metrics(yp[i], pred[i])["macro_f1"])
prim["macro_f1_ci95"] = [float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))]
maj = bin_metrics(yp, np.zeros_like(yp))

te_dist = {k: int(v) for k, v in pd.Series(gold).value_counts().items()}
print(f"  test rows {len(te):,}  {te_dist}")
print(f"  macro-F1 (HATE = hateful)          {prim['macro_f1'] * 100:6.2f}   95% CI "
      f"[{prim['macro_f1_ci95'][0] * 100:.1f}, {prim['macro_f1_ci95'][1] * 100:.1f}]")
print(f"     accuracy {prim['accuracy'] * 100:.2f}  hate P/R/F1 {prim['hate_precision'] * 100:.1f}/"
      f"{prim['hate_recall'] * 100:.1f}/{prim['hate_f1'] * 100:.1f}  predicted HATE {prim['pred_hate']} "
      f"(gold {prim['n_hate']})  confusion {prim['confusion']}")
print(f"  macro-F1 (HATE = hateful+offensive) {sens['macro_f1'] * 100:6.2f}   confusion {sens['confusion']}")
print(f"  majority baseline (all NON_HATE)    {maj['macro_f1'] * 100:6.2f}")
print(f"\n  Task 1 (MT train, MT test)              {TASK1_MT_MACRO_F1 * 100:6.2f}")
print(f"  Task 1 model on native test             {BENCH_MODEL_NATIVE_MACRO_F1 * 100:6.2f}")
print(f"  Task 3 redo (native train, native test) {prim['macro_f1'] * 100:6.2f}")

json.dump({"task": "Task 3 redo: Native Odia training with Task 1 settings", "group": 6,
           "settings": {**TRAIN, "preprocessing": "NFC+strip; Task 1 dedup on train pool",
                        "labels": "HATE = hateful; NON_HATE = offensive + neither",
                        "loss": "cross-entropy (unweighted, as Task 1)",
                        "selection": "best validation macro-F1, checked twice per epoch",
                        "decision": "argmax", "validation": "stratified 1/9 of deduplicated train pool, seed 42"},
           "counts": {"train_file": n_in, "after_dedup": len(pool),
                      "train": {"n": len(tr), **dist(tr)}, "validation": {"n": len(va), **dist(va)},
                      "test": {"n": len(te), **{k: int((gold == k).sum()) for k in ('neither', 'offensive', 'hateful')}}},
           "best_val": best, "history": history,
           "test_primary": prim, "test_hateful_or_offensive": sens, "majority_baseline": maj,
           "reference": {"task1_mt_macro_f1": TASK1_MT_MACRO_F1,
                         "task1_model_on_native_macro_f1": BENCH_MODEL_NATIVE_MACRO_F1}},
          open(OUT, "w"), indent=2)
pd.DataFrame({"id": te["id"], "label": gold, "p_hate": p_hate, "pred": pred}) \
  .to_parquet(ART / "test_predictions.parquet", index=False)
banner(f"SAVED {OUT}")
