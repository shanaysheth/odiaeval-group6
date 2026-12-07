# =============================================================================
# OdiaEval / Group 6 — Task 3 + augmentation of the hateful class
# -----------------------------------------------------------------------------
# Professor (07 Dec 2026): "The hate examples are very less. If you have time,
# try augmentation in order to increase the hate examples."
#
# Everything from the Task 1 recipe is unchanged (preprocessing, LR 2e-5, batch
# 32, 5 epochs, max_length 256, seed 42, AdamW, unweighted cross-entropy,
# validation-macro-F1 checkpoint selection). ONLY the training data changes:
# extra copies of the hateful TRAINING rows are added.
#
# Usage:
#   python nv4_augment.py cv      # 5-fold CV on the train pool, picks the arm
#   python nv4_augment.py final   # trains the chosen arm, reads test ONCE
#
# PRE-REGISTERED (fixed before any result):
#   * Arms: none | oversample | noise | both.  Target: hateful = 20% of the
#     augmented training set (hateful copies added until HATE / total = 0.20).
#       oversample : exact duplicates of hateful rows
#       noise      : copies with ~10% of words dropped, ~15% of romanized words
#                    with one letter deleted/doubled, one adjacent word swap
#       both       : half the extra copies exact, half noisy
#   * Augmentation touches the TRAINING rows of a split only; validation rows
#     (and the test file) are never augmented and never contribute copies.
#   * Arm choice: highest mean CV macro-F1 (HATE = hateful) measured at the LAST
#     training step of each fold (no checkpoint selection, so the comparison is
#     not inflated). Ties go to the earlier arm in the order above.
#   * Final: same 1/9 stratified validation split as the Task 3 redo (seed 42),
#     checkpoint selected on validation macro-F1 as in Task 1, test read once.
#   * No hand-written or generated hateful text: copies are mechanical edits of
#     real training comments.
# =============================================================================

import hashlib, json, math, os, random, re, sys, time, unicodedata
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = ROOT / "data" / "native_v2" / "native_train.jsonl"
TEST_FILE = ROOT / "data" / "native_v2" / "native_test.jsonl"
ART = ROOT / "artifacts" / "native_v4"; ART.mkdir(parents=True, exist_ok=True)
CKPT = ROOT / "checkpoints" / "native_v4" / "best"
PARTIAL, CV_OUT, FINAL_OUT = ART / "cv_partial.json", ART / "cv_results.json", ART / "final_results.json"

TRAIN = {   # identical to Task 1 / Task 3 redo
    "model": os.environ.get("NV4_MODEL", "ai4bharat/IndicBERTv2-MLM-only"),
    "max_length": 256, "batch_size": 32, "eval_batch_size": 128, "lr": 2e-5,
    "epochs": 5, "warmup_frac": 0.10, "weight_decay": 0.01, "max_grad_norm": 1.0,
    "evals_per_epoch": 2, "seed": 42,
}
ARMS = ["none", "oversample", "noise", "both"]
TARGET_FRAC, N_FOLDS, VAL_FRAC = 0.20, 5, 1 / 9
SEED = TRAIN["seed"]
dev = "cuda" if torch.cuda.is_available() else "cpu"


def banner(m):
    print("\n" + "=" * 72); print(m); print("=" * 72, flush=True)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def dump(obj, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, path)


# --- Task 1 preprocessing ----------------------------------------------------
_ws, _punct = re.compile(r"\s+"), re.compile(r"[^\w\s]", re.UNICODE)

def norm_text(s):
    return unicodedata.normalize("NFC", s).strip()

def dedup_key(s):
    s = unicodedata.normalize("NFC", s).lower(); s = _punct.sub("", s); s = _ws.sub(" ", s).strip()
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def load_pool():
    pool = pd.read_json(TRAIN_FILE, lines=True)
    pool["label_raw"] = pool["label"]
    pool["text"] = pool["text"].astype(str).map(norm_text)
    pool["dedup_group"] = pool["text"].map(dedup_key)
    pool = pool.sort_values("id").drop_duplicates("dedup_group", keep="first").reset_index(drop=True)
    pool["y"] = (pool.label_raw == "hateful").astype(int)
    return pool


def dist(df):
    return {k: int((df.label_raw == k).sum()) for k in ("neither", "offensive", "hateful")}


# --- augmentation (training rows only) ----------------------------------------
def noisy(text, rng):
    toks = text.split()
    if len(toks) < 2:
        return text
    for _ in range(30):
        out = []
        for t in toks:
            if rng.random() < 0.10 and len(toks) > 3:
                continue                                          # drop word
            if t.isascii() and t.isalpha() and len(t) > 3 and rng.random() < 0.15:
                k = rng.randrange(1, len(t))                       # romanized: delete/double a letter
                t = t[:k] + t[k + 1:] if rng.random() < 0.5 else t[:k] + t[k] + t[k:]
            out.append(t)
        if len(out) >= 2 and rng.random() < 0.5:
            i = rng.randrange(len(out) - 1); out[i], out[i + 1] = out[i + 1], out[i]
        new = " ".join(out)
        if new and new != text and len(out) >= max(2, int(0.6 * len(toks))):
            return new
    return text


def augment(tr, arm, seed=SEED):
    """tr: training rows only. Returns (texts, labels, stats)."""
    texts, ys = tr.text.tolist(), tr.y.tolist()
    st = {"arm": arm, "n_in": len(tr), "hate_in": int(tr.y.sum())}
    if arm != "none":
        hate = tr[tr.y == 1].text.tolist()
        n_non = int((tr.y == 0).sum())
        target = math.ceil(TARGET_FRAC / (1 - TARGET_FRAC) * n_non)
        extra = max(0, target - len(hate))
        rng = random.Random(seed)
        order = hate[:]; rng.shuffle(order)
        made, exact_fallback, seen = [], 0, set(hate)
        for i in range(extra):
            src = order[i % len(order)]
            exact = arm == "oversample" or (arm == "both" and i % 2 == 0)
            new = src if exact else noisy(src, rng)
            if not exact and new == src:
                exact_fallback += 1
            made.append(new); seen.add(new)
        texts += made; ys += [1] * len(made)
        st.update(extra=extra, exact_fallback=exact_fallback,
                  unique_hate_texts=len(seen))
    st.update(n_out=len(texts), hate_out=int(sum(ys)), hate_frac=float(np.mean(ys)))
    return texts, ys, st


# --- model / training (Task 1 loop) --------------------------------------------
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


def bin_metrics(y, p):
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=[1], zero_division=0)
    return {"n": int(len(y)), "n_hate": int(y.sum()), "pred_hate": int(p.sum()),
            "accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)),
            "hate_precision": float(pr[0]), "hate_recall": float(rc[0]), "hate_f1": float(f1[0]),
            "confusion": confusion_matrix(y, p, labels=[0, 1]).tolist()}


@torch.no_grad()
def predict(model, dl):
    model.eval(); P = []
    for b in dl:
        b.pop("labels"); b = {k: v.to(dev) for k, v in b.items()}
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            logits = model(**b).logits
        P.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(P)


def train_run(tr_texts, tr_y, va_texts, va_y, save_dir=None, tag=""):
    seed_all(SEED)
    dl_tr = loader(tr_texts, tr_y, TRAIN["batch_size"], True)
    dl_va = loader(va_texts, va_y, TRAIN["eval_batch_size"], False)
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
    eval_every = max(1, len(dl_tr) // TRAIN["evals_per_epoch"])
    best, hist, step, last = {"macro_f1": -1.0}, [], 0, None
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
                m = bin_metrics(va_y, predict(model, dl_va) >= 0.5)
                hist.append({"step": step, "epoch": ep + 1, "train_loss": run / nb,
                             **{k: v for k, v in m.items() if k != "confusion"}})
                last = m
                flag = ""
                if m["macro_f1"] > best["macro_f1"]:
                    best = {"macro_f1": m["macro_f1"], "step": step, "epoch": ep + 1}
                    if save_dir is not None:
                        model.save_pretrained(save_dir); tok.save_pretrained(save_dir); flag = "  <-- best, saved"
                print(f"  {tag} ep{ep + 1} step {step:4d} loss {run / nb:.4f} VAL macroF1 "
                      f"{m['macro_f1'] * 100:5.2f} predHATE {m['pred_hate']}/{m['n_hate']}{flag}", flush=True)
                model.train()
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return hist, best, last


# =============================================================================
mode = sys.argv[1] if len(sys.argv) > 1 else ""
assert mode in ("cv", "final"), "usage: nv4_augment.py cv|final"
pool = load_pool()
banner(f"TASK 3 + AUGMENTATION — {mode.upper()}   device {dev}"
       f"{' ' + torch.cuda.get_device_name(0) if dev == 'cuda' else ''}")
print(f"  train pool {len(pool):,} after Task 1 dedup   {dist(pool)}")

# ------------------------------------------------------------------ CV
if mode == "cv":
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(len(pool)), pool.label_raw))
    partial = json.load(open(PARTIAL)) if PARTIAL.exists() else {}
    t0, done = time.time(), 0
    todo = [(a, f) for a in ARMS for f in range(N_FOLDS) if f"{a}|{f}" not in partial]
    print(f"  {len(todo)} runs to do ({len(partial)} already done)")
    for arm, f in todo:
        tr_i, va_i = folds[f]
        tr, va = pool.iloc[tr_i], pool.iloc[va_i]
        texts, ys, st = augment(tr, arm)
        print(f"\n--- arm={arm} fold={f}: train {st['n_in']} -> {st['n_out']} "
              f"(HATE {st['hate_in']} -> {st['hate_out']}, {st['hate_frac'] * 100:.1f}%)   "
              f"val {len(va)} (hateful {int(va.y.sum())})")
        hist, best, last = train_run(texts, ys, va.text.tolist(), va.y.tolist(), tag=f"[{arm} f{f}]")
        partial[f"{arm}|{f}"] = {"aug": st, "final": last, "best": best, "history": hist}
        dump(partial, PARTIAL); done += 1
        el = time.time() - t0
        print(f"  elapsed {el / 60:.1f} min, eta {el / done * (len(todo) - done) / 60:.1f} min", flush=True)

    banner("CV SUMMARY — macro-F1 (HATE = hateful) at the LAST step, mean over 5 folds")
    rows = []
    for arm in ARMS:
        r = [partial[f"{arm}|{f}"]["final"] for f in range(N_FOLDS)]
        mf = np.array([x["macro_f1"] for x in r])
        rows.append({"arm": arm, "macro_f1_mean": float(mf.mean()), "macro_f1_sd": float(mf.std(ddof=1)),
                     "folds": mf.tolist(),
                     "best_ckpt_macro_f1_mean": float(np.mean([partial[f"{arm}|{f}"]["best"]["macro_f1"] for f in range(N_FOLDS)])),
                     "hate_recall_mean": float(np.mean([x["hate_recall"] for x in r])),
                     "hate_precision_mean": float(np.mean([x["hate_precision"] for x in r])),
                     "pred_hate_total": int(sum(x["pred_hate"] for x in r)),
                     "gold_hate_total": int(sum(x["n_hate"] for x in r))})
    print(f"  {'arm':11s} {'macro-F1 ± sd':16s} {'hate R':>7s} {'hate P':>7s} {'predHATE/gold':>14s}")
    for r in rows:
        print(f"  {r['arm']:11s} {r['macro_f1_mean'] * 100:6.2f} ± {r['macro_f1_sd'] * 100:5.2f}  "
              f"{r['hate_recall_mean'] * 100:6.1f}% {r['hate_precision_mean'] * 100:6.1f}% "
              f"{r['pred_hate_total']:6d}/{r['gold_hate_total']}")
    best = rows[int(np.argmax([r["macro_f1_mean"] for r in rows]))]
    print(f"\n  SELECTED ARM: {best['arm']}   (CV macro-F1 {best['macro_f1_mean'] * 100:.2f} ± {best['macro_f1_sd'] * 100:.2f})")
    dump({"settings": TRAIN, "arms": ARMS, "target_frac": TARGET_FRAC, "n_folds": N_FOLDS,
          "table": rows, "selected": best["arm"],
          "aug_stats_fold0": {a: partial[f"{a}|0"]["aug"] for a in ARMS},
          "minutes": (time.time() - t0) / 60}, CV_OUT)
    banner(f"SAVED {CV_OUT}")

# ------------------------------------------------------------------ FINAL
else:
    if FINAL_OUT.exists() and "--force" not in sys.argv:
        sys.exit(f"{FINAL_OUT} exists — the test set has been read. Not re-running.")
    cv = json.load(open(CV_OUT)); arm = cv["selected"]
    tr, va = train_test_split(pool, test_size=VAL_FRAC, stratify=pool.label_raw, random_state=SEED)
    tr, va = tr.reset_index(drop=True), va.reset_index(drop=True)
    assert not set(tr.dedup_group) & set(va.dedup_group)
    texts, ys, st = augment(tr, arm)
    print(f"  arm {arm}: train {st['n_in']} -> {st['n_out']} (HATE {st['hate_in']} -> {st['hate_out']}, "
          f"{st['hate_frac'] * 100:.1f}%)   validation {len(va)} {dist(va)} (not augmented)")
    hist, best, _ = train_run(texts, ys, va.text.tolist(), va.y.tolist(), save_dir=CKPT, tag="[final]")
    print(f"\n  best val macro-F1 {best['macro_f1'] * 100:.2f} at step {best['step']} (epoch {best['epoch']})")

    banner("TEST — supplied Native Odia test set (unchanged), read once")
    te = pd.read_json(TEST_FILE, lines=True)
    assert not set(te["id"]) & set(pool["id"]), "train/test id overlap"
    model = AutoModelForSequenceClassification.from_pretrained(CKPT, dtype=torch.float32).to(dev)
    te_texts = te["text"].astype(str).map(norm_text).tolist()
    p_hate = predict(model, loader(te_texts, [0] * len(te), TRAIN["eval_batch_size"], False))
    pred, gold = (p_hate >= 0.5).astype(int), te["label"].values
    yp = (gold == "hateful").astype(int)
    prim = bin_metrics(yp, pred)
    sens = bin_metrics(np.isin(gold, ["hateful", "offensive"]), pred)
    rng, bp = np.random.RandomState(SEED), []
    for _ in range(2000):
        i = rng.randint(0, len(te), len(te)); bp.append(bin_metrics(yp[i], pred[i])["macro_f1"])
    prim["macro_f1_ci95"] = [float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))]
    maj = bin_metrics(yp, np.zeros_like(yp))
    print(f"  test rows {len(te):,}  {dict((k, int((gold == k).sum())) for k in ('neither', 'offensive', 'hateful'))}")
    print(f"  macro-F1 (HATE = hateful)          {prim['macro_f1'] * 100:6.2f}   95% CI "
          f"[{prim['macro_f1_ci95'][0] * 100:.1f}, {prim['macro_f1_ci95'][1] * 100:.1f}]")
    print(f"     accuracy {prim['accuracy'] * 100:.2f}  hate P/R/F1 {prim['hate_precision'] * 100:.1f}/"
          f"{prim['hate_recall'] * 100:.1f}/{prim['hate_f1'] * 100:.1f}  predicted HATE {prim['pred_hate']} "
          f"(gold {prim['n_hate']})  confusion {prim['confusion']}")
    print(f"  macro-F1 (HATE = hateful+offensive) {sens['macro_f1'] * 100:6.2f}   confusion {sens['confusion']}")
    print(f"  majority baseline                   {maj['macro_f1'] * 100:6.2f}")
    print(f"\n  Task 3 redo, no augmentation         49.76")
    print(f"  Task 3 + augmentation ({arm})".ljust(37) + f"{prim['macro_f1'] * 100:6.2f}")
    dump({"task": "Task 3 + augmentation of hateful class", "group": 6, "selected_arm": arm,
          "settings": {**TRAIN, "target_hate_frac": TARGET_FRAC, "loss": "cross-entropy (unweighted)",
                       "validation": "stratified 1/9 of deduplicated train pool, not augmented"},
          "augmentation": st, "validation_counts": {"n": len(va), **dist(va)},
          "best_val": best, "history": hist, "cv_table": cv["table"],
          "test_primary": prim, "test_hateful_or_offensive": sens, "majority_baseline": maj,
          "reference": {"task3_redo_no_augmentation_macro_f1": 0.4976}}, FINAL_OUT)
    pd.DataFrame({"id": te["id"], "label": gold, "p_hate": p_hate, "pred": pred}) \
      .to_parquet(ART / "test_predictions.parquet", index=False)
    banner(f"SAVED {FINAL_OUT}")
