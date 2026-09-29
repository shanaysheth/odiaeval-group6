# =============================================================================
# OdiaEval / Group 6 — native Odia evaluation + translationese gap
# -----------------------------------------------------------------------------
# Evaluates the FROZEN fine-tuned checkpoint on the professor's native set.
# No training, no threshold tuning, no model selection on this data.
#
# PRE-REGISTERED DECISIONS (fixed before any native prediction was seen):
#   * PRIMARY mapping:     hateful -> HATE ; offensive, neither -> NON_HATE
#   * SENSITIVITY mapping: hateful, offensive -> HATE ; neither -> NON_HATE
#     The primary result is the primary result regardless of which scores higher.
#   * Uncertainty: 2,000-sample bootstrap, 95% percentile CI, seed 42.
#
# Columns are named explicitly. Auto-detection would pick `id` as the text and
# `source` as the label on this file.
#
# Runs on Colab (mounts Drive) or inside the repo (uses src/paths.py).
# =============================================================================

import json, os, unicodedata
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import (accuracy_score, f1_score,
                             precision_recall_fscore_support, confusion_matrix)

# --- locate the working root -------------------------------------------------
try:
    from paths import ROOT, PROC, ART, CKPT            # inside the repo
except ImportError:                                     # Colab cell
    from google.colab import drive
    drive.mount('/content/drive')
    ROOT = Path('/content/drive/MyDrive/odiaeval_g6')
    PROC = ROOT / 'processed' / 'odia_hate_v1'
    ART  = ROOT / 'artifacts'
    CKPT = ROOT / 'checkpoints' / 'best'

NATIVE = ROOT / 'native' / '05_hate_speech_groups_6_7.jsonl'
TEXT_COL, LABEL_COL = 'text', 'label'
MAPPINGS = {
    'primary_hateful_only':      {'hateful'},
    'sensitivity_hate_or_offensive': {'hateful', 'offensive'},
}
SEED, N_BOOT, MAX_LEN = 42, 2000, 256

assert NATIVE.exists(), f"put the file at {NATIVE}"
assert CKPT.exists(), f"checkpoint missing at {CKPT} — is Drive mounted?"


def banner(m): print("\n" + "=" * 72); print(m); print("=" * 72)


def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=[1], zero_division=0)
    return {"n": int(len(y)), "n_hate": int(y.sum()),
            "accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
            "hate_precision": float(pr[0]), "hate_recall": float(rc[0]),
            "hate_f1": float(f1[0]),
            "confusion": confusion_matrix(y, p, labels=[0, 1]).tolist()}


def boot_ci(y, p, key, n=N_BOOT, seed=SEED):
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        vals.append(metrics(y[i], p[i])[key])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), np.array(vals)


def script_of(s):
    L = [c for c in s if unicodedata.category(c).startswith("L")]
    if not L:
        return "no_letters"
    f = sum(0x0B00 <= ord(c) <= 0x0B7F for c in L) / len(L)
    return "odia_script" if f >= 0.6 else ("mixed" if f > 0 else "romanized")


def show(tag, m, ci=None):
    s = (f"  {tag:30s} n={m['n']:5,} hate={m['n_hate']:3}  acc {m['accuracy']*100:5.2f}  "
         f"macroF1 {m['macro_f1']*100:5.2f}  hateP/R/F1 {m['hate_precision']*100:5.1f}/"
         f"{m['hate_recall']*100:5.1f}/{m['hate_f1']*100:5.1f}")
    if ci:
        s += f"   macroF1 95% CI [{ci[0]*100:.1f}, {ci[1]*100:.1f}]"
    print(s)


# =============================================================================
# 1. Load native set
# =============================================================================
banner("1. NATIVE SET")
df = pd.read_json(NATIVE, lines=True)
df[TEXT_COL] = df[TEXT_COL].astype(str)
df["script"] = df[TEXT_COL].map(script_of)
df["is_q"] = df[TEXT_COL].str.contains(r"\?")
print(f"  rows {len(df):,}   labels {df[LABEL_COL].value_counts().to_dict()}")
print(f"  script {df.script.value_counts().to_dict()}")
print(f"  question rate {df.is_q.mean()*100:.1f}%   annotators {df.annotator_id.unique().tolist()}")

# =============================================================================
# 2. Predict with the frozen checkpoint — once
# =============================================================================
banner("2. PREDICT (frozen checkpoint, argmax, no threshold tuning)")
from transformers import AutoTokenizer, AutoModelForSequenceClassification
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(CKPT)
mod = AutoModelForSequenceClassification.from_pretrained(CKPT).to(dev).eval()

texts, preds, probs = df[TEXT_COL].tolist(), [], []
with torch.no_grad():
    for i in range(0, len(texts), 64):
        enc = tok(texts[i:i+64], padding=True, truncation=True,
                  max_length=MAX_LEN, return_tensors="pt").to(dev)
        pr = torch.softmax(mod(**enc).logits.float(), -1)[:, 1].cpu().numpy()
        probs.extend(pr.tolist()); preds.extend((pr >= 0.5).astype(int).tolist())
df["pred"] = np.array(preds); df["p_hate"] = np.array(probs)
print(f"  predicted HATE: {df.pred.sum()} of {len(df)} ({df.pred.mean()*100:.1f}%)")

# =============================================================================
# 3. MT reference — reuse the held-out test predictions (not re-run)
# =============================================================================
mt_path = ART / "test_predictions.parquet"
mt = pd.read_parquet(mt_path)
y_mt, p_mt = mt["label"].values.astype(int), mt["pred"].values.astype(int)
mt_m = metrics(y_mt, p_mt)
mt_lo, mt_hi, mt_boot = boot_ci(y_mt, p_mt, "macro_f1")

# =============================================================================
# 4. Results under each pre-registered mapping
# =============================================================================
RESULTS = {"mt_heldout": {**mt_m, "macro_f1_ci95": [mt_lo, mt_hi]}, "native": {}}
p_nat = df["pred"].values.astype(int)

for name, hate_set in MAPPINGS.items():
    banner(f"4. {name.upper()}   HATE = {sorted(hate_set)}")
    y = df[LABEL_COL].isin(hate_set).astype(int).values
    m = metrics(y, p_nat)
    lo, hi, nat_boot = boot_ci(y, p_nat, "macro_f1")
    gap = mt_m["macro_f1"] - m["macro_f1"]
    gap_boot = mt_boot - nat_boot                       # independent resamples
    g_lo, g_hi = np.percentile(gap_boot, [2.5, 97.5])

    show("MT held-out test", mt_m, (mt_lo, mt_hi))
    show("native Odia", m, (lo, hi))
    print(f"\n  confusion [[TN,FP],[FN,TP]] = {m['confusion']}")
    print(f"  TRANSLATIONESE GAP (macro-F1, MT - native) = {gap*100:+.2f} pts"
          f"   95% CI [{g_lo*100:+.1f}, {g_hi*100:+.1f}]")

    # trivial reference: predict NON_HATE for everything
    maj = metrics(y, np.zeros_like(y))
    print(f"  majority baseline (all NON_HATE): acc {maj['accuracy']*100:.2f}  "
          f"macroF1 {maj['macro_f1']*100:.2f}  <- accuracy is meaningless at this imbalance")

    print("\n  by script:")
    by_script = {}
    for sc, sub in df.groupby("script"):
        ys = sub[LABEL_COL].isin(hate_set).astype(int).values
        ms = metrics(ys, sub["pred"].values.astype(int))
        by_script[sc] = ms
        show(f"  {sc}", ms)

    RESULTS["native"][name] = {**m, "macro_f1_ci95": [lo, hi],
                               "gap_macro_f1": float(gap),
                               "gap_ci95": [float(g_lo), float(g_hi)],
                               "majority_baseline": maj, "by_script": by_script}

# =============================================================================
# 5. The pre-stated prediction: statement-heavy native data -> over-predict HATE
# =============================================================================
banner("5. TESTING THE PREDICTION FROM THE MT ANALYSIS")
y_primary = df[LABEL_COL].isin(MAPPINGS["primary_hateful_only"]).astype(int)
mt_q_rate = mt["text_ory"].str.contains(r"\?").mean()
print(f"  question rate: native {df.is_q.mean()*100:.1f}%  vs  MT test {mt_q_rate*100:.1f}%")
print(f"  predicted HATE rate {df.pred.mean()*100:.1f}%   vs   gold HATE rate "
      f"{y_primary.mean()*100:.1f}% (primary) / "
      f"{df[LABEL_COL].isin(MAPPINGS['sensitivity_hate_or_offensive']).mean()*100:.1f}% (sensitivity)")
over = df.pred.mean() > df[LABEL_COL].isin(MAPPINGS['sensitivity_hate_or_offensive']).mean()
print("  -> OVER-predicts HATE, as predicted." if over else
      "  -> does NOT over-predict HATE: prediction not supported.")
print("\n  predicted-HATE rate by gold label:")
for lab, sub in df.groupby(LABEL_COL):
    print(f"    {lab:10s} n={len(sub):4}  predicted HATE {sub.pred.mean()*100:5.1f}%")
RESULTS["prediction_test"] = {
    "native_question_rate": float(df.is_q.mean()),
    "pred_hate_rate": float(df.pred.mean()),
    "gold_hate_rate_primary": float(y_primary.mean()),
    "over_predicts": bool(over),
    "pred_rate_by_gold": {k: float(v.pred.mean()) for k, v in df.groupby(LABEL_COL)}}

# =============================================================================
# 6. Surface baseline on native, same training data
# =============================================================================
banner("6. SURFACE BASELINE ON NATIVE (char n-grams + LR, trained on MT train)")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
tr = pd.read_parquet(PROC / "train.parquet")
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=50_000,
                      sublinear_tf=True, min_df=2)
clf = LogisticRegression(max_iter=2000, random_state=SEED).fit(
    vec.fit_transform(tr["text_ory"]), tr["label"])
p_base = clf.predict(vec.transform(df[TEXT_COL]))
mb = metrics(y_primary.values, p_base)
show("surface baseline (primary)", mb)
RESULTS["surface_baseline_native_primary"] = mb

# =============================================================================
# 7. Every gold-positive row, and the model's most confident false positives
# =============================================================================
banner("7. ROWS TO READ")
print("  gold hateful/offensive rows:")
for _, r in df[df[LABEL_COL] != "neither"].iterrows():
    print(f"    [{r[LABEL_COL]:9s}] pred={'HATE' if r.pred else 'non '} "
          f"p={r.p_hate:.3f} {r.script:11s} {r[TEXT_COL][:80]!r}")
fp = df[(df[LABEL_COL] == "neither") & (df.pred == 1)].sort_values("p_hate", ascending=False)
print(f"\n  most confident false positives ({len(fp)} total), top 10:")
for _, r in fp.head(10).iterrows():
    print(f"    p={r.p_hate:.3f} {r.script:11s} {r[TEXT_COL][:80]!r}")

# =============================================================================
# save
# =============================================================================
df.to_parquet(ART / "native_predictions.parquet", index=False)
with open(ART / "native_results.json", "w") as fh:
    json.dump(RESULTS, fh, indent=2); fh.flush()
banner("SAVED")
print(f"  {ART/'native_results.json'}\n  {ART/'native_predictions.parquet'}")
