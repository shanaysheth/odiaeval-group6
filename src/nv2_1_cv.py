# =============================================================================
# OdiaEval / Group 6 — Native v2, step 1: data profile + 5-fold CV selection
# -----------------------------------------------------------------------------
# Reads native_train.jsonl ONLY. Never opens the test file.
# Picks (label scheme, LR, epochs) by mean fold macro-F1 on the PRIMARY mapping.
# Nothing is saved to disk except JSON (no fold checkpoints). Resumable: a
# crashed run picks up from cv_partial.json.
# =============================================================================

import sys, time
import numpy as np, pandas as pd, unicodedata
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from nv2_common import *   # noqa: E402,F401,F403

PARTIAL = ART / "cv_partial.json"
OUT = ART / "cv_results.json"


def script_of(s):
    L = [c for c in s if unicodedata.category(c).startswith("L")]
    if not L:
        return "no_letters"
    f = sum(0x0B00 <= ord(c) <= 0x0B7F for c in L) / len(L)
    return "odia_script" if f >= 0.6 else ("mixed" if f > 0 else "romanized")


banner(f"NATIVE v2 — STEP 1: CV   (device {DEV}"
       f"{' ' + torch.cuda.get_device_name(0) if DEV == 'cuda' else ''}, model {MODEL})")

# -----------------------------------------------------------------------------
# 1. profile
# -----------------------------------------------------------------------------
df = load_train()
texts, gold = df[TEXT_COL].tolist(), df[LABEL_COL].values
print(f"  rows {len(df):,}   labels {label_dist(gold)}")
ct = pd.crosstab(df["annotator_id"], df[LABEL_COL])
print("\n  annotator x label:")
print("  " + ct.to_string().replace("\n", "\n  "))
rate = (df.assign(h=df[LABEL_COL] == "hateful", o=df[LABEL_COL] == "offensive")
          .groupby("annotator_id")[["h", "o"]].mean() * 100)
print("\n  % hateful / % offensive by annotator:")
for a, r in rate.iterrows():
    print(f"    {a:10s} hateful {r.h:5.2f}%   offensive {r.o:5.2f}%")
df["script"] = df[TEXT_COL].map(script_of)
print(f"\n  script mix {df.script.value_counts().to_dict()}")

tok = AutoTokenizer.from_pretrained(MODEL)
max_len, len_stats = choose_max_len(tok, texts)
print(f"  token lengths: median {len_stats['median']:.0f}  p90 {len_stats['p90']:.0f}  "
      f"p99 {len_stats['p99']:.0f}  max {len_stats['max']}  -> max_len {max_len} "
      f"({len_stats['truncated_frac'] * 100:.2f}% truncated)")

profile = {"rows": len(df), "labels": label_dist(gold),
           "annotator_x_label": {a: {k: int(v) for k, v in r.items()} for a, r in ct.iterrows()},
           "script": {k: int(v) for k, v in df.script.value_counts().items()},
           "token_lengths": len_stats}

# -----------------------------------------------------------------------------
# 2. folds (stratified on the 3-way label)
# -----------------------------------------------------------------------------
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
folds = list(skf.split(np.zeros(len(df)), gold))
fold_info = []
print("\n  folds (train / validation, label distribution):")
for f, (tr, va) in enumerate(folds):
    fi = {"fold": f, "n_train": len(tr), "n_val": len(va),
          "train_labels": label_dist(gold[tr]), "val_labels": label_dist(gold[va])}
    fold_info.append(fi)
    print(f"    fold {f}: train {len(tr):4d} {fi['train_labels']}   "
          f"val {len(va):3d} {fi['val_labels']}")

# -----------------------------------------------------------------------------
# 3. grid x folds, scored every epoch
# -----------------------------------------------------------------------------
partial = json.load(open(PARTIAL)) if PARTIAL.exists() else {}
if partial:
    print(f"\n  resuming: {len(partial)} of {len(GRID) * N_FOLDS} runs already done")

t0, done_now = time.time(), 0
todo = [(s, lr, f) for s, lr in GRID for f in range(N_FOLDS) if f"{s}|{lr}|{f}" not in partial]
for j, (scheme, lr, f) in enumerate(todo):
    tr, va = folds[f]
    key = f"{scheme}|{lr}|{f}"
    per_epoch = []

    def on_epoch(ep, probs, _va=va, _scheme=scheme, _store=per_epoch):
        s = score(gold[_va], probs, _scheme)
        _store.append({"epoch": ep, **{k: (v["macro_f1"] if isinstance(v, dict) else v)
                                       for k, v in s.items()},
                       "primary_detail": s["primary"],
                       "val_pred": decisions(probs, _scheme).tolist()})
        return (f"val primary macroF1 {s['primary']['macro_f1'] * 100:5.2f}  "
                f"(hate P/R {s['primary']['hate_precision'] * 100:4.0f}/"
                f"{s['primary']['hate_recall'] * 100:4.0f})")

    print(f"\n--- run {len(partial) + 1}/{len(GRID) * N_FOLDS}: scheme={scheme} lr={lr} fold={f}")
    y_tr = encode(gold[tr], scheme)
    model = train_model(tok, [texts[i] for i in tr], y_tr, scheme, lr, CV_SEED, max_len,
                        FIXED["schedule_epochs"], eval_texts=[texts[i] for i in va],
                        on_epoch=on_epoch, log_prefix=f"  [{scheme} {lr} f{f}]")
    del model
    if DEV == "cuda":
        torch.cuda.empty_cache()
    partial[key] = per_epoch
    dump(partial, PARTIAL)
    done_now += 1
    el = time.time() - t0
    print(f"  elapsed {el / 60:.1f} min, eta {el / done_now * (len(todo) - done_now) / 60:.1f} min",
          flush=True)

# -----------------------------------------------------------------------------
# 4. aggregate + select
# -----------------------------------------------------------------------------
banner("CV SUMMARY (mean over 5 folds; selection on PRIMARY macro-F1)")
rows = []
for scheme, lr in GRID:
    for ep in range(1, FIXED["schedule_epochs"] + 1):
        recs = [partial[f"{scheme}|{lr}|{f}"][ep - 1] for f in range(N_FOLDS)]
        prim = np.array([r["primary"] for r in recs])
        row = {"scheme": scheme, "lr": lr, "epoch": ep,
               "primary_mean": float(prim.mean()), "primary_sd": float(prim.std(ddof=1)),
               "sensitivity_mean": float(np.mean([r["sensitivity"] for r in recs])),
               "folds_primary": prim.tolist()}
        if scheme == "3class":
            row["three_class_mean"] = float(np.mean([r["three_class_macro_f1"] for r in recs]))
        rows.append(row)
tab = pd.DataFrame(rows)

# best epoch per config
print(f"  {'scheme':7s} {'lr':>7s}  best ep  primary mean±sd    sensitivity  3-class")
for (scheme, lr), g in tab.groupby(["scheme", "lr"], sort=False):
    b = g.loc[g.primary_mean.idxmax()]
    tc = f"{b.three_class_mean * 100:6.2f}" if scheme == "3class" else "   n/a"
    print(f"  {scheme:7s} {lr:7.0e}  {int(b.epoch):5d}    {b.primary_mean * 100:6.2f} ± "
          f"{b.primary_sd * 100:4.2f}      {b.sensitivity_mean * 100:6.2f}     {tc}")

# first max in GRID order, then fewest epochs (rows are already in that order)
best = tab.iloc[int(np.argmax(tab.primary_mean.values))].to_dict()
print(f"\n  SELECTED: scheme={best['scheme']}  lr={best['lr']}  epochs={int(best['epoch'])}  "
      f"CV primary macro-F1 {best['primary_mean'] * 100:.2f} ± {best['primary_sd'] * 100:.2f}")

# pooled out-of-fold predictions for the selected config/epoch, split by annotator
oof = np.empty(len(df), dtype=object)
for f, (tr, va) in enumerate(folds):
    oof[va] = partial[f"{best['scheme']}|{best['lr']}|{f}"][int(best["epoch"]) - 1]["val_pred"]
by_ann = {}
print("\n  pooled out-of-fold, selected config, by annotator (primary mapping):")
for a in sorted(df["annotator_id"].unique()):
    msk = (df["annotator_id"] == a).values
    mm = bin_metrics(gold[msk] == "hateful", oof[msk] == "hateful")
    by_ann[a] = mm
    print(f"    {a:10s} n={mm['n']:4d} gold hateful {mm['n_pos']:2d}  predicted {mm['pred_pos']:3d}  "
          f"macroF1 {mm['macro_f1'] * 100:5.2f}  hate P/R {mm['hate_precision'] * 100:4.0f}/"
          f"{mm['hate_recall'] * 100:4.0f}")
pooled = bin_metrics(gold == "hateful", oof == "hateful")
print(f"    {'ALL':10s} n={pooled['n']:4d} gold hateful {pooled['n_pos']:2d}  predicted "
      f"{pooled['pred_pos']:3d}  macroF1 {pooled['macro_f1'] * 100:5.2f}")

print("\n  full curve for the selected config (primary macro-F1 by epoch):")
g = tab[(tab.scheme == best["scheme"]) & (tab.lr == best["lr"])]
print("   " + "  ".join(f"e{int(r.epoch)}:{r.primary_mean * 100:.1f}" for _, r in g.iterrows()))

dump({"model": MODEL, "fixed": FIXED, "grid": GRID, "n_folds": N_FOLDS, "cv_seed": CV_SEED,
      "max_len": max_len, "profile": profile, "folds": fold_info,
      "table": rows, "oof_selected_by_annotator": by_ann, "oof_selected_pooled": pooled, "selected": {"scheme": best["scheme"], "lr": float(best["lr"]),
                                  "epochs": int(best["epoch"]),
                                  "cv_primary_mean": best["primary_mean"],
                                  "cv_primary_sd": best["primary_sd"]},
      "minutes": (time.time() - t0) / 60}, OUT)
banner(f"SAVED {OUT}")
