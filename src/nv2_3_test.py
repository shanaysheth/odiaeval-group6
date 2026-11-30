# =============================================================================
# OdiaEval / Group 6 — Native v2, step 3: ONE evaluation on the native test set
# -----------------------------------------------------------------------------
# The only script that opens native_test.jsonl. Refuses to run twice (the test
# set is read once). Nothing here feeds back into training or selection.
# Primary result = 3-seed ensemble, PRIMARY mapping (HATE = hateful).
# =============================================================================

import sys
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from nv2_common import *   # noqa: E402,F401,F403

OUT = ART / "test_results.json"
if OUT.exists() and "--force" not in sys.argv:
    sys.exit(f"{OUT} already exists — the test set has been read. Not re-running.")
FT = ART / "final_train.json"
assert FT.exists(), "run nv2_2_final.py first"
ft = json.load(open(FT))
scheme, max_len = ft["selected"]["scheme"], ft["max_len"]
cv = json.load(open(ART / "cv_results.json"))

banner("NATIVE v2 — STEP 3: TEST (read once)")
te = pd.read_json(TEST_FILE, lines=True)
te[TEXT_COL] = te[TEXT_COL].astype(str)
tr_ids = set(load_train()["id"])
assert not (set(te["id"]) & tr_ids), "train/test id overlap"
gold, texts = te[LABEL_COL].values, te[TEXT_COL].tolist()
print(f"  test rows {len(te):,}  {label_dist(gold)}")

# --- predict with each seed ---------------------------------------------------
probs = {}
for s, path in zip(ft["seeds"], ft["checkpoints"]):
    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).to(DEV)
    probs[s] = predict(m, tok, texts, max_len)
    del m
ens = np.mean([probs[s] for s in ft["seeds"]], axis=0)

per_seed = {str(s): score(gold, probs[s], scheme) for s in ft["seeds"]}
ensemble = score(gold, ens, scheme)


def ms(key, sub=None):
    v = [(per_seed[str(s)][key][sub] if sub else per_seed[str(s)][key]) for s in ft["seeds"]]
    return float(np.mean(v)), float(np.std(v, ddof=1)), v


# --- bootstrap CIs for the ensemble -------------------------------------------
rng = np.random.RandomState(42)
pred = decisions(ens, scheme)
yp, pp = gold == "hateful", pred == "hateful"
ys, ps = np.isin(gold, ["hateful", "offensive"]), np.isin(pred, ["hateful", "offensive"])

old_pred = None
old_path = ROOT / "artifacts" / "native_predictions.parquet"
if old_path.exists():
    o = pd.read_parquet(old_path)
    if "id" in o.columns and "pred" in o.columns:
        old_pred = te[["id"]].merge(o[["id", "pred"]], on="id", how="left")["pred"].values
        if np.isnan(old_pred.astype(float)).any():
            old_pred = None
        else:
            old_pred = old_pred.astype(int)

bp, bs, b3, bd = [], [], [], []
for _ in range(N_BOOT):
    i = rng.randint(0, len(te), len(te))
    bp.append(bin_metrics(yp[i], pp[i])["macro_f1"])
    bs.append(bin_metrics(ys[i], ps[i])["macro_f1"])
    if scheme == "3class":
        b3.append(f1_score(gold[i], pred[i], labels=LABELS3, average="macro", zero_division=0))
    if old_pred is not None:
        bd.append(bp[-1] - bin_metrics(yp[i], old_pred[i])["macro_f1"])
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
ensemble["primary"]["macro_f1_ci95"] = ci(bp)
ensemble["sensitivity"]["macro_f1_ci95"] = ci(bs)
if scheme == "3class":
    ensemble["three_class_macro_f1_ci95"] = ci(b3)

maj = bin_metrics(yp, np.zeros_like(yp))

# --- comparison with the benchmark-trained model (earlier native eval) --------
old = None
oj = ROOT / "artifacts" / "native_results.json"
if oj.exists():
    old = json.load(open(oj))["native"]["primary_hateful_only"]["macro_f1"]

# --- print --------------------------------------------------------------------
P = ensemble["primary"]
banner("RESULTS — native Odia test set (unchanged, 1,034 rows)")
print(f"  PRIMARY (HATE = hateful)  ensemble macro-F1 {P['macro_f1'] * 100:.2f}  "
      f"95% CI [{P['macro_f1_ci95'][0] * 100:.1f}, {P['macro_f1_ci95'][1] * 100:.1f}]")
print(f"     hate P/R/F1 {P['hate_precision'] * 100:.1f}/{P['hate_recall'] * 100:.1f}/"
      f"{P['hate_f1'] * 100:.1f}   predicted HATE {P['pred_pos']} (gold {P['n_pos']})   "
      f"confusion {P['confusion']}")
m, sd, v = ms("primary", "macro_f1")
print(f"     per seed {[round(x * 100, 2) for x in v]}  ->  mean {m * 100:.2f} ± {sd * 100:.2f}")
S = ensemble["sensitivity"]
print(f"\n  SENSITIVITY (HATE = hateful+offensive)  ensemble macro-F1 {S['macro_f1'] * 100:.2f}  "
      f"95% CI [{S['macro_f1_ci95'][0] * 100:.1f}, {S['macro_f1_ci95'][1] * 100:.1f}]   "
      f"confusion {S['confusion']}")
if scheme == "3class":
    m3, sd3, v3 = ms("three_class_macro_f1")
    print(f"  3-CLASS macro-F1  ensemble {ensemble['three_class_macro_f1'] * 100:.2f}  "
          f"95% CI [{ensemble['three_class_macro_f1_ci95'][0] * 100:.1f}, "
          f"{ensemble['three_class_macro_f1_ci95'][1] * 100:.1f}]   per-seed mean "
          f"{m3 * 100:.2f} ± {sd3 * 100:.2f}")
print(f"\n  majority baseline (all NON_HATE) primary macro-F1 {maj['macro_f1'] * 100:.2f}")
if old is not None:
    line = f"  benchmark-trained model (earlier native eval) primary macro-F1 {old * 100:.2f}"
    line += f"  ->  change {(P['macro_f1'] - old) * 100:+.2f} pts"
    if bd:
        line += f"  paired 95% CI [{ci(bd)[0] * 100:+.1f}, {ci(bd)[1] * 100:+.1f}]"
    print(line)

print("\n  gold hateful rows:")
for i in np.where(gold == "hateful")[0]:
    print(f"    pred={pred[i]:9s} p(hate)={ens[i, -1]:.3f}  {texts[i][:80]!r}")

# --- save ---------------------------------------------------------------------
res = {"model": MODEL, "group": 6, "task": "hate speech (native Odia training)",
       "settings": {**ft["selected"], "max_len": max_len, **FIXED, "seeds": ft["seeds"]},
       "train": {"n": ft["n_train"], "labels": ft["train_labels"]},
       "cv_folds": cv["folds"],
       "test": {"n": len(te), "labels": label_dist(gold)},
       "ensemble": ensemble, "per_seed": per_seed,
       "per_seed_primary_mean_sd": list(ms("primary", "macro_f1")[:2]),
       "majority_baseline_primary": maj,
       "benchmark_trained_primary_macro_f1": old,
       "paired_change_ci95": ci(bd) if bd else None}
dump(res, OUT)
outp = te[["id", TEXT_COL, LABEL_COL]].copy()
outp["pred"] = pred
for j, name in enumerate(SCHEMES[scheme]):
    outp[f"p_{name}"] = ens[:, j]
outp.to_parquet(ART / "test_predictions.parquet", index=False)
banner(f"SAVED {OUT}\n      {ART / 'test_predictions.parquet'}")
