# =============================================================================
# OdiaEval / Group 6 — Native v2, step 2: train final models on ALL train rows
# -----------------------------------------------------------------------------
# Uses the config chosen by nv2_1_cv.py. 3 seeds, all 1,590 training rows.
# Never opens the test file. Skips a seed whose checkpoint already exists.
# =============================================================================

import sys, time
from transformers import AutoTokenizer

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from nv2_common import *   # noqa: E402,F401,F403

CV = ART / "cv_results.json"
assert CV.exists(), "run nv2_1_cv.py first"
cv = json.load(open(CV))
sel, max_len = cv["selected"], cv["max_len"]
assert cv["model"] == MODEL, f"CV used {cv['model']}, now {MODEL}"

banner(f"NATIVE v2 — STEP 2: FINAL TRAINING  scheme={sel['scheme']} lr={sel['lr']} "
       f"epochs={sel['epochs']} max_len={max_len}")

df = load_train()
texts, gold = df[TEXT_COL].tolist(), df[LABEL_COL].values
y = encode(gold, sel["scheme"])
print(f"  training rows {len(df):,}  {label_dist(gold)}   (no validation split: "
      f"epochs fixed by CV)")

tok = AutoTokenizer.from_pretrained(MODEL)
CKPT.mkdir(parents=True, exist_ok=True)
t0, seeds_info = time.time(), []
for s in FINAL_SEEDS:
    out = CKPT / f"seed_{s}"
    if (out / "config.json").exists():
        print(f"\n  seed {s}: checkpoint exists, skipping"); seeds_info.append(str(out)); continue
    free_gb = shutil.disk_usage(CKPT).free / 1e9
    print(f"\n--- seed {s}   (disk free {free_gb:.1f} GB)")
    assert free_gb > 3, "less than 3 GB free — stop and clean up"
    model = train_model(tok, texts, y, sel["scheme"], sel["lr"], s, max_len, sel["epochs"],
                        log_prefix=f"  [seed {s}]")
    model.save_pretrained(out); tok.save_pretrained(out)
    del model
    if DEV == "cuda":
        torch.cuda.empty_cache()
    seeds_info.append(str(out))

dump({"model": MODEL, "selected": sel, "max_len": max_len, "fixed": FIXED,
      "seeds": FINAL_SEEDS, "checkpoints": seeds_info,
      "n_train": len(df), "train_labels": label_dist(gold),
      "class_weights": class_weights(y, len(SCHEMES[sel["scheme"]])).tolist(),
      "minutes": (time.time() - t0) / 60}, ART / "final_train.json")
banner(f"SAVED {ART / 'final_train.json'}  ({(time.time() - t0) / 60:.1f} min)")
