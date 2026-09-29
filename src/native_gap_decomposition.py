"""Decompose the translationese gap into a prevalence effect and a behaviour effect.

POST-HOC ANALYSIS. Unlike the label mapping in native_eval.py, this was not
pre-registered: it was written after the native results were seen, to explain
why the raw macro-F1 gap is so large. It changes no reported number and selects
nothing; it only re-expresses the two confusion matrices already saved.

Why it is needed: the MT test split is balanced (50% HATE), the native set is
~1% HATE. Macro-F1 is prevalence-dependent, so the raw gap mixes two things:

  (a) the metric reacting to a 50x drop in prevalence, which would lower
      macro-F1 even if the model behaved identically; and
  (b) the model genuinely behaving differently on native text.

Separated here by:
  * re-scoring the MT model's own error rates (TPR, FPR) at native prevalence,
    in expectation: what the MT model would score on native data if its
    behaviour were unchanged;
  * balanced accuracy = (TPR + TNR) / 2, which does not depend on prevalence.

Needs only artifacts/ — no model, no data. Run from src/:
    python native_gap_decomposition.py
"""
import json, math
from pathlib import Path

ART = Path(__file__).resolve().parents[1] / "artifacts"


def rates(cm):
    (tn, fp), (fn, tp) = cm
    return tp / (tp + fn), fp / (fp + tn), (tp + fn) / (tn + fp + fn + tp), tp, tp + fn


def expected_macro_f1(prev, tpr, fpr):
    tp, fn = prev * tpr, prev * (1 - tpr)
    fp, tn = (1 - prev) * fpr, (1 - prev) * (1 - fpr)
    f1_hate = 2 * tp / (2 * tp + fp + fn)
    f1_non = 2 * tn / (2 * tn + fn + fp)
    return (f1_hate + f1_non) / 2


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d


mt_test = json.loads((ART / "train_results.json").read_text())["test"]
mt_cm, mt_macro = mt_test["confusion"], mt_test["macro_f1"]
native = json.loads((ART / "native_results.json").read_text())["native"]

t_mt, f_mt, p_mt, k_mt, n_mt = rates(mt_cm)
out = {}
for name, res in native.items():
    t_n, f_n, p_n, k_n, n_n = rates(res["confusion"])
    raw_gap = mt_macro - res["macro_f1"]
    mt_at_native_prev = expected_macro_f1(p_n, t_mt, f_mt)
    ba_mt, ba_n = (t_mt + 1 - f_mt) / 2, (t_n + 1 - f_n) / 2
    out[name] = {
        "native_prevalence": p_n,
        "mt":     {"tpr": t_mt, "fpr": f_mt, "tpr_ci95": wilson(k_mt, n_mt)},
        "native": {"tpr": t_n,  "fpr": f_n,  "tpr_ci95": wilson(k_n, n_n)},
        "raw_macro_f1_gap": raw_gap,
        "mt_rates_at_native_prevalence_macro_f1": mt_at_native_prev,
        "gap_explained_by_prevalence": mt_macro - mt_at_native_prev,
        "gap_explained_by_behaviour": mt_at_native_prev - res["macro_f1"],
        "balanced_accuracy": {"mt": ba_mt, "native": ba_n, "gap": ba_mt - ba_n},
    }
    o = out[name]
    print(f"\n{name}  (native prevalence {p_n*100:.2f}%)")
    print(f"  TPR  MT {t_mt*100:5.1f} [{o['mt']['tpr_ci95'][0]*100:.1f}, {o['mt']['tpr_ci95'][1]*100:.1f}]"
          f"   native {t_n*100:5.1f} [{o['native']['tpr_ci95'][0]*100:.1f}, {o['native']['tpr_ci95'][1]*100:.1f}]")
    print(f"  FPR  MT {f_mt*100:5.1f}   native {f_n*100:5.1f}")
    print(f"  raw macro-F1 gap                 {raw_gap*100:+6.2f}")
    print(f"    of which prevalence alone      {o['gap_explained_by_prevalence']*100:+6.2f}"
          f"   (MT rates at native prevalence -> {mt_at_native_prev*100:.2f})")
    print(f"    of which changed behaviour     {o['gap_explained_by_behaviour']*100:+6.2f}")
    print(f"  balanced accuracy  MT {ba_mt*100:.2f}  native {ba_n*100:.2f}  gap {o['balanced_accuracy']['gap']*100:+.2f}")

with open(ART / "native_gap_decomposition.json", "w") as fh:
    json.dump(out, fh, indent=2)
print(f"\nsaved -> {ART/'native_gap_decomposition.json'}")
