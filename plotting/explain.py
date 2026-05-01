import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from pathlib import Path

from core import XCOLS, data, models, save


EXPLAIN_DIR = Path("plots/explain")


def importance(m, x, n=2000):
    ex, _ = m.explain(x[:min(n, len(x))])
    return pd.DataFrame({"feature": XCOLS, "importance": np.mean(np.abs(ex), axis=0)}).sort_values("importance", ascending=False)


def save_importance(df, title, path):
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    show = df.sort_values("importance", ascending=True)
    ax.barh(show["feature"], show["importance"], color="#4C78A8", edgecolor="white", linewidth=0.6, alpha=0.95)
    ax.set_xlim(0, show["importance"].max() * 1.08)
    ax.set_xlabel("Global importance (mean |local attribution|)")
    ax.set_title(title, pad=10)
    ax.grid(axis="x", alpha=0.25)
    save(fig, path)


def pred_log(m, d, x, out_idx):
    return d["sy"].inverse_transform(m.predict(x.astype("float32")))[:, out_idx]


def save_shap(m, d, label, target, out_idx, path):
    print(f"SHAP: {label} - {target}")
    bg = d["xtr"][:min(120, len(d["xtr"]))].astype("float32")
    xe = d["xte"][:min(100, len(d["xte"]))].astype("float32")
    vals = shap.KernelExplainer(lambda x: pred_log(m, d, x, out_idx), bg).shap_values(xe, nsamples=120)
    fig = plt.figure(figsize=(9, 5))
    shap.summary_plot(vals, features=xe, feature_names=XCOLS, show=False, max_display=len(XCOLS))
    ax = plt.gca()
    ax.set_title(f"{label} SHAP Summary: {target}")
    ax.tick_params(axis="both", labelsize=12)
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)
    save(fig, path)


def targets(d):
    out = [("PGA (log10)", 0, "pga")]
    i = int(np.argmin(np.abs(d["periods"] - 1.0)))
    out.append((f"SA ~1.0s (log10), T={d['periods'][i]:.3f}s", d["offset"] + i, "sa1s"))
    return out


def main():
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    d = data()
    ms = models()
    for key, label in [("src", "Source Model"), ("tr", "Transfer Model")]:
        imp = importance(ms[key], d[key]["xte"])
        imp.to_csv(EXPLAIN_DIR / f"{key}_imp.csv", index=False)
        save_importance(imp, f"{label} Feature Importance (TabNet Explain)", EXPLAIN_DIR / f"{key}_imp.png")
        for target, idx, tag in targets(d[key]):
            save_shap(ms[key], d[key], label, target, idx, EXPLAIN_DIR / f"{key}_shap_{tag}.png")
    print("saved:", EXPLAIN_DIR)


if __name__ == "__main__":
    main()
