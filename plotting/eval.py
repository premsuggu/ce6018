from core import PLOTS, data, eval_scaled, models, predict
from kit import r2_bars, selected_scatter, spectral


OUT = PLOTS / "eval"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = data()
    ms = models()
    src = eval_scaled(d["src"]["yte_s"], predict(ms["src"], d["src"]["xte"]), d["src"]["sy"], "Source model")
    tr = eval_scaled(d["tr"]["yte_s"], predict(ms["tr"], d["tr"]["xte"]), d["tr"]["sy"], "Transfer model")

    r2_bars(src["r2_per_output"], f"Full Source on NGA test (overall={src['r2']:.4f})", OUT / "src_r2.png")
    r2_bars(tr["r2_per_output"], f"Transfer on Himalayan test (overall={tr['r2']:.4f})", OUT / "tr_r2.png")
    selected_scatter(src, d["src"]["periods"], "Full Source on NGA test", True, OUT / "src_pred_obs.png")
    selected_scatter(tr, d["tr"]["periods"], "Transfer on Himalayan test", False, OUT / "tr_pred_obs.png")
    spectral(src, d["src"]["periods"], "Source spectral performance", 2, OUT / "src_spectral.png")
    spectral(tr, d["tr"]["periods"], "Transfer spectral performance", 1, OUT / "tr_spectral.png")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
