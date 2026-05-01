import numpy as np

from core import PLOTS, data, eval_scaled, models, predict
from kit import resid_plot


OUT = PLOTS / "resid"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = data()
    ms = models()
    src = eval_scaled(d["src"]["yte_s"], predict(ms["src"], d["src"]["xte"]), d["src"]["sy"], "Source model")
    tr = eval_scaled(d["tr"]["yte_s"], predict(ms["tr"], d["tr"]["xte"]), d["tr"]["sy"], "Transfer model")

    src_sa = 2 + int(np.argmin(abs(d["src"]["periods"] - 1.0)))
    tr_sa = 1 + int(np.argmin(abs(d["tr"]["periods"] - 1.0)))
    resid_plot(d["src"]["xte_raw"], src["y_true_log"][:, [0, src_sa]], src["y_pred_log"][:, [0, src_sa]], ["PGA", "SA 1.000s"], "Source model", OUT / "src_resid.png")
    resid_plot(d["tr"]["xte_raw"], tr["y_true_log"][:, [0, tr_sa]], tr["y_pred_log"][:, [0, tr_sa]], ["PGA", "SA 1.000s"], "Transfer model", OUT / "tr_resid.png")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
