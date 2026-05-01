import numpy as np

from core import PLOTS, data, eval_scaled, models, predict
from kit import sigma_curve
from tables import sigma_parts


OUT = PLOTS / "sigma"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = data()
    ms = models()
    src = eval_scaled(d["src"]["yte_s"], predict(ms["src"], d["src"]["xte"]), d["src"]["sy"], "Source model")
    tr = eval_scaled(d["tr"]["yte_s"], predict(ms["tr"], d["tr"]["xte"]), d["tr"]["sy"], "Transfer model")

    _, _, tau_s, phi_s = sigma_parts(d["src"]["df_test"], src["y_true_log"], src["y_pred_log"], "NGA")
    _, _, tau_t, phi_t = sigma_parts(d["tr"]["df_test"], tr["y_true_log"], tr["y_pred_log"], "HIM")
    sig_s = np.sqrt(np.nan_to_num(tau_s) ** 2 + np.nan_to_num(phi_s) ** 2)
    sig_t = np.sqrt(np.nan_to_num(tau_t) ** 2 + np.nan_to_num(phi_t) ** 2)

    sigma_curve(np.r_[0, d["src"]["periods"]], np.r_[sig_s[0], sig_s[2:]], np.r_[tau_s[0], tau_s[2:]], np.r_[phi_s[0], phi_s[2:]], "Source model sigma decomposition", OUT / "src_sigma.png")
    sigma_curve(np.r_[0, d["tr"]["periods"]], sig_t, tau_t, phi_t, "Transfer model sigma decomposition", OUT / "tr_sigma.png")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
