from core import PLOTS, data, models
from kit import param_panel


OUT = PLOTS / "spectra"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = data()
    ms = models()
    param_panel(ms["src"], d["sx"], d["src"]["sy"], "src", d["src"]["periods"], "Source Model", OUT / "src_param.png", df_for_mechs=d["nga"])
    param_panel(ms["tr"], d["sx"], d["tr"]["sy"], "tr", d["tr"]["periods"], "Transfer Model", OUT / "tr_param.png", df_for_mechs=d["him"])
    print("saved:", OUT)


if __name__ == "__main__":
    main()
