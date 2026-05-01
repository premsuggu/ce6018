from core import PLOTS, data
from kit import eda_frame, eda_panel, mr_scatter


OUT = PLOTS / "eda"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = data()
    src = eda_frame(d["nga_raw"], True)
    tr = eda_frame(d["him_raw"], False)
    eda_panel(src, "NGA-West2", OUT / "src_eda.png")
    eda_panel(tr, "Himalayan", OUT / "tr_eda.png")
    mr_scatter(src, "NGA-West2", OUT / "src_mr.png")
    mr_scatter(tr, "Himalayan", OUT / "tr_mr.png")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
