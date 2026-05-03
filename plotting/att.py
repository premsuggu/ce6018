from core import PLOTS, data
from kit import attenuation


OUT = PLOTS / "att"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = data()
    attenuation(d["nga"], d["nga_p"], "NGA-West2", OUT / "src_att.png")
    attenuation(d["him"], d["common_p"], "Himalayan", OUT / "tr_att.png")
    print("saved:", OUT)


if __name__ == "__main__":
    print("plotting attenuation...")
    main()
