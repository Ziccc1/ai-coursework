"""Shared Chinese labels and Matplotlib settings for the PNG figures."""

from pathlib import Path

from cifar10.config import RUNS


OUTPUT_ZH = RUNS / "figures_test_zh"
CLASSES_ZH = dict(zip(
    ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"),
    ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"),
))


def chinese_font():
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if not font.is_file():
        raise FileNotFoundError("需要微软雅黑字体：" + str(font))
    return font


def configure(plt):
    from matplotlib import font_manager

    font = chinese_font()
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({
        "font.family": [family, "DejaVu Sans"], "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#202938", "axes.titlecolor": "#202938",
        "axes.formatter.use_mathtext": False, "savefig.facecolor": "white",
    })


def save_png(plt, figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(figure)
