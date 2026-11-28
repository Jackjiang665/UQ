"""Font setup shared by CV-Bench case reports."""
from pathlib import Path


def configure_fonts(plt, font_manager):
    paths = [Path("C:/Windows/Fonts/msyh.ttc"),
             Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]
    families = []
    for path in paths:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            families.append(font_manager.FontProperties(fname=str(path)).get_name())
    plt.rcParams.update({"font.family": families + ["DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 12,
                         "savefig.facecolor": "white"})
