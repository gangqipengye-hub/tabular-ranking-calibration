"""Common print settings for the journal figures. Dimensions are in points."""
import matplotlib as mpl

INK = "#202224"
BLUE = "#215D89"
GRAY = "#53565A"
GUIDE = "#D6D8DB"
RULE = "#85878A"
PAPER = "#FFFFFF"
COLORS = (INK, BLUE, GRAY)
MARKERS = ("o", "s", "^")
FILLS = (INK, BLUE, PAPER)
EDGES = (PAPER, PAPER, GRAY)
EDGE_WIDTHS = (.36, .36, .95)
STYLE = {
    "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
    "font.family": "STIXGeneral", "font.size": 10.4, "mathtext.fontset": "stix",
    "axes.labelsize": 10.6, "axes.titlesize": 11.5, "axes.titleweight": "normal",
    "xtick.labelsize": 9.9, "ytick.labelsize": 9.9,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": .6, "ytick.major.width": .6,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .65,
    "axes.edgecolor": GRAY, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.unicode_minus": True,
    "lines.solid_capstyle": "butt", "legend.frameon": False,
    "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "savefig.transparent": False,
}

def marker(i, size=5.25):
    return dict(marker=MARKERS[i], ms=size + (.6 if i == 2 else 0),
                mfc=FILLS[i], mec=EDGES[i], mew=EDGE_WIDTHS[i], linestyle="none")

def scatter_style(i, size=25):
    return dict(marker=MARKERS[i], s=size + (7 if i == 2 else 0), facecolors=FILLS[i],
                edgecolors=EDGES[i], linewidths=EDGE_WIDTHS[i])
