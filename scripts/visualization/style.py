"""One look for every figure: sizes that stay readable at the width of an A4 page."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
PALETTE = dict(published="#8c6bb1", corrected="#2b8cbe", drop="#d7301f", hold="#737373", gain="#1a9850",
               L1="#e08214", L2="#8073ac", L3="#2b8cbe", L4="#b2abd2", L5="#d6604d", L6="#4d9221")
def setup():
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.size": 8, "axes.titlesize": 9,
                         "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "grid.linewidth": 0.5, "lines.linewidth": 1.2,
                         "figure.constrained_layout.use": True, "pdf.fonttype": 42, "ps.fonttype": 42})
def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf")); fig.savefig(path.with_suffix(".png")); plt.close(fig)
    return path.with_suffix(".pdf")
