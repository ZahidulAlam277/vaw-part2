"""Shared plotting helpers for the VAW capstone (Part 2)."""
import matplotlib.pyplot as plt

from config import FIG, ROOT


def save_fig(fig, name: str):
    """Save a 300-dpi PNG into figures/ and show it."""
    path = FIG / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"saved: {path.relative_to(ROOT)}")


def palette(n: int):
    """Colour list generated from the number of bars (no fixed colour lists)."""
    cmap = plt.get_cmap("tab10" if n <= 10 else "tab20")
    return [cmap(i % cmap.N) for i in range(n)]


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
