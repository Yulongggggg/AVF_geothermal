"""Render the GeoUNO forecasts for case D of Supplementary Figure 12."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "geouno/resources/source_data/pod512/figures/co2_predictions.npz"


def plot(out):
    # Use the full signed ranges of the paper figure, shared across the three snapshots.
    columns = (
        ("case_428_gas_saturation", "Gas saturation", "inferno", [-0.1, 0.2, 0.5, 0.8, 1.1]),
        ("case_428_pressure_bar", "Pressure build-up (bar)", "Blues", [-2, 50, 100, 150]),
    )
    fig, axes = plt.subplots(3, 2, figsize=(10, 5.05))
    fig.subplots_adjust(left=.117, right=.975, bottom=.166, top=.898, wspace=.115, hspace=.095)
    with np.load(SOURCE) as data:
        for j, (key, title, cmap, ticks) in enumerate(columns):
            axes[0, j].set_title(title, fontsize=15, pad=10)
            for i, (field, years) in enumerate(zip(data[key], data["time_years"], strict=True)):
                ax = axes[i, j]
                image = ax.imshow(field, origin="upper", cmap=cmap, interpolation="nearest",
                                  aspect="auto", vmin=ticks[0], vmax=ticks[-1])
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set(color="#8795a3", linewidth=.5)
                if j == 0:
                    label = f"{years*365:.0f} d" if years < 1 else f"{years:.3g} yr"
                    ax.text(-.045, .5, label, ha="right", va="center", fontsize=14, transform=ax.transAxes)
            box = axes[-1, j].get_position()
            bar = fig.colorbar(image, cax=fig.add_axes([box.x0, .104, box.width, .027]),
                               orientation="horizontal", ticks=ticks)
            bar.outline.set_visible(False)
            bar.ax.tick_params(labelsize=12, length=3)
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="co2_forecast.png")
    plot(parser.parse_args().out)
