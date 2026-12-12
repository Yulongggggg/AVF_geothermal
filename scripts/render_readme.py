"""Render the project homepage from the public GeoUNO 1.2.0 source arrays."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import Affine2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "geouno/resources/source_data"
FIELDS = DATA / "current_figures_20261101"
OUT = ROOT / "docs/images"
INK, MUTED, GREEN, RED = "#152e39", "#48616c", "#007968", "#bd4b2e"
LAND = LinearSegmentedColormap.from_list("rock", ["#152f50", "#216471", "#55a68f", "#f1dfa6", "#cd6938"])
THERMAL = LinearSegmentedColormap.from_list(
    "temperature", ["#156aaf", "#45bdd2", "#c5ecde", "#fff1cb", "#ffb156", "#eb5537", "#931e36"]
)


def save(fig, name):
    fig.savefig(
        OUT / (name + ".png"),
        dpi=160,
        facecolor=fig.get_facecolor(),
        metadata={"Software": "GeoUNO"},
        pil_kwargs={"optimize": True},
    )
    plt.close(fig)


def cover():
    with np.load(FIELDS / "fig1_stage_fe_fields.npz") as f:
        temp = f["temperature_C"]
        assert temp.shape == (6, 128, 128) and 20 < temp.min() < temp.max() < 95
    navy = "#0b2430"
    fig = plt.figure(figsize=(12, 3.84), facecolor=navy)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1200), ylim=(0, 384))
    ax.axis("off")
    # Each parallelogram is one complete FE section. The stack spacing is schematic.
    for i, field in enumerate(temp):
        x = 493 + 93 * i
        y = 59 + i * 17
        tr = Affine2D().scale(161, 194).skew_deg(0, -18).translate(x, y + 36) + ax.transData
        ax.imshow(
            field,
            extent=(0, 1, 0, 1),
            origin="lower",
            transform=tr,
            vmin=20,
            vmax=95,
            cmap=THERMAL,
            interpolation="nearest",
            zorder=2 * i + 1,
        )
        ax.plot([0, 0, 1, 1, 0], [0, 1, 1, 0, 0], transform=tr, lw=1.7, color=navy, zorder=2 * i + 2)
    ax.set(xlim=(0, 1200), ylim=(0, 384))
    ax.text(49, 249, "GeoUNO", color="white", fontsize=55, weight="bold", va="center")
    ax.text(
        53,
        165,
        "Geothermal forecasting\nand permeability inference",
        fontsize=16,
        color="#d6eae8",
        linespacing=1.4,
        va="center",
    )
    ax.text(54, 64, "10-year FE temperature", color="#c2dbdf", fontsize=11, va="center")
    ax.imshow(np.linspace(20, 95, 256)[None], extent=(310, 403, 60, 68), vmin=20, vmax=95, cmap=THERMAL, aspect="auto")
    for x, text, ha in [(299, "20", "right"), (417, "95 °C", "left")]:
        ax.text(x, 64, text, color="white", fontsize=11, ha=ha, va="center")
    save(fig, "geouno")


def heatmap(fig, box, data, cmap, vmin, vmax):
    ax = fig.add_axes(box)
    ax.axis("off")
    im = ax.imshow(data, origin="lower", interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
    return ax, im


def bar(fig, im, box, ticks):
    cb = fig.colorbar(im, cax=fig.add_axes(box), orientation="horizontal", ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10.5, length=0, pad=3)


def comparison():
    fig = plt.figure(figsize=(12, 7.55))
    with np.load(FIELDS / "fig2_3_plot_arrays.npz") as data:
        for row, (label, unit, cmap, limits, err, spread) in enumerate(
            [
                ("Cooling", "K", "inferno", (-5, 65), 10, 18),
                ("Pressure change", "MPa", "RdBu_r", (-8, 8), 2.5, 3.5),
            ]
        ):
            key = f"figure{2 + row}_a_row1_"
            fe, pred, sd = [
                data[key + k] for k in ["fe_ensemble_mean", "geouno_ensemble_mean", "geouno_standard_deviation"]
            ]
            # Use the full signed error here, including the mean pressure bias.
            diff = pred - fe
            assert np.max(np.abs(diff)) <= err and 0 <= sd.min() <= sd.max() <= spread
            assert min(fe.min(), pred.min()) >= limits[0] and max(fe.max(), pred.max()) <= limits[1]
            y = 0.572 - 0.472 * row
            fig.text(0.031, y + 0.329, f"{label} ({unit})", weight="bold", fontsize=16)
            for i, (arr, palette, bounds) in enumerate(
                [(fe, cmap, limits), (pred, cmap, limits), (diff, "RdBu_r", (-err, err)), (sd, "viridis", (0, spread))]
            ):
                x = 0.025 + i * 0.24
                ax, im = heatmap(fig, (x, y, 0.226, 0.30), arr, palette, *bounds)
                if not row:
                    ax.set_title(["FE mean", "GeoUNO mean", "GeoUNO − FE", "GeoUNO SD"][i], pad=39, fontsize=14)
                if i == 1:
                    bar(fig, im, (0.046, y - 0.032, 0.423, 0.014), [limits[0], sum(limits) / 2, limits[1]])
                if i >= 2:
                    bar(fig, im, (x + 0.026, y - 0.032, 0.174, 0.014), [bounds[0], sum(bounds) / 2, bounds[1]])
    save(fig, "forecasts")


def reconstruction():
    fig = plt.figure(figsize=(12, 3.55))
    with np.load(FIELDS / "fig5_fields_and_pressure_members.npz") as f:
        for i, (key, label) in enumerate(
            [("prior", "Prior"), ("static_prior", "Local data"), ("esmda", "ES-MDA"), ("truth", "FE input")]
        ):
            field = f[key + "_log10_permeability"]
            assert -16.5 <= field.min() <= field.max() <= -10.0
            ax, im = heatmap(fig, (0.018 + 0.244 * i, 0.225, 0.232, 0.634), field, LAND, -16.5, -10)
            ax.set_title(label, fontsize=14, pad=9)
        bar(fig, im, (0.397, 0.116, 0.385, 0.037), [-16, -14, -12, -10])
        fig.text(0.355, 0.129, r"$\log_{10}(k\,/\,\mathrm{m}^2)$", ha="right", va="center", fontsize=13)
    save(fig, "permeability")


def standard_axes(ax, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d6e1e3", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3)


def design():
    with np.load(FIELDS / "fig4_location_group_0.npz") as f:
        pos, fe, pred = f["pos"], f["fe_op_p90"], f["up_op_p90"]
    best = pred.argmin()
    assert len(pos) == 45 and best == fe.argmin()
    fig = plt.figure(figsize=(12, 4.35))
    a = fig.add_axes((0.084, 0.169, 0.32, 0.684))
    dots = a.scatter(*pos.T, c=pred, s=163, cmap="magma_r", edgecolors="#374d57", linewidths=0.65)
    a.scatter(*pos[best], facecolors="none", edgecolors=GREEN, linewidth=2.5, s=375)
    a.set(xlim=(-215, 215), ylim=(-35, 395), xticks=[-180, -90, 0, 90, 180], yticks=[0, 90, 180, 270, 360])
    a.set_aspect("equal")
    standard_axes(a, "Horizontal position (m)", "Vertical position (m)")
    a.set_title("Candidate producers", fontsize=14, pad=13, weight="bold")
    cb = fig.colorbar(dots, cax=fig.add_axes((0.405, 0.19, 0.012, 0.64)))
    cb.outline.set_visible(False)
    cb.set_label("GeoUNO P90 (MPa)", labelpad=8)
    b = fig.add_axes((0.61, 0.169, 0.355, 0.684))
    b.plot([-8, 34], [-8, 34], ls="--", color=MUTED, lw=1.3)
    b.scatter(fe, pred, c=pred, s=62, cmap="magma_r", edgecolors=INK, linewidths=0.5)
    b.scatter(fe[best], pred[best], s=234, facecolors="none", edgecolors=GREEN, linewidth=2.3)
    b.set(xlim=(-8, 34), ylim=(-8, 34), xticks=[-5, 5, 15, 25, 30], yticks=[-5, 5, 15, 25, 30])
    b.annotate(
        "Shared minimum",
        (fe[best], pred[best]),
        (6, -3),
        color=GREEN,
        arrowprops=dict(arrowstyle="-", color=GREEN, shrinkB=10),
    )
    standard_axes(b, "FE P90 (MPa)", "GeoUNO P90 (MPa)")
    b.set_title("Injector pressure change", fontsize=14, pad=13, weight="bold")
    save(fig, "well-design")


def monitoring():
    with (FIELDS / "fig6_budget_curves.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["access_family"] == "multiwell"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.24), sharex=True)
    fig.subplots_adjust(left=0.083, right=0.975, wspace=0.18, bottom=0.176, top=0.779)
    for ax, channel in zip(axes, ["temperature", "pressure"]):
        for rule, color, name in [("opt", GREEN, "Uncertainty-guided"), ("space", RED, "Space-filling")]:
            group = sorted(
                [r for r in rows if r["placement_rule"] == rule and r["channel"] == channel],
                key=lambda r: int(r["locations"]),
            )
            x, y, low, high = [
                np.array([float(r[key]) for r in group])
                for key in ("locations", "mean_rmse_ratio", "bootstrap_p025", "bootstrap_p975")
            ]
            assert len(x) == len(set(x)) and len(x) > 1 and np.all(low <= y) and np.all(y <= high)
            ax.fill_between(x, low, high, color=color, alpha=0.14, lw=0)
            ax.plot(x, y, color=color, marker="o" if rule == "opt" else "^", ms=5, lw=2, label=name)
        standard_axes(ax, "Monitoring locations", "Mean RMSE ratio" if ax == axes[0] else "")
        ax.set_title(channel.capitalize(), fontsize=14, weight="bold", pad=9)
        ax.set_xticks([2, 5, 9, 13, 17, 25, 33])
        ax.set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", frameon=False, ncol=2, fontsize=12)
    save(fig, "budgets")


def storage():
    with np.load(DATA / "final_model_20261015/co2_visualization.npz") as fields:
        assert fields["cases"][1] == 409 and fields["shown_indices"][2] == 23
        mask = fields["mask"][1]
        ref, pred = [
            np.ma.array(fields[key][1, 2], mask=np.broadcast_to(~mask, (2, *mask.shape)))
            for key in ("truth", "prediction")
        ]
    active = mask.any(axis=1)
    fig = plt.figure(figsize=(12, 5.05))
    for i, (quantity, cmap, low, high, bound) in enumerate(
        [("Gas saturation", "inferno", -0.05, 1.05, 0.18), ("Pressure change (bar)", "Blues", -1, 55, 2.1)]
    ):
        fe, model = ref[i, active], pred[i, active]
        assert low <= min(fe.min(), model.min()) and max(fe.max(), model.max()) <= high
        assert np.abs(model - fe).max() <= bound
        y = 0.60 - 0.47 * i
        fig.text(0.024, y + 0.30, quantity, fontsize=14, weight="bold")
        for j, (arr, title) in enumerate(zip((fe, model, model - fe), ("Reference", "GeoUNO", "GeoUNO − reference"))):
            x = 0.024 + 0.323 * j
            ax = fig.add_axes([x, y, 0.306, 0.208])
            im = ax.imshow(
                arr,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                cmap=cmap if j < 2 else "RdBu_r",
                vmin=low if j < 2 else -bound,
                vmax=high if j < 2 else bound,
            )
            ax.set_title(title, pad=6, fontsize=12)
            ax.axis("off")
            if j == 1:
                bar(fig, im, [0.045, y - 0.051, 0.585, 0.021], [0, 0.5, 1] if i == 0 else [0, 25, 50])
            if j == 2:
                bar(fig, im, [x + 0.025, y - 0.051, 0.256, 0.021], [-bound, 0, bound])
    save(fig, "storage")


def main():
    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11.5,
            "axes.labelsize": 12.5,
            "figure.facecolor": "white",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": MUTED,
        }
    ):
        OUT.mkdir(exist_ok=True, parents=True)
        for draw in (cover, comparison, design, reconstruction, monitoring, storage):
            draw()


if __name__ == "__main__":
    main()
