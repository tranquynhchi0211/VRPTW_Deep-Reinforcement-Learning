"""Plot native VRPTW routes for one evaluation instance."""
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def plot_routes(path, coords, label, solutions, show=False):
    available = [(row, routes) for row, routes in solutions if row["feasible"]]
    if not available:
        return
    size = (11, 9 if len(available) > 2 else 5)
    if show:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=size, layout="constrained")
        fig.canvas.manager.set_window_title(label)
    else:
        fig = Figure(figsize=size, layout="constrained")
        FigureCanvasAgg(fig)
    axes = fig.subplots((len(available) + 1) // 2, 2, squeeze=False, sharex=True, sharey=True)
    fig.suptitle(f"{label} · {len(coords) - 1} customers", fontsize=16)
    palette = colormaps["turbo"]
    for ax, (row, routes) in zip(axes.flat, available):
        for i, route in enumerate(routes):
            points = coords[[0, *route, 0]]
            color = palette(i / max(1, len(routes) - 1))
            ax.plot(*points.T, color=color, marker="o", markersize=2.7,
                    linewidth=1, label=f"R{i}")
        ax.scatter(*coords[0], c="black", marker="s", s=30, label="Depot", zorder=4)
        ax.set(xlabel="x", ylabel="y", aspect="equal",
               title=f"{row['method']}\nDistance {row['distance']:.2f} · {row['n_vehicles']} vehicles")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=6,
                  ncols=1 + len(routes) // 17)
    for ax in list(axes.flat)[len(available):]:
        ax.set_visible(False)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=145)
    if show:
        plt.show(block=False)
        fig.canvas.flush_events()
