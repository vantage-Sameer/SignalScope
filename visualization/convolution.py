
import matplotlib.pyplot as plt
import numpy as np


def plot_convolution_step(x, shifted_h, product, output_index):
    """
    Visualize one discrete-time convolution step,
    highlighting samples where both signals are nonzero.
    """

    fig, axes = plt.subplots(
        3, 1,
        figsize=(11, 9),
        sharex=True
    )

    overlap = (x.values != 0) & (shifted_h.values != 0)

    signals = [
        (x, "Input x[k]"),
        (shifted_h, f"Flipped and shifted h[{output_index}-k]"),
        (product, "Product x[k]h[n-k]")
    ]

    for ax, (signal, title) in zip(axes, signals):

        ax.stem(
            signal.axis,
            signal.values,
            basefmt=" "
        )

        # Highlight overlapping sample locations.
        if signal is x or signal is shifted_h:
            ax.scatter(
                signal.axis[overlap],
                signal.values[overlap],
                s=65,
                zorder=3,
                label="Overlap"
            )

        ax.set_title(title)
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="black", linewidth=0.8)

    axes[-1].set_xlabel("Index k")

    fig.suptitle(
        f"Discrete Convolution at n = {output_index}",
        fontsize=14
    )

    axes[0].legend()
    fig.tight_layout()

    return fig, axes
