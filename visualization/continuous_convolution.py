
import matplotlib.pyplot as plt
import numpy as np


def plot_continuous_convolution_step(
    x, shifted_h, product, output_time
):
    """
    Visualize one continuous-time convolution integral.
    """

    fig, axes = plt.subplots(
        3, 1,
        figsize=(11, 9),
        sharex=True
    )

    signals = [
        (x, "Input x(tau)"),
        (shifted_h, f"Shifted response h({output_time:g}-tau)"),
        (product, "Integrand x(tau)h(t-tau)")
    ]

    for ax, (signal, title) in zip(axes, signals):

        ax.plot(
            signal.axis,
            signal.values,
            linewidth=2
        )

        ax.fill_between(
            signal.axis,
            signal.values,
            0,
            alpha=0.2
        )

        ax.set_title(title)
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="black", linewidth=0.8)

    axes[-1].set_xlabel("Integration variable tau")

    fig.suptitle(
        f"Continuous Convolution at t = {output_time:g}",
        fontsize=14
    )

    fig.tight_layout()

    return fig, axes
