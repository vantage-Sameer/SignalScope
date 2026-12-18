
import matplotlib.pyplot as plt

from core.signals import Signal


def plot_signal(signal: Signal, ax=None):
    """
    Plot a Signal object in the time domain.

    Continuous-time signals use line plots.
    Discrete-time signals use stem plots.

    Returns
    -------
    fig, ax : Matplotlib figure and axes
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.figure

    if signal.domain == "continuous":
        ax.plot(
            signal.axis,
            signal.values,
            linewidth=2,
            label=signal.name
        )

        ax.set_xlabel("Time (t)")

        ax.set_ylabel("Amplitude x(t)")

    elif signal.domain == "discrete":
        ax.stem(
            signal.axis,
            signal.values,
            linefmt="C0-",
            markerfmt="C0o",
            basefmt="k-",
            label=signal.name
        )

        ax.set_xlabel("Sample index (n)")

        ax.set_ylabel("Amplitude x[n]")

    else:
        raise ValueError("Unsupported signal domain.")

    ax.set_title(signal.name)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    return fig, ax
