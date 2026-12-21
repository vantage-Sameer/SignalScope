
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from core.dft import dft
from core.fft import fft

from core.spectral_analysis import (
    frequency_bins,
    one_sided_spectrum,
    window_values,
)

from visualization.spectral_analysis import (
    plot_dft_fft_comparison,
    plot_spectral_leakage,
    plot_window_comparison,
    plot_windowed_signal,
    plot_zero_padding_comparison,
)


st.set_page_config(
    page_title="Spectral Analysis Lab | SignalScope",
    page_icon="📈",
    layout="wide",
)

st.title("Spectral Analysis Lab")
st.caption(
    "Explore computational Fourier analysis, spectral leakage, "
    "windowing and zero-padding."
)


def show_figure(fig):
    """Display a Matplotlib figure and release it afterwards."""
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def benchmark_transforms(repetitions=5):
    """
    Benchmark direct DFT and iterative radix-2 FFT.

    Returns a DataFrame containing median execution times.
    """
    rng = np.random.default_rng(42)
    sizes = [8, 16, 32, 64, 128, 256]

    results = []

    for N in sizes:
        signal = rng.random(N) + 1j * rng.random(N)

        # Warm-up both implementations.
        dft(signal)
        fft(signal)

        dft_times = []
        fft_times = []

        for _ in range(repetitions):
            start = time.perf_counter()
            dft(signal)
            dft_times.append(time.perf_counter() - start)

            start = time.perf_counter()
            fft(signal)
            fft_times.append(time.perf_counter() - start)

        dft_median = float(np.median(dft_times))
        fft_median = float(np.median(fft_times))

        results.append({
            "N": N,
            "DFT time (ms)": dft_median * 1000,
            "FFT time (ms)": fft_median * 1000,
            "Speedup": dft_median / fft_median if fft_median > 0 else np.nan,
        })

    return pd.DataFrame(results)


tab_dft, tab_leakage, tab_window, tab_padding = st.tabs([
    "DFT vs FFT",
    "Spectral Leakage",
    "Windowing",
    "Zero-Padding",
])


# ============================================================
# TAB 1: DFT VS FFT
# ============================================================

with tab_dft:
    st.subheader("Direct DFT vs Radix-2 FFT")

    st.markdown(
        """
        Both algorithms calculate the same Discrete Fourier Transform.
        The difference is computational complexity:

        - Direct DFT: \(O(N^2)\)
        - Radix-2 FFT: \(O(N\\log_2 N)\)
        """
    )

    st.info(
        "This benchmark uses our own Python implementations of DFT and FFT. "
        "Execution times depend on your computer, Python environment and "
        "system load."
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        repetitions = st.selectbox(
            "Benchmark repetitions",
            [3, 5, 10],
            index=1,
        )

        run_benchmark = st.button(
            "Run benchmark",
            type="primary",
            use_container_width=True,
        )

    with col2:
        st.caption(
            "Input sizes: 8, 16, 32, 64, 128 and 256. "
            "The median execution time is reported."
        )

    if run_benchmark:
        with st.spinner("Benchmarking DFT and FFT..."):
            st.session_state["spectral_benchmark"] = benchmark_transforms(
                repetitions
            )

    if "spectral_benchmark" in st.session_state:
        results = st.session_state["spectral_benchmark"]

        st.divider()

        st.dataframe(
            results.style.format({
                "DFT time (ms)": "{:.5f}",
                "FFT time (ms)": "{:.5f}",
                "Speedup": "{:.2f}x",
            }),
            use_container_width=True,
            hide_index=True,
        )

        fig, ax = plt.subplots(figsize=(9, 4.5))

        ax.plot(
            results["N"],
            results["DFT time (ms)"],
            marker="o",
            label="Direct DFT",
        )

        ax.plot(
            results["N"],
            results["FFT time (ms)"],
            marker="o",
            label="Radix-2 FFT",
        )

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Input Length (N)")
        ax.set_ylabel("Median Execution Time (ms)")
        ax.set_title("DFT vs FFT Performance")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

        fig.tight_layout()
        show_figure(fig)

        fastest = results.loc[results["Speedup"].idxmax()]

        st.metric(
            "Largest observed speedup",
            f'{fastest["Speedup"]:.2f}x',
            f'N = {int(fastest["N"])}',
        )

        st.caption(
            "The speedup is an empirical measurement, not a fixed theoretical "
            "constant. Small transforms may be dominated by Python overhead."
        )

    else:
        st.caption("Run the benchmark to see the performance comparison.")

    st.divider()

    st.markdown("#### Verify numerical equivalence")

    N_compare = st.select_slider(
        "Comparison signal length",
        options=[8, 16, 32, 64, 128],
        value=32,
    )

    rng = np.random.default_rng(123)
    comparison_signal = rng.random(N_compare)

    direct_result = dft(comparison_signal)
    fast_result = fft(comparison_signal)

    error = float(np.max(np.abs(direct_result - fast_result)))

    col1, col2, col3 = st.columns(3)

    col1.metric("Signal length", N_compare)
    col2.metric("Maximum absolute error", f"{error:.2e}")
    col3.metric(
        "Numerically equivalent",
        "Yes" if np.allclose(direct_result, fast_result) else "No",
    )

    fig, ax = plot_dft_fft_comparison(
        direct_result,
        fast_result,
        sample_rate=1000,
    )
    show_figure(fig)


# ============================================================
# TAB 2: SPECTRAL LEAKAGE
# ============================================================

with tab_leakage:
    st.subheader("Spectral Leakage Explorer")

    st.markdown(
        """
        A finite-length signal is effectively observed through a window.
        When its sinusoidal frequency does not align with a DFT bin,
        its spectral energy spreads across neighbouring bins.
        """
    )

    N = 256
    sample_rate = 1024

    col1, col2 = st.columns([1, 2])

    with col1:
        frequency = st.slider(
            "Sinusoidal frequency (Hz)",
            min_value=4.0,
            max_value=500.0,
            value=42.0,
            step=0.25,
        )

        st.metric("Sampling frequency", f"{sample_rate} Hz")
        st.metric("Number of samples", N)
        st.metric("DFT bin spacing", f"{sample_rate / N:.2f} Hz")

    n = np.arange(N)
    signal = np.cos(2 * np.pi * frequency * n / sample_rate)

    bin_position = frequency * N / sample_rate
    nearest_bin = int(round(bin_position))
    bin_frequency = nearest_bin * sample_rate / N
    bin_offset = bin_position - nearest_bin

    with col2:
        st.metric(
            "Nearest DFT bin",
            nearest_bin,
            f"Bin frequency: {bin_frequency:.2f} Hz",
        )

        if np.isclose(bin_offset, 0, atol=1e-9):
            st.success(
                "This sinusoid is bin-centred. Its frequency aligns "
                "with a DFT frequency bin."
            )
        else:
            st.warning(
                f"Off-bin sinusoid: {bin_offset:.3f} bin offset. "
                "Spectral leakage will be visible."
            )

    st.markdown("#### Time-domain signal")

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(n, signal)
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Sinusoid at {frequency:.2f} Hz")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    show_figure(fig)

    st.markdown("#### Compare spectral leakage")

    fig, ax = plot_spectral_leakage(
        signal,
        sample_rate,
    )
    show_figure(fig)

    st.caption(
        "The rectangular window has a narrow main lobe but relatively "
        "high sidelobes. Hann and Hamming reduce sidelobes at the cost "
        "of a wider main lobe."
    )


# ============================================================
# TAB 3: WINDOWING
# ============================================================

with tab_window:
    st.subheader("Windowing Laboratory")

    st.markdown(
        """
        Windowing reduces the discontinuity introduced when a finite
        signal segment is treated as one period of a periodic sequence.
        Different windows produce different main-lobe and sidelobe trade-offs.
        """
    )

    N = 256
    sample_rate = 1024

    col1, col2 = st.columns([1, 2])

    with col1:
        window_name = st.selectbox(
            "Select window",
            ["rectangular", "hann", "hamming"],
            index=1,
        )

        frequency = st.slider(
            "Signal frequency (Hz)",
            min_value=4.0,
            max_value=500.0,
            value=42.0,
            step=0.25,
            key="window_frequency",
        )

    n = np.arange(N)
    signal = np.cos(2 * np.pi * frequency * n / sample_rate)

    with col2:
        selected_window = window_values(window_name, N)

        st.metric(
            "Coherent gain",
            f"{np.mean(selected_window):.4f}",
        )

        st.metric(
            "Window length",
            f"{N} samples",
        )

    st.markdown("#### Compare window shapes")

    fig, ax = plot_window_comparison(N)
    show_figure(fig)

    st.markdown("#### Original vs windowed signal")

    fig, ax = plot_windowed_signal(signal, window_name)
    show_figure(fig)

    st.markdown("#### Compare frequency-domain effects")

    fig, ax = plot_spectral_leakage(
        signal,
        sample_rate,
    )
    show_figure(fig)

    st.caption(
        "Coherent gain corrects the amplitude scaling for bin-centred "
        "sinusoids. It does not remove spectral leakage or guarantee "
        "accurate amplitude estimation for arbitrary off-bin frequencies."
    )


# ============================================================
# TAB 4: ZERO-PADDING
# ============================================================

with tab_padding:
    st.subheader("Zero-Padding Explorer")

    st.markdown(
        """
        Zero-padding extends a finite signal with zeros before computing
        its DFT. This samples the same underlying finite-record spectrum
        at more frequency points.
        """
    )

    N = 128
    sample_rate = 512

    col1, col2 = st.columns([1, 2])

    with col1:
        frequency = st.slider(
            "Sinusoidal frequency (Hz)",
            min_value=2.0,
            max_value=250.0,
            value=42.5,
            step=0.25,
            key="padding_frequency",
        )

        max_factor = st.selectbox(
            "Maximum zero-padding factor",
            [1, 2, 4, 8],
            index=3,
        )

    n = np.arange(N)
    signal = np.cos(2 * np.pi * frequency * n / sample_rate)

    fft_lengths = [
        N * factor
        for factor in [1, 2, 4, 8]
        if factor <= max_factor
    ]

    with col2:
        st.metric("Original samples", N)
        st.metric("Original observation duration", f"{N / sample_rate:.4f} s")
        st.metric("Original DFT bin spacing", f"{sample_rate / N:.2f} Hz")

    st.markdown("#### Frequency-domain comparison")

    fig, ax = plot_zero_padding_comparison(
        signal,
        sample_rate,
        fft_lengths,
    )
    show_figure(fig)

    st.markdown("#### Frequency grid")

    grid_data = []

    for length in fft_lengths:
        frequencies = frequency_bins(
            sample_rate,
            length,
            one_sided=True,
        )

        grid_data.append({
            "FFT length": length,
            "Frequency samples": len(frequencies),
            "Grid spacing (Hz)": sample_rate / length,
        })

    st.dataframe(
        pd.DataFrame(grid_data).style.format({
            "Grid spacing (Hz)": "{:.3f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "Zero-padding increases the density of frequency samples, "
        "but does not increase the observation duration or add new "
        "information. It does not improve the true resolving power "
        "of the original measurement."
    )
