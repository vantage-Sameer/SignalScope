
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from core.signals import Signal
from core.fourier import (
    continuous_fourier_transform,
    discrete_time_fourier_transform,
)
from core.fourier_series import (
    fourier_series_coefficients,
    reconstruct_fourier_series,
)
from visualization.time_domain import plot_signal
from visualization.frequency_domain import (
    plot_spectrum,
    plot_fourier_reconstruction,
    plot_harmonic_contributions,
)


st.set_page_config(
    page_title="Fourier Analysis Lab | SignalScope",
    page_icon="📊",
    layout="wide"
)

st.title("Fourier Analysis Lab")
st.caption(
    "Explore the relationship between time-domain signals "
    "and their frequency-domain representations."
)


# --------------------------------------------------
# TAB 1: FOURIER TRANSFORM EXPLORER
# --------------------------------------------------

transform_tab, series_tab, harmonic_tab = st.tabs([
    "Fourier Transform",
    "Fourier Series",
    "Harmonic Breakdown"
])


with transform_tab:

    st.subheader("Transform Explorer")

    domain = st.radio(
        "Signal domain",
        ["Continuous Time (CTFT)", "Discrete Time (DTFT)"],
        horizontal=True
    )

    is_continuous = domain == "Continuous Time (CTFT)"

    col1, col2 = st.columns(2)

    with col1:
        signal_type = st.selectbox(
            "Signal type",
            [
                "Sinusoid",
                "Exponential",
                "Rectangular Pulse",
                "Two-Tone Signal"
            ]
        )

    with col2:
        amplitude = st.slider(
            "Amplitude",
            0.5,
            5.0,
            1.0,
            0.5
        )

    if is_continuous:

        col1, col2, col3 = st.columns(3)

        with col1:
            frequency = st.slider(
                "Frequency (Hz)",
                0.5,
                10.0,
                2.0,
                0.5
            )

        with col2:
            duration = st.slider(
                "Observation duration (s)",
                1.0,
                10.0,
                4.0,
                0.5
            )

        with col3:
            samples = st.select_slider(
                "Time samples",
                options=[501, 1001, 1501, 2001],
                value=1001
            )

        t = np.linspace(
            -duration / 2,
            duration / 2,
            samples
        )

        if signal_type == "Sinusoid":
            values = amplitude * np.sin(2 * np.pi * frequency * t)

        elif signal_type == "Exponential":
            values = amplitude * np.exp(-2 * np.abs(t))

        elif signal_type == "Rectangular Pulse":
            values = amplitude * (np.abs(t) <= 0.5).astype(float)

        else:
            values = amplitude * (
                np.sin(2 * np.pi * frequency * t)
                + 0.5 * np.sin(2 * np.pi * 2 * frequency * t)
            )

        signal = Signal(
            t,
            values,
            "continuous",
            signal_type
        )

        col1, col2 = st.columns(2)

        with col1:
            max_omega = st.slider(
                "Maximum angular frequency (rad/s)",
                5.0,
                60.0,
                20.0,
                5.0
            )

        with col2:
            frequency_samples = st.select_slider(
                "Frequency resolution",
                options=[301, 501, 801, 1001],
                value=501
            )

        omega = np.linspace(
            -max_omega,
            max_omega,
            frequency_samples
        )

        spectrum = continuous_fourier_transform(
            signal,
            omega
        )

        frequency_label = "Angular Frequency (rad/s)"
        transform_name = "CTFT"

    else:

        col1, col2, col3 = st.columns(3)

        with col1:
            frequency = st.slider(
                "Frequency (cycles/sample)",
                0.05,
                0.45,
                0.15,
                0.05
            )

        with col2:
            sample_count = st.slider(
                "Number of samples",
                16,
                128,
                64,
                8
            )

        with col3:
            decay = st.slider(
                "Exponential decay",
                0.05,
                0.9,
                0.2,
                0.05
            )

        n = np.arange(-sample_count // 2, sample_count // 2)

        if signal_type == "Sinusoid":
            values = amplitude * np.sin(2 * np.pi * frequency * n)

        elif signal_type == "Exponential":
            values = amplitude * np.exp(-decay * np.abs(n))

        elif signal_type == "Rectangular Pulse":
            values = amplitude * (np.abs(n) <= 4).astype(float)

        else:
            values = amplitude * (
                np.sin(2 * np.pi * frequency * n)
                + 0.5 * np.sin(2 * np.pi * 2 * frequency * n)
            )

        signal = Signal(
            n,
            values,
            "discrete",
            signal_type
        )

        frequency_samples = st.select_slider(
            "Frequency resolution",
            options=[301, 501, 801, 1001],
            value=501
        )

        omega = np.linspace(
            -np.pi,
            np.pi,
            frequency_samples
        )

        spectrum = discrete_time_fourier_transform(
            signal,
            omega
        )

        frequency_label = "Angular Frequency (rad/sample)"
        transform_name = "DTFT"

    st.divider()

    st.subheader("Time-Domain Signal")

    fig, ax = plot_signal(signal)
    fig.set_size_inches(9, 3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader(f"{transform_name} Spectrum")

    fig, axes = plot_spectrum(
        omega,
        spectrum,
        frequency_label=frequency_label,
        title=f"{transform_name} Magnitude and Phase"
    )

    fig.set_size_inches(9, 5)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.caption(
        "The transform is calculated numerically over the observed "
        "finite signal window. The DTFT is evaluated directly, not "
        "approximated using an FFT."
    )


# --------------------------------------------------
# TAB 2: FOURIER SERIES EXPLORER
# --------------------------------------------------

with series_tab:

    st.subheader("Fourier Series Reconstruction")

    col1, col2, col3 = st.columns(3)

    with col1:
        waveform = st.selectbox(
            "Periodic waveform",
            ["Sine", "Square", "Triangle", "Sawtooth"]
        )

    with col2:
        period = st.slider(
            "Fundamental period (s)",
            1.0,
            5.0,
            2.0,
            0.5
        )

    with col3:
        num_harmonics = st.slider(
            "Number of harmonics",
            1,
            30,
            5
        )

    samples = 2001
    t = np.linspace(0, period, samples)

    phase = 2 * np.pi * t / period

    if waveform == "Sine":
        values = np.sin(phase)

    elif waveform == "Square":
        values = np.where(np.sin(phase) >= 0, 1.0, -1.0)

    elif waveform == "Triangle":
        values = (2 / np.pi) * np.arcsin(np.sin(phase))

    else:
        values = 2 * (t / period - np.floor(
            t / period + 0.5
        ))

    original = Signal(
        t,
        values,
        "continuous",
        waveform
    )

    harmonics, coefficients = fourier_series_coefficients(
        original,
        period,
        num_harmonics
    )

    reconstructed_values = reconstruct_fourier_series(
        t,
        harmonics,
        coefficients,
        period
    )

    reconstructed = Signal(
        t,
        np.real(reconstructed_values),
        "continuous",
        "Fourier Reconstruction"
    )

    fig, axes = plot_fourier_reconstruction(
        original,
        reconstructed
    )

    fig.set_size_inches(9, 5)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Harmonics included",
            num_harmonics
        )

    with col2:
        rmse = np.sqrt(
            np.mean(
                (original.values - reconstructed.values) ** 2
            )
        )

        st.metric(
            "Reconstruction RMSE",
            f"{rmse:.5f}"
        )

    st.subheader("Fourier Coefficients")

    coefficient_data = {
        "Harmonic k": harmonics,
        "Real part": coefficients.real,
        "Imaginary part": coefficients.imag,
        "Magnitude": np.abs(coefficients),
        "Phase (rad)": np.angle(coefficients)
    }

    st.dataframe(
        coefficient_data,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "The Fourier Series uses harmonics from -N to +N. "
        "At discontinuities, the reconstruction converges "
        "to the midpoint of the one-sided limits."
    )


# --------------------------------------------------
# TAB 3: HARMONIC BREAKDOWN
# --------------------------------------------------

with harmonic_tab:

    st.subheader("Understand Individual Harmonics")

    col1, col2 = st.columns(2)

    with col1:
        selected_waveform = st.selectbox(
            "Select waveform",
            ["Square", "Triangle", "Sawtooth"],
            key="harmonic_waveform"
        )

    with col2:
        selected_harmonics = st.slider(
            "Number of harmonics",
            1,
            15,
            5,
            key="harmonic_count"
        )

    period = 2.0
    t = np.linspace(0, period, 1201)
    phase = 2 * np.pi * t / period

    if selected_waveform == "Square":
        values = np.where(np.sin(phase) >= 0, 1.0, -1.0)

    elif selected_waveform == "Triangle":
        values = (2 / np.pi) * np.arcsin(np.sin(phase))

    else:
        values = 2 * (t / period - np.floor(
            t / period + 0.5
        ))

    signal = Signal(
        t,
        values,
        "continuous",
        selected_waveform
    )

    harmonics, coefficients = fourier_series_coefficients(
        signal,
        period,
        selected_harmonics
    )

    fig, axes = plot_harmonic_contributions(
        t,
        harmonics,
        coefficients,
        period
    )

    fig.set_size_inches(9, 6)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.info(
        "Observe how individual harmonics combine to construct "
        "the original periodic waveform. Increase the harmonic "
        "count to see how the reconstruction evolves."
    )
    
