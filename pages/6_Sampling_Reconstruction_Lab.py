import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from core.signals import Signal
from core.sampling import (
    sample_signal,
    nyquist_frequency,
    nyquist_rate,
    is_adequately_sampled,
    aliased_frequency,
)
from core.reconstruction import reconstruct_signal

from visualization.sampling import (
    plot_sampling_comparison,
    plot_sampling_rate_comparison,
    plot_aliasing_comparison,
)
from visualization.reconstruction import (
    plot_reconstruction_comparison,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Sampling & Reconstruction Lab | SignalScope",
    page_icon="📡",
    layout="wide",
)

st.title("Sampling & Reconstruction Lab")
st.caption(
    "Explore the sampling theorem, aliasing and ideal "
    "reconstruction through interactive experiments."
)


def show_figure(fig):
    """Display a Matplotlib figure and release it afterwards."""
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ============================================================
# SHARED SIGNAL CONFIGURATION
# ============================================================

st.subheader("Signal Configuration")

st.caption(
    "Configure one continuous-time signal and investigate how "
    "different sampling rates affect its representation."
)

col1, col2, col3 = st.columns(3)

with col1:
    signal_type = st.selectbox(
        "Signal type",
        ["Sinusoid", "Two-tone signal"],
    )

with col2:
    amplitude = st.slider(
        "Amplitude",
        min_value=0.5,
        max_value=5.0,
        value=1.0,
        step=0.5,
    )

with col3:
    duration = st.slider(
        "Observation duration (s)",
        min_value=0.5,
        max_value=4.0,
        value=1.0,
        step=0.5,
    )

col1, col2, col3 = st.columns(3)

with col1:
    frequency_1 = st.slider(
        "Frequency 1 (Hz)",
        min_value=1.0,
        max_value=20.0,
        value=5.0,
        step=0.5,
    )

with col2:
    if signal_type == "Two-tone signal":
        frequency_2 = st.slider(
            "Frequency 2 (Hz)",
            min_value=2.0,
            max_value=30.0,
            value=12.0,
            step=0.5,
        )
    else:
        frequency_2 = None
        st.metric("Frequency components", "1")

with col3:
    sampling_frequency = st.slider(
        "Sampling frequency (Hz)",
        min_value=4.0,
        max_value=100.0,
        value=32.0,
        step=1.0,
    )


# Generate a finite numerical representation of the continuous signal.
time_axis = np.linspace(
    -duration / 2,
    duration / 2,
    4001,
)

if signal_type == "Sinusoid":
    signal_values = amplitude * np.sin(
        2 * np.pi * frequency_1 * time_axis
    )

    maximum_frequency = frequency_1

else:
    signal_values = amplitude * (
        np.sin(2 * np.pi * frequency_1 * time_axis)
        + 0.5 * np.sin(2 * np.pi * frequency_2 * time_axis)
    )

    maximum_frequency = max(frequency_1, frequency_2)


continuous_signal = Signal(
    axis=time_axis,
    values=signal_values,
    domain="continuous",
    name=signal_type,
)

sampled_signal = sample_signal(
    continuous_signal,
    sampling_frequency,
)

sampling_period = 1.0 / sampling_frequency

st.divider()


# ============================================================
# SHARED SIGNAL METRICS
# ============================================================

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "Sampling frequency",
    f"{sampling_frequency:.1f} Hz",
)

metric2.metric(
    "Sampling period",
    f"{sampling_period:.4f} s",
)

metric3.metric(
    "Nyquist frequency",
    f"{nyquist_frequency(sampling_frequency):.1f} Hz",
)

metric4.metric(
    "Number of samples",
    len(sampled_signal),
)

st.divider()


# ============================================================
# TABS
# ============================================================

tab_sampling, tab_nyquist, tab_reconstruction, tab_comparison = st.tabs([
    "Sampling Explorer",
    "Nyquist & Aliasing",
    "Reconstruction Studio",
    "Sampling Rate Comparison",
])


# ============================================================
# TAB 1: SAMPLING EXPLORER
# ============================================================

with tab_sampling:

    st.subheader("Continuous-Time vs Sampled Signal")

    st.markdown(
        """
        Sampling converts a continuous-time signal into a
        discrete-time sequence by measuring its amplitude at
        uniformly spaced time instants.

        The sampling period and sampling frequency are related by:

        \\[
        T_s = \\frac{1}{f_s}
        \\]
        """
    )

    col1, col2 = st.columns([1, 2])

    with col1:

        st.markdown("#### Sampling parameters")

        st.metric(
            "Sampling frequency",
            f"{sampling_frequency:.2f} Hz",
        )

        st.metric(
            "Sampling period",
            f"{sampling_period:.5f} s",
        )

        st.metric(
            "Samples obtained",
            len(sampled_signal),
        )

        st.markdown("#### Sample values")

        sample_data = {
            "Index (n)": sampled_signal.axis,
            "Time (s)": sampled_signal.axis / sampling_frequency,
            "Amplitude": sampled_signal.values,
        }

        st.dataframe(
            sample_data,
            use_container_width=True,
            hide_index=True,
            height=260,
        )

    with col2:

        st.markdown("#### Sampling visualization")

        fig, ax = plot_sampling_comparison(
            continuous_signal,
            sampled_signal,
            sampling_frequency,
        )

        fig.set_size_inches(9, 4.5)
        show_figure(fig)

    st.info(
        "The continuous curve is represented numerically using a "
        "finite set of points. Sampling values between those points "
        "are estimated using linear interpolation."
    )


# ============================================================
# TAB 2: NYQUIST THEOREM AND ALIASING
# ============================================================

with tab_nyquist:

    st.subheader("Nyquist Criterion")

    st.markdown(
        """
        For a band-limited signal with maximum frequency component
        \\(f_{max}\\), the theoretical Nyquist sampling condition is:

        \\[
        f_s \\geq 2f_{max}
        \\]

        The corresponding Nyquist frequency is:

        \\[
        f_N = \\frac{f_s}{2}
        \\]
        """
    )

    required_rate = nyquist_rate(maximum_frequency)

    adequately_sampled = is_adequately_sampled(
        sampling_frequency,
        maximum_frequency,
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Maximum signal frequency",
        f"{maximum_frequency:.2f} Hz",
    )

    col2.metric(
        "Minimum theoretical sampling rate",
        f"{required_rate:.2f} Hz",
    )

    col3.metric(
        "Actual sampling rate",
        f"{sampling_frequency:.2f} Hz",
    )

    if adequately_sampled:
        st.success(
            "The selected sampling frequency satisfies the "
            "theoretical Nyquist rate condition."
        )
    else:
        st.warning(
            "The selected sampling frequency is below the theoretical "
            "Nyquist rate. Frequency components may alias."
        )

    st.caption(
        "The Nyquist condition assumes a band-limited signal. "
        "In practical systems, sampling above the theoretical boundary "
        "is preferable."
    )

    st.divider()

    st.subheader("Aliasing Explorer")

    st.markdown(
        """
        Aliasing occurs when different continuous-time frequencies
        produce indistinguishable sampled sequences.

        For a sinusoidal frequency \\(f\\), the folded alias frequency
        lies between zero and the Nyquist frequency.
        """
    )

    col1, col2 = st.columns([1, 2])

    with col1:

        alias_frequency_input = st.slider(
            "Input sinusoidal frequency (Hz)",
            min_value=1.0,
            max_value=100.0,
            value=25.0,
            step=0.5,
        )

        alias_frequency = aliased_frequency(
            alias_frequency_input,
            sampling_frequency,
        )

        st.metric(
            "Sampling frequency",
            f"{sampling_frequency:.2f} Hz",
        )

        st.metric(
            "Nyquist frequency",
            f"{nyquist_frequency(sampling_frequency):.2f} Hz",
        )

        st.metric(
            "Folded alias frequency",
            f"{alias_frequency:.2f} Hz",
        )

        if alias_frequency_input > nyquist_frequency(sampling_frequency):
            st.warning(
                "The input frequency exceeds the Nyquist frequency "
                "and folds into a lower frequency."
            )
        else:
            st.success(
                "The input frequency lies within the Nyquist interval."
            )

    with col2:

        fig, axes = plot_aliasing_comparison(
            alias_frequency_input,
            sampling_frequency,
        )

        fig.set_size_inches(9, 5)
        show_figure(fig)

    st.caption(
        "The comparison uses cosine signals with zero phase. "
        "The displayed folded frequency describes the alias frequency; "
        "for arbitrary sinusoidal phase, the phase relationship may "
        "also change during frequency folding."
    )


# ============================================================
# TAB 3: RECONSTRUCTION STUDIO
# ============================================================

with tab_reconstruction:

    st.subheader("Ideal Sinc Reconstruction")

    st.markdown(
        """
        Under ideal band-limited sampling assumptions, a continuous-time
        signal can be reconstructed from its samples using sinc
        interpolation:

        \\[
        x_r(t) =
        \\sum_{n=-\\infty}^{\\infty}
        x[n]\\,\\operatorname{sinc}
        \\left(\\frac{t-nT_s}{T_s}\\right)
        \\]

        Here, we use the available finite sample record to approximate
        this reconstruction.
        """
    )

    reconstructed_signal = reconstruct_signal(
        sampled_signal,
        sampling_frequency,
        continuous_signal.axis,
    )

    reconstruction_error = (
        continuous_signal.values - reconstructed_signal.values
    )

    rmse = float(
        np.sqrt(np.mean(reconstruction_error ** 2))
    )

    maximum_error = float(
        np.max(np.abs(reconstruction_error))
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Reconstruction RMSE",
        f"{rmse:.5f}",
    )

    col2.metric(
        "Maximum absolute error",
        f"{maximum_error:.5f}",
    )

    col3.metric(
        "Available samples",
        len(sampled_signal),
    )

    st.divider()

    st.markdown("#### Original vs reconstructed signal")

    fig, axes = plot_reconstruction_comparison(
        continuous_signal,
        sampled_signal,
        reconstructed_signal,
        sampling_frequency,
    )

    fig.set_size_inches(10, 6)
    show_figure(fig)

    st.markdown("#### Reconstruction error")

    error_figure, error_ax = plt.subplots(figsize=(9, 3))

    error_ax.plot(
        continuous_signal.axis,
        reconstruction_error,
        label="Reconstruction error",
    )

    error_ax.axhline(0, linestyle="--", alpha=0.6)

    error_ax.set_xlabel("Time (s)")
    error_ax.set_ylabel("Error")
    error_ax.set_title("Original Signal - Reconstructed Signal")
    error_ax.grid(True, alpha=0.3)
    error_ax.legend()

    error_figure.tight_layout()
    show_figure(error_figure)

    st.info(
        "This is a finite-sum approximation to ideal sinc reconstruction. "
        "Because only a finite number of samples are available, boundary "
        "effects and reconstruction error are expected. Perfect "
        "reconstruction requires the appropriate band-limiting assumptions "
        "and an ideal infinite sample sequence."
    )


# ============================================================
# TAB 4: SAMPLING RATE COMPARISON
# ============================================================

with tab_comparison:

    st.subheader("Compare Different Sampling Frequencies")

    st.markdown(
        """
        Investigate how the same continuous-time signal is represented
        at different sampling rates.

        Lower sampling rates provide fewer samples and may fail to
        represent the signal's highest frequency components.
        """
    )

    selected_rates = st.multiselect(
        "Select sampling frequencies (Hz)",
        options=[8.0, 12.0, 16.0, 20.0, 32.0, 48.0, 64.0, 80.0],
        default=[12.0, 32.0, 64.0],
    )

    if len(selected_rates) < 2:

        st.warning(
            "Select at least two sampling frequencies to compare them."
        )

    else:

        fig, axes = plot_sampling_rate_comparison(
            continuous_signal,
            selected_rates,
        )

        fig.set_size_inches(10, 3.2 * len(selected_rates))
        show_figure(fig)

        st.markdown("#### Sampling rate summary")

        comparison_data = []

        for rate in selected_rates:

            sampled = sample_signal(
                continuous_signal,
                rate,
            )

            rate_nyquist = nyquist_frequency(rate)

            comparison_data.append({
                "Sampling rate (Hz)": rate,
                "Nyquist frequency (Hz)": rate_nyquist,
                "Number of samples": len(sampled),
                "Nyquist condition": (
                    "Satisfied"
                    if is_adequately_sampled(rate, maximum_frequency)
                    else "Not satisfied"
                ),
            })

        st.dataframe(
            comparison_data,
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "The comparison uses the same finite continuous-time signal "
        "representation for every sampling frequency."
    )