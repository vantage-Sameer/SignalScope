
import matplotlib.pyplot as plt
import streamlit as st

from core.signals import (
    continuous_axis,
    discrete_axis,
    exponential,
    sinusoid,
    square_wave,
    triangular_wave,
    unit_impulse,
    unit_step,
)
from visualization.time_domain import plot_signal

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="SignalScope | Signal Studio",
    page_icon="📡",
    layout="wide",
)

st.title("📡 SignalScope")
st.subheader("Signal Studio")

st.write(
    "Generate, explore and visualize continuous-time "
    "and discrete-time signals."
)

st.divider()


# --------------------------------------------------
# Sidebar controls
# --------------------------------------------------

st.sidebar.header("Signal Configuration")

signal_type = st.sidebar.selectbox(
    "Select signal",
    [
        "Sinusoid",
        "Exponential",
        "Unit Step",
        "Unit Impulse",
        "Square Wave",
        "Triangular Wave",
    ],
)

domain = st.sidebar.selectbox(
    "Signal domain",
    ["continuous", "discrete"],
    disabled=(signal_type == "Unit Impulse"),
)

st.sidebar.subheader("Observation Range")

if domain == "continuous":

    start = st.sidebar.number_input(
        "Start time",
        value=-1.0,
        step=0.5,
    )

    stop = st.sidebar.number_input(
        "End time",
        value=1.0,
        step=0.5,
    )

    num_samples = st.sidebar.slider(
        "Number of samples",
        min_value=100,
        max_value=5000,
        value=1000,
        step=100,
    )

    if start >= stop:
        st.error("End time must be greater than start time.")
        st.stop()

    axis = continuous_axis(start, stop, num_samples)

else:

    start = st.sidebar.number_input(
        "Starting index",
        value=-10,
        step=1,
    )

    stop = st.sidebar.number_input(
        "Ending index",
        value=10,
        step=1,
    )

    if start > stop:
        st.error("Ending index must not be smaller than starting index.")
        st.stop()

    axis = discrete_axis(int(start), int(stop))


# --------------------------------------------------
# Signal-specific parameters
# --------------------------------------------------

amplitude = 1.0
frequency = 1.0
phase = 0.0
exponent = 1.0
duty_cycle = 0.5

if signal_type in ["Sinusoid", "Square Wave", "Triangular Wave"]:

    amplitude = st.sidebar.number_input(
        "Amplitude",
        value=1.0,
        step=0.5,
    )

    frequency = st.sidebar.number_input(
        "Frequency (Hz or cycles/sample)",
        min_value=0.0,
        value=1.0,
        step=0.5,
    )

if signal_type == "Sinusoid":

    phase = st.sidebar.number_input(
        "Phase (radians)",
        value=0.0,
        step=0.1,
    )

if signal_type == "Exponential":

    amplitude = st.sidebar.number_input(
        "Amplitude",
        value=1.0,
        step=0.5,
    )

    exponent = st.sidebar.number_input(
        "Exponent coefficient",
        value=1.0,
        step=0.5,
    )

if signal_type == "Square Wave":

    duty_cycle = st.sidebar.slider(
        "Duty cycle",
        min_value=0.05,
        max_value=0.95,
        value=0.5,
        step=0.05,
    )


# --------------------------------------------------
# Generate signal
# --------------------------------------------------

try:

    if signal_type == "Sinusoid":

        signal = sinusoid(
            axis,
            amplitude,
            frequency,
            phase,
            domain,
        )

    elif signal_type == "Exponential":

        signal = exponential(
            axis,
            amplitude,
            exponent,
            domain,
        )

    elif signal_type == "Unit Step":

        signal = unit_step(axis, domain)

    elif signal_type == "Unit Impulse":

        signal = unit_impulse(axis)

    elif signal_type == "Square Wave":

        signal = square_wave(
            axis,
            amplitude,
            frequency,
            duty_cycle,
            domain,
        )

    elif signal_type == "Triangular Wave":

        signal = triangular_wave(
            axis,
            amplitude,
            frequency,
            domain,
        )

except (ValueError, OverflowError) as error:

    st.error(f"Unable to generate signal: {error}")
    st.stop()


# --------------------------------------------------
# Visualization
# --------------------------------------------------

st.header(f"{signal.name}")

fig, ax = plot_signal(signal)

st.pyplot(fig, use_container_width=True)

plt.close(fig)


# --------------------------------------------------
# Signal information
# --------------------------------------------------

st.divider()

st.subheader("Signal Information")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Domain", signal.domain.capitalize())
col2.metric("Number of samples", len(signal))
col3.metric("Maximum amplitude", f"{signal.values.max():.4f}")
col4.metric("Minimum amplitude", f"{signal.values.min():.4f}")
