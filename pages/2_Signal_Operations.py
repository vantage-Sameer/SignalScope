
import streamlit as st
import matplotlib.pyplot as plt

from core.signals import (
    continuous_axis,
    discrete_axis,
    sinusoid,
    exponential,
    unit_step,
    unit_impulse,
    square_wave,
    triangular_wave,
)

from core.operations import (
    amplitude_scale,
    time_reverse,
    time_shift,
    time_scale,
)

from visualization.time_domain import plot_signal


st.set_page_config(
    page_title="SignalScope | Signal Operations",
    page_icon="📡",
    layout="wide",
)

st.title("📡 Signal Operations")
st.write(
    "Explore how mathematical transformations change "
    "the amplitude and time coordinates of signals."
)

st.divider()

# --------------------------------------------------
# 1. Signal configuration
# --------------------------------------------------

st.sidebar.header("Original Signal")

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
        "Start time", value=-2.0, step=0.5
    )
    stop = st.sidebar.number_input(
        "End time", value=2.0, step=0.5
    )
    num_samples = st.sidebar.slider(
        "Number of samples",
        min_value=100,
        max_value=3000,
        value=1000,
        step=100,
    )

    if start >= stop:
        st.error("End time must be greater than start time.")
        st.stop()

    axis = continuous_axis(start, stop, num_samples)

else:
    start = st.sidebar.number_input(
        "Starting index", value=-10, step=1
    )
    stop = st.sidebar.number_input(
        "Ending index", value=10, step=1
    )

    if start > stop:
        st.error("Ending index must not be smaller than starting index.")
        st.stop()

    axis = discrete_axis(int(start), int(stop))


# --------------------------------------------------
# 2. Signal parameters
# --------------------------------------------------

amplitude = 1.0
frequency = 1.0
phase = 0.0
exponent = 1.0
duty_cycle = 0.5

if signal_type in ["Sinusoid", "Square Wave", "Triangular Wave"]:
    amplitude = st.sidebar.number_input(
        "Amplitude", value=1.0, step=0.5
    )

    frequency_label = (
        "Frequency (Hz)"
        if domain == "continuous"
        else "Normalized frequency (cycles/sample)"
    )

    frequency = st.sidebar.number_input(
        frequency_label, value=0.5, step=0.1
    )

if signal_type == "Sinusoid":
    phase = st.sidebar.number_input(
        "Phase (radians)", value=0.0, step=0.1
    )

if signal_type == "Exponential":
    amplitude = st.sidebar.number_input(
        "Amplitude", value=1.0, step=0.5
    )
    exponent = st.sidebar.number_input(
        "Exponent coefficient", value=1.0, step=0.5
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
# 3. Generate original signal
# --------------------------------------------------

try:
    if signal_type == "Sinusoid":
        original = sinusoid(
            axis, amplitude, frequency, phase, domain
        )

    elif signal_type == "Exponential":
        original = exponential(
            axis, amplitude, exponent, domain
        )

    elif signal_type == "Unit Step":
        original = unit_step(axis, domain)

    elif signal_type == "Unit Impulse":
        original = unit_impulse(axis)

    elif signal_type == "Square Wave":
        original = square_wave(
            axis, amplitude, frequency, duty_cycle, domain
        )

    else:
        original = triangular_wave(
            axis, amplitude, frequency, domain
        )

except (ValueError, OverflowError) as error:
    st.error(f"Unable to generate signal: {error}")
    st.stop()


# --------------------------------------------------
# 4. Transformation configuration
# --------------------------------------------------

st.header("Transformation")

available_operations = [
    "Amplitude Scaling",
    "Time Reversal",
    "Time Shifting",
]

if domain == "continuous":
    available_operations.append("Time Scaling")

operation = st.selectbox(
    "Choose an operation",
    available_operations,
)

parameter = None

if operation == "Amplitude Scaling":
    parameter = st.number_input(
        "Amplitude scaling factor",
        value=2.0,
        step=0.5,
    )

elif operation == "Time Shifting":
    if domain == "discrete":
        parameter = st.number_input(
            "Shift in samples",
            value=2,
            step=1,
        )
    else:
        parameter = st.number_input(
            "Time shift",
            value=1.0,
            step=0.5,
        )

elif operation == "Time Scaling":
    parameter = st.number_input(
        "Time scaling factor (non-zero)",
        min_value=-10.0,
        max_value=10.0,
        value=2.0,
        step=0.5,
    )

st.divider()


# --------------------------------------------------
# 5. Apply transformation
# --------------------------------------------------

try:
    if operation == "Amplitude Scaling":
        transformed = amplitude_scale(original, parameter)
        equation = f"y(t) = {parameter} x(t)"

    elif operation == "Time Reversal":
        transformed = time_reverse(original)
        equation = "y(t) = x(-t)"

    elif operation == "Time Shifting":
        transformed = time_shift(original, parameter)

        if parameter >= 0:
            equation = f"y(t) = x(t - {parameter})"
        else:
            equation = f"y(t) = x(t + {abs(parameter)})"

    else:
        transformed = time_scale(original, parameter)
        equation = f"y(t) = x({parameter}t)"

except (ValueError, OverflowError) as error:
    st.error(f"Unable to apply transformation: {error}")
    st.stop()


# --------------------------------------------------
# 6. Display equation and plots
# --------------------------------------------------

st.subheader("Mathematical Representation")
st.latex(equation)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Original Signal")
    fig1, ax1 = plot_signal(original)
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

with col2:
    st.subheader("Transformed Signal")
    fig2, ax2 = plot_signal(transformed)
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)


# --------------------------------------------------
# 7. Signal comparison
# --------------------------------------------------

st.divider()
st.subheader("Signal Comparison")

metric1, metric2, metric3 = st.columns(3)

metric1.metric(
    "Original maximum",
    f"{original.values.max():.4f}",
)

metric2.metric(
    "Transformed maximum",
    f"{transformed.values.max():.4f}",
)

metric3.metric(
    "Original samples",
    len(original),
)

st.caption(
    "Note: These transformations operate on the finite set of "
    "observed samples. They do not reconstruct unobserved portions "
    "of a continuous-time signal."
)
