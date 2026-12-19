
import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from core.convolution import continuous_convolution_at_time, convolution_at_index
from core.lti_system import LTISystem
from core.signals import (
    Signal,
    continuous_axis,
    discrete_axis,
    exponential,
    sinusoid,
    unit_step,
)
from visualization.continuous_convolution import(
    plot_continuous_convolution_step
)

from visualization.convolution import plot_convolution_step
from visualization.time_domain import plot_signal

st.set_page_config(
    page_title="LTI Systems & Convolution Lab",
    page_icon="⚙️",
    layout="wide",
)

st.title("LTI Systems & Convolution Lab")
st.write(
    "Explore Linear Time-Invariant systems through their impulse "
    "responses and convolution."
)

st.sidebar.header("Signal Configuration")

domain_label = st.sidebar.selectbox(
    "Signal domain",
    ["Discrete-time", "Continuous-time"],
)

domain = "discrete" if domain_label == "Discrete-time" else "continuous"

if domain == "discrete":
    start = st.sidebar.number_input("Start index", value=-5, step=1)
    stop = st.sidebar.number_input("End index", value=10, step=1)

    if start >= stop:
        st.error("End index must be greater than start index.")
        st.stop()

    axis = discrete_axis(int(start), int(stop))

else:
    start = st.sidebar.number_input(
        "Start time (s)", value=-2.0, step=0.5
    )
    stop = st.sidebar.number_input(
        "End time (s)", value=3.0, step=0.5
    )
    samples = st.sidebar.slider("Number of samples", 100, 2000, 500)

    if start >= stop:
        st.error("End time must be greater than start time.")
        st.stop()

    axis = continuous_axis(start, stop, samples)


st.header("1. Define the Input Signal")

input_type = st.selectbox(
    "Input signal x",
    ["Sinusoid", "Unit Step", "Exponential"],
)

if input_type == "Sinusoid":
    amplitude = st.slider("Input amplitude", 0.1, 5.0, 1.0)
    frequency = st.slider("Input frequency", 0.1, 5.0, 1.0)
    phase = st.slider(
        "Input phase (radians)", 0.0, 6.28, 0.0
    )
    x = sinusoid(
        axis,
        amplitude=amplitude,
        frequency=frequency,
        phase=phase,
        domain=domain,
    )

elif input_type == "Unit Step":
    x = unit_step(axis, domain=domain)

else:
    rate = st.slider("Exponential rate", -2.0, 2.0, 1.0)
    x = exponential(axis, rate=rate, domain=domain)


st.header("2. Define the Impulse Response")

response_type = st.selectbox(
    "Impulse response h",
    ["Exponential Decay", "Unit Step", "Sinusoid", "Custom FIR"],
)

if response_type == "Exponential Decay":
    decay = st.slider("Decay rate", 0.1, 5.0, 1.0)
    h_values = np.exp(-decay * np.maximum(axis, 0))
    h_values[axis < 0] = 0

elif response_type == "Unit Step":
    h_values = np.where(axis >= 0, 1.0, 0.0)

elif response_type == "Sinusoid":
    h_frequency = st.slider(
        "Response frequency", 0.1, 5.0, 1.0
    )
    h_values = np.sin(2 * np.pi * h_frequency * axis)

else:
    st.info(
        "Custom FIR: enter coefficients for a discrete-time system."
    )

    if domain != "discrete":
        st.warning("Custom FIR is available only in discrete time.")
        h_values = np.zeros_like(axis, dtype=float)
        h_values[axis == 0] = 1.0
    else:
        coefficients = st.text_input(
            "FIR coefficients (comma-separated)",
            "1, 0.5, 0.25",
        )

        try:
            taps = np.array(
                [float(v.strip()) for v in coefficients.split(",")]
            )
            h_values = np.zeros_like(axis, dtype=float)

            indices = np.arange(len(taps))
            valid = (indices >= axis[0]) & (indices <= axis[-1])
            h_values[indices[valid]] = taps[valid]

        except ValueError:
            st.error("Enter valid comma-separated numerical coefficients.")
            st.stop()


h = Signal(axis, h_values, domain, "Impulse Response")
system = LTISystem(h)

st.header("3. System Output")

try:
    y = system.apply(x)
except ValueError as error:
    st.error(f"Unable to compute convolution: {error}")
    st.stop()

st.latex(r"y = x * h")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Input Signal")
    fig, ax = plot_signal(x)
    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.subheader("Impulse Response")
    fig, ax = plot_signal(h)
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Convolution Output")

fig, ax = plot_signal(y)
ax.set_title("Output y = x * h")
st.pyplot(fig)
plt.close(fig)

st.success("Convolution computed successfully.")

st.metric("Output samples", len(y))
st.metric("Output domain", y.domain)



st.divider()


st.header("4. Interactive Convolution Explorer")

st.latex(r"y[n] = \sum_k x[k]h[n-k]")

if domain == "discrete":

    def reset_convolution():
        st.session_state.convolution_index = int(y.axis[0])

    def next_convolution_step():
        current = st.session_state.convolution_index
        st.session_state.convolution_index = (
            int(y.axis[0])
            if current >= int(y.axis[-1])
            else current + 1
        )

    if "convolution_index" not in st.session_state:
        st.session_state.convolution_index = int(y.axis[0])

    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])

    with col1:
        selected_n = st.slider(
            "Output index n",
            min_value=int(y.axis[0]),
            max_value=int(y.axis[-1]),
            step=1,
            key="convolution_index"
        )

    with col2:
        st.button("Reset", on_click=reset_convolution)

    with col3:
        st.button("Next step", on_click=next_convolution_step)

    with col4:
        play_animation = st.button("▶ Play")

    if play_animation:

        st.subheader("Convolution Playback")

        speed = st.slider(
            "Playback delay (seconds)",
            min_value=0.1,
            max_value=1.0,
            value=0.4,
            step=0.1,
            key="playback_speed"
        )

        animation_area = st.empty()
        progress_area = st.empty()

        for current_n in y.axis:

            current_n = int(current_n)

            current_h, current_product, current_output = (
                convolution_at_index(x, h, current_n)
            )

            fig, axes = plot_convolution_step(
                x,
                current_h,
                current_product,
                current_n
            )

            animation_area.pyplot(fig)
            plt.close(fig)

            progress_area.write(
                f"Currently calculating y[{current_n}] = "
                f"{current_output:.5g}"
            )

            time.sleep(speed)

        progress_area.success("Convolution playback completed!")

    shifted_h, product, calculated_output = convolution_at_index(
        x, h, selected_n
    )

    fig, axes = plot_convolution_step(
        x, shifted_h, product, selected_n
    )

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Mathematical breakdown")

    st.latex(
        rf"y[{selected_n}] = "
        rf"\sum_k x[k]h[{selected_n}-k]"
    )

    nonzero_terms = [
        f"({xv:g})({hv:g})"
        for xv, hv in zip(x.values, shifted_h.values)
        if xv != 0 and hv != 0
    ]

    expression = " + ".join(nonzero_terms) if nonzero_terms else "0"

    st.latex(
        rf"y[{selected_n}] = {expression}"
    )

    st.metric(
        f"Output y[{selected_n}]",
        f"{calculated_output:.6g}"
    )

    with st.expander("Inspect individual samples"):
        st.dataframe(
            {
                "k": x.axis,
                "x[k]": x.values,
                f"h[{selected_n}-k]": shifted_h.values,
                "Product": product.values,
            },
            use_container_width=True
        )


else:
    st.subheader("Continuous-Time Convolution Explorer")

    st.latex(
        r"y(t)=\int_{-\infty}^{\infty}"
        r"x(\tau)h(t-\tau)\,d\tau"
    )

    dt = float(y.axis[1] - y.axis[0])

    default_time = (
        0.0 if y.axis[0] <= 0 <= y.axis[-1]
        else float(y.axis[0])
    )

    selected_t = st.slider(
        "Select output time t",
        min_value=float(y.axis[0]),
        max_value=float(y.axis[-1]),
        value=default_time,
        step=dt,
        format="%.3f"
    )

    shifted_h, product, calculated_output = (
        continuous_convolution_at_time(x, h, selected_t)
    )

    fig, axes = plot_continuous_convolution_step(
        x, shifted_h, product, selected_t
    )

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Integral breakdown")

    st.latex(
        rf"y({selected_t:.3f}) \approx "
        rf"\sum_k x(\tau_k)h({selected_t:.3f}-\tau_k)"
        rf"\,\Delta t"
    )

    st.metric(
        f"Output y({selected_t:.3f})",
        f"{calculated_output:.6g}"
    )

    with st.expander("Inspect numerical integration samples"):
        st.dataframe(
            {
                "tau": x.axis,
                "x(tau)": x.values,
                "h(t-tau)": shifted_h.values,
                "Integrand": product.values,
            },
            use_container_width=True
        )

    st.caption(
        f"Numerical integration uses the rectangular "
        f"Riemann-sum method with Δt = {dt:.6g}."
    )
