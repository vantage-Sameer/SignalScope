# SignalScope

**An Interactive Signals & Systems Laboratory**

SignalScope is a Python-based interactive environment designed to explore the mathematical and computational foundations of Signals & Systems.

The project aims to bridge theoretical concepts with numerical implementation and interactive visualization.

## Modules

| Module | Description | Status |
|---|---|---|
| **Signal Studio** | Signal generation, classification and mathematical properties | Implemented |
| **Signal Operations Lab** | Signal transformations and operations | Implemented |
| **LTI Lab** | LTI systems, system properties and interactive convolution | Implemented |
| **Fourier Lab** | Fourier series, CTFT, DTFT, DFT, FFT and spectral analysis | Core Implemented · Refinements Planned |
| **Sampling Lab** | Sampling theorem, aliasing and signal reconstruction | Planned |
| **Transform Explorer** | Laplace and Z-transforms, ROC, poles, zeros and system analysis | Planned |

### Development Philosophy

SignalScope focuses on the mathematical and conceptual foundations of **Signals & Systems**.

Rather than expanding into unrelated advanced DSP topics, the project aims to explore the core syllabus in greater depth through:

- **Mathematical rigor:** Implementing fundamental concepts and algorithms with a focus on correctness.
- **Interactive exploration:** Allowing users to manipulate signals, system parameters and transform representations.
- **Visual learning:** Making abstract mathematical concepts easier to understand through meaningful visualizations.
- **Advanced refinements:** Extending existing modules with deeper mathematical demonstrations, properties, comparisons and interactive experiments.
- **Engineering quality:** Maintaining modular architecture, automated tests, documentation and a polished user interface.

The goal is to build a comprehensive, interactive Signals & Systems laboratory — not merely a collection of static demonstrations.

## Technology Stack

- Python
- NumPy
- SciPy
- SymPy
- Matplotlib
- Streamlit
- Pytest

## Project Architecture

The application separates mathematical computation, visualization and user interface components to maintain modularity and extensibility.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/vantage-Sameer/SignalScope.git
cd SignalScope
```

Create and activate a virtual environment, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Development Philosophy

- Implement mathematical algorithms from their underlying definitions wherever practical.
- Validate numerical implementations against theoretical results and established libraries.
- Maintain modular, testable code.
- Document mathematical assumptions and numerical limitations.

## Roadmap

SignalScope will initially focus on the Signals & Systems syllabus, with future extensions into Digital Signal Processing.

## License

MIT License.