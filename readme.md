# SignalScope

**An Interactive Signals & Systems Laboratory**

SignalScope is a Python-based interactive environment designed to explore the mathematical and computational foundations of Signals & Systems.

The project aims to bridge theoretical concepts with numerical implementation and interactive visualization.

## Modules

| Module | Description | Status |
|---|---|---|
| Signal Studio | Signal generation and mathematical properties | Implemented |
| LTI Lab | LTI systems and convolution | Implemented |
| Fourier Lab | Fourier series and Fourier transforms | In Progress |
| Sampling Lab | Sampling, aliasing and reconstruction | Planned |
| Transform Explorer | Laplace and Z-transforms, poles and zeros | Planned |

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