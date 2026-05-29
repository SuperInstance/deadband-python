# deadband-python

**Deadband perceptual quantization for sensor data** — Eisenstein integers, Fibonacci spline search, and human perceptual models to decide when a signal change actually matters.

## What This Gives You

- **`deadband_perceivable`** — human-perceptual threshold check (did the change matter?)
- **`eisenstein_snap`** — snap coordinates to the Eisenstein integer lattice (hexagonal quantization)
- **`div360_add/sub/mul`** — modular arithmetic on Z/360Z for angle deadband
- **`fib_spline_search`** — Fibonacci-scaled search for nearest threshold
- **`bma_detect`** — backward moving average change detection
- **`hpdf_sample/dither`** — hierarchical perceptual distance function sampling and dithering
- **C extension** — compiled at build time with pure-Python fallback

## Installation

```bash
pip install deadband-python
```

## Quick Start

```python
from deadband_python import deadband_perceivable, eisenstein_snap

# Is a 0.3° change perceptible at threshold 0.5°?
deadband_perceivable(0.3, 0.5)   # False

# Snap coordinates to Eisenstein lattice
x, y = eisenstein_snap(3.7, 2.1, scale=1.0)  # (4.0, 2.0)
```

## Testing

```bash
pip install -e .
pytest
```

## How It Fits

Signal processing layer for the SuperInstance ecosystem. Used by `conservation-spectral` for efficient spectral data compression and by `agent-field` for perceptual field updates.

## License

MIT
