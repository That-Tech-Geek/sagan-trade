# Sagan Trade

> **Quantitative finance research library** with symbolic modelling, portfolio/risk tooling, backtesting, and event-driven market-microstructure simulation.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/sagan-trade.svg)](https://pypi.org/project/sagan-trade/)
[![GitHub repo](https://img.shields.io/badge/GitHub-That--Tech--Geek%2Fsagan--trade-brightgreen)](https://github.com/That-Tech-Geek/sagan-trade)

Sagan Trade is a Python research library for quantitative finance. Its modules cover symbolic modelling, portfolio and risk analysis, backtesting, and market-microstructure experiments. The components are intended to be used independently; the synthetic limit-order-book engine described below is an additive simulation module and does not replace the existing backtesting APIs.

---

## Installation

```bash
pip install sagan-trade
```

For a source checkout and the lightweight CI/development tools:

```bash
git clone https://github.com/That-Tech-Geek/sagan-trade.git
cd sagan-trade
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[ci]"
```

Verify the installation:

```python
import sagan_trade
print(sagan_trade.__version__)
```

## Event-driven synthetic limit order book

Sagan Trade includes a deterministic, event-driven limit-order-book (LOB) simulator in `sagan_trade.microstructure`. It combines a price-time-priority matching engine, a seeded synthetic order-flow generator, and a strategy replay runner.

This module is designed for **research, execution-logic prototyping, and reproducible simulation**. It is not a live trading connector or a calibrated replica of a particular exchange.

### Quick start

```python
from sagan_trade.microstructure import (
    LOBBacktester,
    OrderIntent,
    Side,
    SyntheticLOBConfig,
    SyntheticLOBGenerator,
)

class TopOfBookBuyer:
    def on_book(self, book):
        # Called after each background event has been applied.
        if book.best_ask is not None:
            return [OrderIntent(side=Side.BUY, quantity=10, order_type="market")]
        return []

config = SyntheticLOBConfig(seed=7, initial_mid=100.00, tick_size=0.01)
generator = SyntheticLOBGenerator(config)

result = LOBBacktester().run(generator, TopOfBookBuyer(), n_events=10_000)

print("Events:", result.events_processed)
print("Strategy filled quantity:", result.strategy_filled_quantity)
print("Final book:", result.final_snapshot.to_dict())
```

### What the simulator models

- Integer-tick price representation internally, with currency-unit prices in public snapshots.
- Best-price-first matching and FIFO allocation within each price level.
- Market orders, limit orders, partial fills, cancellations, and post-only rejection.
- Seeded synthetic limit additions, cancellations, and aggressive market-order flow.
- Strategy callbacks on each updated book snapshot, with venue-neutral order intents.
- Replay results containing execution reports, background market trades, strategy trades, and initial/final snapshots.

Read the **[microstructure guide](docs/microstructure.md)** for configuration options, matching semantics, direct order-book usage, replay examples, result fields, and limitations.

### Important simulation boundary

The synthetic generator maintains a private reference book to construct coherent background order flow; the replay runner applies those events to a separate strategy book. Strategy orders therefore do not alter the generator's later background-event decisions. The simulator does not currently model hidden liquidity, venue-specific rules, queue position under unobserved cancellations, fees/rebates, gateway/network latency, or calibrated adverse selection. Synthetic results are not estimates of live trading performance.

No live order routing, exchange credentials, or production execution is included. Keep experiments offline or in paper/test environments with independent risk controls.

---

## Other research modules

Sagan Trade also contains research components for symbolic regression, portfolio analysis, volatility-regime filtering, asymmetric risk controls, and portfolio backtesting. See the package source and project documentation for the current module-level APIs. These tools are research components; validate assumptions, data quality, transaction costs, and out-of-sample behaviour before relying on results.

## Repository layout

The repository separates the installable library from applications, research prototypes, and operational tooling:

```text
src/
  sagan/                 Core simulation and research package
  sagan_trade/           Public quantitative-finance library
tests/                   Automated package tests
docs/                    MkDocs documentation
examples/notebooks/      Reproducible notebooks
research/
  hft_engine/            Standalone HFT and C++ strategy-generation research
  automation/            Machine-specific research automation
  pipelines/             Independent research pipelines
  papers/                Papers and supporting manuscripts
integrations/
  wqb_submission/        Optional WorldQuant Brain integration
dashboard/               Standalone Streamlit/web dashboard
tools/                   Repository generators and manual utilities
.github/workflows/       CI, documentation, and release automation
```

Only `src/sagan` and `src/sagan_trade` are installed as Python packages. Research tools and integrations are not part of the PyPI runtime package. Generated strategy executables are reproducible build outputs and are ignored by Git.

## Contributing

Issues and pull requests are welcome. For local development, install the `ci` extra and run the relevant tests and static checks before submitting changes.

## Links

- **Repository:** https://github.com/That-Tech-Geek/sagan-trade
- **PyPI:** https://pypi.org/project/sagan-trade/
- **Microstructure guide:** [docs/microstructure.md](docs/microstructure.md)

## License

[MIT](LICENSE)
