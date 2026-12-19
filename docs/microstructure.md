# Event-driven synthetic limit order books

The `sagan_trade.microstructure` package provides three building blocks:

1. **`OrderBook`** — a deterministic displayed-book matching engine.
2. **`SyntheticLOBGenerator`** — a seeded stream of limit additions, cancellations, and market orders.
3. **`LOBBacktester`** — a replay loop that applies background events and calls a strategy after each event.

The module is additive: it does not replace the existing `HawkesLOBSimulator` or portfolio backtesting APIs.

## Scope and intended use

Use this module to prototype order-handling logic, study price-time-priority mechanics, build reproducible synthetic experiments, and compare strategy behaviour under controlled order-flow settings.

It is **not** a calibrated exchange simulator, a market-data feed handler, or a live execution system. In particular, the synthetic generator and strategy book are separate: the generator uses its own private reference book to construct background events, while the backtester replays those events into the strategy's book. Strategy actions do not feed back into subsequent background-event generation.

## Installation

Install the package from PyPI:

```bash
pip install sagan-trade
```

Or install from a source checkout:

```bash
git clone https://github.com/That-Tech-Geek/sagan-trade.git
cd sagan-trade
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -e .
```

## Quick start: strategy replay

A strategy implements `on_book(book)` and returns zero or more `OrderIntent` objects. The callback receives a `BookSnapshot` after each background event has been applied.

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
        if book.best_ask is None:
            return []
        return [OrderIntent(side=Side.BUY, quantity=10, order_type="market")]

config = SyntheticLOBConfig(
    seed=7,
    initial_mid=100.00,
    tick_size=0.01,
    depth_levels=10,
    spread_ticks=2,
    base_depth=1_000,
)

generator = SyntheticLOBGenerator(config)
result = LOBBacktester().run(generator, TopOfBookBuyer(), n_events=10_000)

print(result.events_processed)
print(result.strategy_filled_quantity)
print(result.final_snapshot.to_dict())
```

The example is deliberately simple: it demonstrates the strategy interface, not a profitable trading rule. A strategy that submits an order on every callback can generate a very large number of orders. Add explicit throttling, inventory limits, and risk checks to research strategies.

## Direct order-book usage

The matching engine can be used without the synthetic generator or backtester.

```python
from sagan_trade.microstructure import OrderBook, Side

book = OrderBook(tick_size=0.01)

# Add displayed liquidity.
book.submit_limit(Side.BUY, price=99.99, quantity=100, order_id="bid-1")
book.submit_limit(Side.SELL, price=100.01, quantity=80, order_id="ask-1")

# A marketable limit buy executes against the resting ask.
report = book.submit_limit(Side.BUY, price=100.01, quantity=120, order_id="buy-1")
print(report.status)             # partially_filled
print(report.filled_quantity)    # 80
print(report.resting_quantity)   # 40

# Cancelling returns the remaining quantity; missing IDs return zero.
cancelled = book.cancel("buy-1")
print(cancelled)                 # 40

snapshot = book.snapshot(depth=5)
print(snapshot.to_dict())
```

The book exposes `submit_limit`, `submit_market`, `cancel`, `advance_time`, `snapshot`, `has_order`, and `open_order_count`. Quantities must be positive integers. Prices must align to the configured tick size.

## Matching semantics

- **Price-time priority:** the best price executes first; orders at the same price execute FIFO.
- **Market orders:** consume displayed liquidity only. They may be partially filled or remain unfilled if the book lacks sufficient quantity.
- **Marketable limit orders:** execute against resting orders at the resting maker prices. Any remainder rests at the submitted limit by default.
- **Non-resting limit orders:** pass `allow_resting=False` to prevent an unfilled remainder from entering the book.
- **Post-only limits:** `post_only=True` rejects a limit order that would immediately execute.
- **Cancellation:** cancelling a missing, filled, or already-cancelled order is idempotent and returns zero.
- **Integer quantities:** fractional lots are not supported.
- **Integer tick prices:** prices are represented as integer ticks internally to avoid floating-point price-level comparisons; public snapshots and trade reports expose currency-unit prices.

A returned `ExecutionReport` includes the order ID, side, submitted quantity, filled quantity, average fill price, individual trades, resting quantity, and status.

## Synthetic event generation

`SyntheticLOBConfig` controls the initial book and the distribution of generated events.

| Parameter | Default | Meaning |
|---|---:|---|
| `initial_mid` | 100.0 | Initial midpoint, aligned to `tick_size` |
| `tick_size` | 0.01 | Minimum price increment |
| `depth_levels` | 5 | Number of initial price levels per side |
| `base_depth` | 1,000 | Base displayed quantity used to seed levels |
| `spread_ticks` | 2 | Initial bid-ask spread in ticks; minimum is 2 |
| `event_rate_per_second` | 8.0 | Rate used to sample inter-event times |
| `limit_order_probability` | 0.62 | Probability assigned to limit-add events |
| `cancel_probability` | 0.23 | Probability assigned to cancellation events |
| `market_order_probability` | 0.15 | Probability assigned to aggressive market events |
| `mean_order_size` | 80.0 | Mean parameter for lognormal order sizing |
| `volatility` | 0.25 | Scales aggressive market-order size; not annualized return volatility |
| `order_size_sigma` | 0.45 | Lognormal order-size dispersion |
| `market_order_persistence` | 0.65 | Probability of retaining the previous aggressive-flow direction |
| `seed` | 42 | Seed for this generator's private random-number stream |

The three event probabilities must be non-negative and sum to 1. Numeric settings must be finite; the tick, price, event rate, and mean order size must be positive. The generator owns a private `random.Random` instance, so it does not mutate Python's global random state.

```python
from sagan_trade.microstructure import SyntheticLOBConfig, SyntheticLOBGenerator

generator = SyntheticLOBGenerator(SyntheticLOBConfig(seed=123))
events = list(generator.generate_events(5_000))

# Reset restarts the generator from the configured seed.
generator.reset()
replayed = list(generator.generate_events(5_000))
assert events == replayed
```

Each `SyntheticEvent` contains an event type, nanosecond timestamp, and the applicable side, price, quantity, and order ID. Event types are `ADD_LIMIT`, `CANCEL`, and `MARKET`.

## Strategy contract and result fields

A strategy follows this protocol:

```python
from collections.abc import Iterable
from sagan_trade.microstructure import BookSnapshot, OrderIntent

class Strategy:
    def on_book(self, book: BookSnapshot) -> Iterable[OrderIntent]:
        ...
```

`OrderIntent` is venue-neutral and contains:

- `side`: `Side.BUY` or `Side.SELL`
- `quantity`: positive integer quantity
- `order_type`: `"market"` or `"limit"`
- `limit_price`: required for limit orders
- `post_only`: applies to limit orders

`LOBBacktestResult` returns:

- `events_processed`: number of background events replayed
- `initial_snapshot` and `final_snapshot`
- `reports`: execution reports for strategy-submitted orders
- `market_trades`: trades generated by background market orders
- `strategy_trades`: trades attributed to strategy activity
- `strategy_filled_quantity`: aggregate quantity in `strategy_trades`

Snapshots and order intents expose `to_dict()` methods for JSON-friendly serialization. These are useful process boundaries for a future service or Rust adapter; no such adapter is included in this module.

## Reproducibility

For a fixed configuration and seed, the generator produces the same event stream. The backtester calls `generator.reset()` at the start of each run, so repeated runs with the same generator configuration begin from the same random state.

For reproducible research, record at least:

- package version and source commit;
- full `SyntheticLOBConfig`;
- strategy source/version and parameters;
- event count and any external random seeds;
- assumptions about fees, latency, and execution constraints added by the experiment.

## Limitations and safety boundary

This is an event-driven **displayed-book** simulator, not a calibrated exchange replica. It currently omits:

- hidden/reserve liquidity and iceberg replenishment;
- venue-specific matching rules and pro-rata allocation;
- fees, rebates, funding, and other venue costs;
- exchange gateways, network latency, and queue latency;
- market halts, auctions, self-trade prevention, and order protections;
- calibration against historical message-level order-book data;
- true queue-position estimation under unobserved cancellations;
- calibrated adverse-selection and market-impact models.

The generator's background reference book is independent of the strategy book. Consequently, strategy orders do not change the later background event stream. This separation is useful for controlled replay but is not a fully endogenous market simulation.

Do not interpret synthetic backtest results as expected live performance. Do not connect this simulator to production credentials or live order-routing systems. Any future exchange integration should be a separate adapter, begin in paper/testnet mode, and enforce independent symbol, notional, position, rate, and kill-switch limits.
