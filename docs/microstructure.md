# Event-driven synthetic limit order books

Sagan Trade includes an additive microstructure module at
sagan_trade.microstructure. It provides a deterministic price-time-priority
matching engine, a seeded synthetic event generator, and a strategy replay
runner. Existing HawkesLOBSimulator and backtesting APIs are unchanged.

## Quick start

    from sagan_trade.microstructure import (
        LOBBacktester,
        OrderIntent,
        Side,
        SyntheticLOBConfig,
        SyntheticLOBGenerator,
    )

    class TopOfBookBuyer:
        def on_book(self, book):
            if book.best_ask is not None:
                return [OrderIntent(Side.BUY, 10, "market")]
            return []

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

    print(result.strategy_filled_quantity)
    print(result.final_snapshot.to_dict())

## Matching semantics

- Integer tick prices are used internally; public snapshots expose prices in
  currency units.
- Best price is matched first, then FIFO order within the same price level.
- Marketable limit orders execute at resting maker prices. Any remainder rests
  at the submitted limit unless allow_resting=False is passed.
- Market orders consume displayed liquidity only and can be partially filled.
- post_only=True rejects a limit order that would immediately execute.
- Cancelling a missing or already-filled order is idempotent and returns zero.
- Quantities are integer units. Fractional lots are not supported by this engine.

## Generator controls

SyntheticLOBConfig exposes the starting mid, tick size, depth levels, starting
size, spread, event rate, event-type probabilities, order-size distribution,
seed, and aggressive-flow controls. The volatility setting scales aggressive
market-order size; it is a flow-impact knob, not an annualized return-volatility
estimate. market_order_persistence controls directional clustering in
market-order flow.

Each generator owns its own random.Random instance. Equal configurations and
seeds produce equal event streams; generation does not mutate Python's global
random state. Call reset() to restart the stream from its configured seed.

## Strategy and execution boundary

Strategies implement on_book(BookSnapshot) -> Iterable[OrderIntent]. The
strategy emits venue-neutral intent; an execution adapter decides how to route
that intent. BookSnapshot.to_dict() and OrderIntent.to_dict() provide a stable
JSON-friendly payload boundary for a future Rust process or service.

This change does not add a Rust execution binary, exchange connector, market
data adapter, live order routing, or credential handling. A future Rust/live
adapter must preserve order-intent semantics and pass explicit risk controls
before any real order can be sent.

## Model limitations

This is an event-driven displayed-book simulator, not a calibrated exchange
replica. It currently omits hidden/reserve liquidity, venue-specific matching
rules, pro-rata allocation, fees/rebates, exchange gateways, network and queue
latency, market halts, auctions, self-trade prevention, and calibration against
historical message-level data. It models price-time priority and partial fills,
but does not yet estimate true queue position against unobserved cancellations
or adverse selection. Do not interpret synthetic backtest performance as
expected live performance.

Never point this simulator at production credentials. Exchange integration
should begin in testnet/paper mode with strict symbol, notional, position, and
kill-switch limits.
