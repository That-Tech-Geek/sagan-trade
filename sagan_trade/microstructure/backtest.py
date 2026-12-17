"""Strategy-facing replay runner over the deterministic LOB engine."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from .orderbook import BookSnapshot, ExecutionReport, OrderBook, Side, Trade
from .synthetic import EventType, SyntheticLOBGenerator


@dataclass(frozen=True, slots=True)
class OrderIntent:
    """Venue-neutral order intent emitted by a strategy."""

    side: Side
    quantity: int
    order_type: str = "market"
    limit_price: float | None = None
    post_only: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "side", Side(self.side))
        if (
            not isinstance(self.quantity, int)
            or isinstance(self.quantity, bool)
            or self.quantity <= 0
        ):
            raise ValueError("quantity must be a positive integer")
        if self.order_type not in {"market", "limit"}:
            raise ValueError("order_type must be 'market' or 'limit'")
        if self.order_type == "limit" and self.limit_price is None:
            raise ValueError("limit orders require limit_price")

    def to_dict(self) -> dict:
        return {
            "side": self.side.value,
            "quantity": self.quantity,
            "order_type": self.order_type,
            "limit_price": self.limit_price,
            "post_only": self.post_only,
        }


class Strategy(Protocol):
    """Strategy contract shared by replay and future live execution adapters."""

    def on_book(self, book: BookSnapshot) -> Iterable[OrderIntent]:
        """Return zero or more orders to submit after observing a book update."""
        ...


@dataclass(frozen=True, slots=True)
class LOBBacktestResult:
    events_processed: int
    initial_snapshot: BookSnapshot
    final_snapshot: BookSnapshot
    reports: tuple[ExecutionReport, ...]
    market_trades: tuple[Trade, ...]
    strategy_trades: tuple[Trade, ...]

    @property
    def strategy_filled_quantity(self) -> int:
        return sum(trade.quantity for trade in self.strategy_trades)


class LOBBacktester:
    """Replay synthetic market events and execute strategy intents in the same book."""

    def run(
        self, generator: SyntheticLOBGenerator, strategy: Strategy, n_events: int
    ) -> LOBBacktestResult:
        generator.reset()
        book = generator.create_book()
        initial = book.snapshot(depth=generator.config.depth_levels)
        reports: list[ExecutionReport] = []
        market_trades: list[Trade] = []
        strategy_trades: list[Trade] = []
        strategy_order_ids: set[str] = set()
        processed = 0

        # The generator maintains a private background-book reference. Replay
        # each emitted event exactly once into the strategy's execution book.
        events = generator.generate_events(n_events)
        for event in events:
            book.advance_time(event.timestamp_ns)
            if event.event_type is EventType.ADD_LIMIT:
                assert event.side is not None and event.price is not None and event.order_id
                book.submit_limit(
                    event.side, event.price, event.quantity, order_id=event.order_id
                )
            elif event.event_type is EventType.CANCEL:
                if event.order_id:
                    book.cancel(event.order_id)
            else:
                assert event.side is not None and event.order_id
                report = book.submit_market(
                    event.side, event.quantity, order_id=event.order_id
                )
                market_trades.extend(report.trades)
                strategy_trades.extend(
                    trade
                    for trade in report.trades
                    if trade.maker_order_id in strategy_order_ids
                    or trade.taker_order_id in strategy_order_ids
                )
            processed += 1
            snapshot = book.snapshot(depth=generator.config.depth_levels)
            for intent in strategy.on_book(snapshot) or ():
                if intent.order_type == "market":
                    report = book.submit_market(intent.side, intent.quantity)
                else:
                    report = book.submit_limit(
                        intent.side,
                        intent.limit_price,
                        intent.quantity,
                        post_only=intent.post_only,
                    )
                reports.append(report)
                if report.resting_quantity:
                    strategy_order_ids.add(report.order_id)
                strategy_trades.extend(report.trades)

        return LOBBacktestResult(
            events_processed=processed,
            initial_snapshot=initial,
            final_snapshot=book.snapshot(depth=generator.config.depth_levels),
            reports=tuple(reports),
            market_trades=tuple(market_trades),
            strategy_trades=tuple(strategy_trades),
        )
