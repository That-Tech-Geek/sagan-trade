"""Deterministic price-time-priority limit order book primitives.

Prices are exposed as floats but stored internally as integer ticks. The engine
models displayed limit liquidity and continuous price-time priority; it does not
claim to model hidden orders, venue-specific matching rules, fees, or latency.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


@dataclass(slots=True)
class Order:
    order_id: str
    side: Side
    price_ticks: int
    quantity: int
    remaining: int
    sequence: int
    timestamp_ns: int


@dataclass(frozen=True, slots=True)
class Trade:
    trade_id: int
    timestamp_ns: int
    price: float
    quantity: int
    aggressor_side: Side
    maker_order_id: str
    taker_order_id: str


@dataclass(frozen=True, slots=True)
class ExecutionReport:
    order_id: str
    side: Side
    requested_quantity: int
    filled_quantity: int
    average_fill_price: float | None
    trades: tuple[Trade, ...]
    resting_quantity: int
    status: str

    @property
    def unfilled_quantity(self) -> int:
        return self.requested_quantity - self.filled_quantity - self.resting_quantity


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    timestamp_ns: int
    tick_size: float
    bids: tuple[tuple[float, int], ...]
    asks: tuple[tuple[float, int], ...]
    last_trade_price: float | None

    @property
    def best_bid(self) -> float | None:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0][0] if self.asks else None

    @property
    def mid_price(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / 2.0

    @property
    def spread(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    def to_dict(self) -> dict:
        """Return a stable, JSON-serializable representation for adapters."""
        return {
            "timestamp_ns": self.timestamp_ns,
            "tick_size": self.tick_size,
            "bids": [[price, size] for price, size in self.bids],
            "asks": [[price, size] for price, size in self.asks],
            "last_trade_price": self.last_trade_price,
        }


@dataclass
class _OrderBookState:
    bids: dict[int, deque[str]] = field(default_factory=dict)
    asks: dict[int, deque[str]] = field(default_factory=dict)
    orders: dict[str, Order] = field(default_factory=dict)


class OrderBook:
    """Single-instrument LOB with FIFO priority within each price level."""

    def __init__(self, tick_size: float = 0.01) -> None:
        if not math.isfinite(tick_size) or tick_size <= 0:
            raise ValueError("tick_size must be finite and positive")
        self.tick_size = float(tick_size)
        self._state = _OrderBookState()
        self._sequence = 0
        self._trade_sequence = 0
        self._next_order_id = 1
        self.timestamp_ns = 0
        self.last_trade_price: float | None = None

    def advance_time(self, timestamp_ns: int) -> None:
        if timestamp_ns < self.timestamp_ns:
            raise ValueError("book time cannot move backwards")
        self.timestamp_ns = int(timestamp_ns)

    def _to_ticks(self, price: float) -> int:
        if not math.isfinite(price) or price <= 0:
            raise ValueError("price must be finite and positive")
        ticks = round(float(price) / self.tick_size)
        aligned = ticks * self.tick_size
        if abs(aligned - float(price)) > max(1e-9, self.tick_size * 1e-7):
            raise ValueError(f"price {price} is not aligned to tick_size {self.tick_size}")
        return int(ticks)

    def _price(self, ticks: int) -> float:
        return round(ticks * self.tick_size, 10)

    def _new_id(self) -> str:
        order_id = f"SAGAN-{self._next_order_id:012d}"
        self._next_order_id += 1
        return order_id

    def _levels(self, side: Side) -> dict[int, deque[str]]:
        return self._state.bids if side is Side.BUY else self._state.asks

    def _best_ticks(self, side: Side) -> int | None:
        levels = self._levels(side)
        return (max(levels) if side is Side.BUY else min(levels)) if levels else None

    def _clean_level(self, side: Side, price_ticks: int) -> None:
        queue = self._levels(side).get(price_ticks)
        if queue is not None:
            while queue and queue[0] not in self._state.orders:
                queue.popleft()
            if not queue:
                self._levels(side).pop(price_ticks, None)

    def _match(
        self,
        side: Side,
        quantity: int,
        taker_order_id: str,
        limit_ticks: int | None = None,
    ) -> tuple[Trade, ...]:
        remaining = quantity
        trades: list[Trade] = []
        opposite = side.opposite
        while remaining > 0:
            best = self._best_ticks(opposite)
            if best is None:
                break
            if limit_ticks is not None:
                if side is Side.BUY and best > limit_ticks:
                    break
                if side is Side.SELL and best < limit_ticks:
                    break
            self._clean_level(opposite, best)
            queue = self._levels(opposite).get(best)
            if not queue:
                continue
            maker_id = queue[0]
            maker = self._state.orders[maker_id]
            executed = min(remaining, maker.remaining)
            maker.remaining -= executed
            remaining -= executed
            self._trade_sequence += 1
            trade = Trade(
                trade_id=self._trade_sequence,
                timestamp_ns=self.timestamp_ns,
                price=self._price(best),
                quantity=executed,
                aggressor_side=side,
                maker_order_id=maker_id,
                taker_order_id=taker_order_id,
            )
            trades.append(trade)
            self.last_trade_price = trade.price
            if maker.remaining == 0:
                queue.popleft()
                del self._state.orders[maker_id]
                if not queue:
                    self._levels(opposite).pop(best, None)
        return tuple(trades)

    def submit_limit(
        self,
        side: Side | str,
        price: float,
        quantity: int,
        *,
        order_id: str | None = None,
        post_only: bool = False,
        allow_resting: bool = True,
    ) -> ExecutionReport:
        side = Side(side)
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
            raise ValueError("quantity must be a positive integer")
        price_ticks = self._to_ticks(price)
        order_id = order_id or self._new_id()
        if order_id in self._state.orders:
            raise ValueError(f"duplicate live order_id: {order_id}")
        opposite_best = self._best_ticks(side.opposite)
        crosses = opposite_best is not None and (
            (side is Side.BUY and price_ticks >= opposite_best)
            or (side is Side.SELL and price_ticks <= opposite_best)
        )
        if post_only and crosses:
            return ExecutionReport(order_id, side, quantity, 0, None, (), 0, "rejected_post_only")

        self._sequence += 1
        trades = self._match(side, quantity, order_id, price_ticks)
        filled = sum(t.quantity for t in trades)
        remaining = quantity - filled
        resting = 0
        if remaining and allow_resting:
            order = Order(
                order_id,
                side,
                price_ticks,
                quantity,
                remaining,
                self._sequence,
                self.timestamp_ns,
            )
            self._state.orders[order_id] = order
            self._levels(side).setdefault(price_ticks, deque()).append(order_id)
            resting = remaining
        notional = sum(t.price * t.quantity for t in trades)
        average = notional / filled if filled else None
        status = "filled" if remaining == 0 else ("partially_filled" if filled else "resting")
        if remaining and not allow_resting:
            status = "partially_filled" if filled else "unfilled"
        return ExecutionReport(order_id, side, quantity, filled, average, trades, resting, status)

    def submit_market(
        self, side: Side | str, quantity: int, *, order_id: str | None = None
    ) -> ExecutionReport:
        side = Side(side)
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
            raise ValueError("quantity must be a positive integer")
        order_id = order_id or self._new_id()
        if order_id in self._state.orders:
            raise ValueError(f"duplicate live order_id: {order_id}")
        self._sequence += 1
        trades = self._match(side, quantity, order_id)
        filled = sum(t.quantity for t in trades)
        notional = sum(t.price * t.quantity for t in trades)
        average = notional / filled if filled else None
        status = "filled" if filled == quantity else ("partially_filled" if filled else "unfilled")
        return ExecutionReport(order_id, side, quantity, filled, average, trades, 0, status)

    def cancel(self, order_id: str) -> int:
        order = self._state.orders.pop(order_id, None)
        if order is None:
            return 0
        levels = self._levels(order.side)
        queue = levels.get(order.price_ticks)
        if queue is not None:
            try:
                queue.remove(order_id)
            except ValueError:
                pass
            if not queue:
                levels.pop(order.price_ticks, None)
        return order.remaining

    def snapshot(self, depth: int = 5) -> BookSnapshot:
        if depth <= 0:
            raise ValueError("depth must be positive")
        bids: list[tuple[float, int]] = []
        asks: list[tuple[float, int]] = []
        for side, target in ((Side.BUY, bids), (Side.SELL, asks)):
            levels = self._levels(side)
            prices = sorted(levels, reverse=(side is Side.BUY))
            for price_ticks in prices:
                self._clean_level(side, price_ticks)
                queue = levels.get(price_ticks)
                if queue:
                    size = sum(self._state.orders[oid].remaining for oid in queue)
                    if size:
                        target.append((self._price(price_ticks), size))
                if len(target) >= depth:
                    break
        return BookSnapshot(
            self.timestamp_ns,
            self.tick_size,
            tuple(bids),
            tuple(asks),
            self.last_trade_price,
        )

    def has_order(self, order_id: str) -> bool:
        """Return whether an order is still resting in the displayed book."""
        return order_id in self._state.orders

    @property
    def open_order_count(self) -> int:
        return len(self._state.orders)
