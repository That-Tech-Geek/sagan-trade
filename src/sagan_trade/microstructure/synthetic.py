"""Seeded synthetic order-flow generation for the LOB matching engine."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum

from .orderbook import BookSnapshot, OrderBook, Side


class EventType(str, Enum):
    ADD_LIMIT = "add_limit"
    CANCEL = "cancel"
    MARKET = "market"


@dataclass(frozen=True, slots=True)
class SyntheticLOBConfig:
    initial_mid: float = 100.0
    tick_size: float = 0.01
    depth_levels: int = 5
    base_depth: int = 1_000
    spread_ticks: int = 2
    event_rate_per_second: float = 8.0
    limit_order_probability: float = 0.62
    cancel_probability: float = 0.23
    market_order_probability: float = 0.15
    mean_order_size: float = 80.0
    volatility: float = 0.25
    order_size_sigma: float = 0.45
    market_order_persistence: float = 0.65
    seed: int = 42

    def __post_init__(self) -> None:
        numeric_values = (
            self.initial_mid,
            self.tick_size,
            self.event_rate_per_second,
            self.mean_order_size,
            self.volatility,
            self.order_size_sigma,
            self.market_order_persistence,
        )
        if any(not math.isfinite(value) for value in numeric_values):
            raise ValueError("numeric configuration values must be finite")
        if self.initial_mid <= 0 or self.tick_size <= 0:
            raise ValueError("initial_mid and tick_size must be positive")
        if abs(round(self.initial_mid / self.tick_size) * self.tick_size - self.initial_mid) > 1e-8:
            raise ValueError("initial_mid must be aligned to tick_size")
        integer_values = (self.depth_levels, self.base_depth, self.spread_ticks)
        if any(not isinstance(value, int) or isinstance(value, bool) for value in integer_values):
            raise ValueError("depth_levels, base_depth, and spread_ticks must be integers")
        if self.depth_levels < 1 or self.base_depth < 1 or self.spread_ticks < 2:
            raise ValueError(
                "depth_levels and base_depth must be positive; spread_ticks must be >= 2"
            )
        mid_ticks = round(self.initial_mid / self.tick_size)
        minimum_bid_ticks = self.spread_ticks // 2 + self.depth_levels - 1
        if mid_ticks - minimum_bid_ticks <= 0:
            raise ValueError("initial_mid is too low for the configured spread and depth")
        if self.event_rate_per_second <= 0 or self.mean_order_size <= 0:
            raise ValueError("event rate and mean order size must be positive")
        if self.volatility < 0 or self.order_size_sigma < 0:
            raise ValueError("volatility and order_size_sigma cannot be negative")
        if not 0 <= self.market_order_persistence < 1:
            raise ValueError("market_order_persistence must be in [0, 1)")
        probabilities = (
            self.limit_order_probability,
            self.cancel_probability,
            self.market_order_probability,
        )
        if any(p < 0 for p in probabilities) or not math.isclose(
            sum(probabilities), 1.0, abs_tol=1e-9
        ):
            raise ValueError("event probabilities must be non-negative and sum to 1")


@dataclass(frozen=True, slots=True)
class SyntheticEvent:
    event_type: EventType
    timestamp_ns: int
    side: Side | None = None
    price: float | None = None
    quantity: int = 0
    order_id: str | None = None


class SyntheticLOBGenerator:
    """Generate a reproducible stream of adds, cancels and aggressive orders.

    Each instance owns its own ``random.Random`` state. Generating a stream does
    not mutate Python's global random state or NumPy's global random state.
    """

    def __init__(self, config: SyntheticLOBConfig | None = None) -> None:
        self.config = config or SyntheticLOBConfig()
        self.reset()

    def reset(self) -> None:
        """Reset RNG, clock and reference book to the configured seed."""
        self.rng = random.Random(self.config.seed)
        self._event_sequence = 0
        self._clock_ns = 0
        self._active_external_orders: list[str] = []
        self._last_market_side = Side.BUY
        self._reference_book = self.create_book()

    def create_book(self) -> OrderBook:
        book = OrderBook(self.config.tick_size)
        self.seed_book(book)
        return book

    def seed_book(self, book: OrderBook) -> None:
        """Install deterministic multi-level starting liquidity into ``book``."""
        if not math.isclose(book.tick_size, self.config.tick_size, rel_tol=0, abs_tol=1e-12):
            raise ValueError("book and generator tick_size must match")
        mid_ticks = round(self.config.initial_mid / self.config.tick_size)
        bid_distance = self.config.spread_ticks // 2
        ask_distance = self.config.spread_ticks - bid_distance
        for level in range(self.config.depth_levels):
            size_bid = max(1, self.config.base_depth * (1 + level % 3))
            size_ask = max(1, self.config.base_depth * (1 + (level + 1) % 3))
            book.submit_limit(
                Side.BUY,
                (mid_ticks - bid_distance - level) * self.config.tick_size,
                size_bid,
                order_id=f"seed-bid-{level}",
            )
            book.submit_limit(
                Side.SELL,
                (mid_ticks + ask_distance + level) * self.config.tick_size,
                size_ask,
                order_id=f"seed-ask-{level}",
            )

    def _size(self, scale: float = 1.0) -> int:
        raw = self.rng.lognormvariate(
            math.log(self.config.mean_order_size * scale), self.config.order_size_sigma
        )
        return max(1, int(round(raw)))

    def _best_price(self, snapshot: BookSnapshot, side: Side) -> float:
        if side is Side.BUY and snapshot.best_bid is not None:
            return snapshot.best_bid
        if side is Side.SELL and snapshot.best_ask is not None:
            return snapshot.best_ask
        return self.config.initial_mid

    def generate_events(self, n_events: int) -> Iterator[SyntheticEvent]:
        if not isinstance(n_events, int) or isinstance(n_events, bool) or n_events < 0:
            raise ValueError("n_events must be a non-negative integer")
        # Keep a private reference book for generating coherent background prices.
        # Consumers replay the emitted events into their own matching engine.
        working_book = self._reference_book
        for _ in range(n_events):
            self._event_sequence += 1
            dt = self.rng.expovariate(self.config.event_rate_per_second)
            self._clock_ns += max(1, int(dt * 1_000_000_000))
            draw = self.rng.random()
            if draw < self.config.limit_order_probability or not self._active_external_orders:
                side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
                snapshot = working_book.snapshot(depth=self.config.depth_levels)
                best = self._best_price(snapshot, side)
                distance = self.rng.randint(0, self.config.depth_levels - 1)
                signed_distance = distance * self.config.tick_size
                price = best - signed_distance if side is Side.BUY else best + signed_distance
                order_id = f"ext-{self._event_sequence:012d}"
                event = SyntheticEvent(
                    EventType.ADD_LIMIT,
                    self._clock_ns,
                    side,
                    round(price, 10),
                    self._size(),
                    order_id,
                )
                self._active_external_orders.append(order_id)
                # Keep the generator's cancellation inventory aligned with its own feed.
                working_book.advance_time(self._clock_ns)
                working_book.submit_limit(side, event.price, event.quantity, order_id=order_id)
                yield event
            elif draw < self.config.limit_order_probability + self.config.cancel_probability:
                order_id = self.rng.choice(self._active_external_orders)
                self._active_external_orders.remove(order_id)
                event = SyntheticEvent(EventType.CANCEL, self._clock_ns, order_id=order_id)
                working_book.advance_time(self._clock_ns)
                working_book.cancel(order_id)
                yield event
            else:
                if self.rng.random() < self.config.market_order_persistence:
                    side = self._last_market_side
                else:
                    side = self._last_market_side.opposite
                self._last_market_side = side
                # Volatility increases aggressive-flow size, which increases the
                # chance of consuming multiple displayed price levels.
                quantity = self._size(scale=1.0 + 4.0 * self.config.volatility)
                event = SyntheticEvent(
                    EventType.MARKET,
                    self._clock_ns,
                    side,
                    quantity=quantity,
                    order_id=f"market-{self._event_sequence:012d}",
                )
                working_book.advance_time(self._clock_ns)
                working_book.submit_market(side, quantity, order_id=event.order_id)
                # Remove fully consumed external orders, but preserve partially
                # filled orders so later cancel events can target their remainder.
                self._active_external_orders = [
                    order_id
                    for order_id in self._active_external_orders
                    if working_book.has_order(order_id)
                ]
                yield event
