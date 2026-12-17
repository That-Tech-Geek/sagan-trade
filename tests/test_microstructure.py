"""Synthetic LOB matching and replay tests."""

import json
import random

import pytest

from sagan_trade.microstructure import (
    EventType,
    LOBBacktester,
    OrderBook,
    OrderIntent,
    Side,
    SyntheticLOBConfig,
    SyntheticLOBGenerator,
)


def test_price_time_priority_and_partial_fills():
    book = OrderBook(tick_size=0.01)
    book.submit_limit(Side.SELL, 100.00, 5, order_id="ask-a")
    book.submit_limit(Side.SELL, 100.00, 7, order_id="ask-b")
    report = book.submit_market(Side.BUY, 8, order_id="taker")
    assert [(t.maker_order_id, t.quantity, t.price) for t in report.trades] == [
        ("ask-a", 5, 100.00), ("ask-b", 3, 100.00)
    ]
    assert report.filled_quantity == 8
    assert book.snapshot().asks == ((100.00, 4),)


def test_marketable_limit_executes_at_resting_price_and_rests_remainder():
    book = OrderBook(0.05)
    book.submit_limit("sell", 10.10, 4, order_id="ask")
    report = book.submit_limit("buy", 10.15, 7, order_id="buy")
    assert report.filled_quantity == 4
    assert report.resting_quantity == 3
    assert report.average_fill_price == pytest.approx(10.10)
    assert book.snapshot().best_bid == pytest.approx(10.15)


def test_cancel_removes_only_requested_order():
    book = OrderBook()
    book.submit_limit("buy", 99.00, 10, order_id="a")
    book.submit_limit("buy", 99.00, 20, order_id="b")
    assert book.cancel("a") == 10
    assert book.snapshot().bids == ((99.00, 20),)
    assert book.cancel("missing") == 0


def test_post_only_rejects_crossing_order_without_mutating_book():
    book = OrderBook()
    book.submit_limit("sell", 100.00, 10, order_id="ask")
    report = book.submit_limit("buy", 100.00, 3, post_only=True)
    assert report.status == "rejected_post_only"
    assert book.snapshot().asks == ((100.00, 10),)
    assert not book.snapshot().bids


def test_tick_alignment_and_monotonic_clock_are_enforced():
    book = OrderBook(0.05)
    with pytest.raises(ValueError):
        book.submit_limit("buy", 10.03, 1)
    book.advance_time(10)
    with pytest.raises(ValueError):
        book.advance_time(9)


def test_instances_are_reproducible_and_do_not_touch_global_rng():
    random.seed(123)
    before = random.random()
    config = SyntheticLOBConfig(seed=99)
    first = list(SyntheticLOBGenerator(config).generate_events(30))
    second = list(SyntheticLOBGenerator(config).generate_events(30))
    after = random.random()
    random.seed(123)
    assert before == random.random()
    assert after == random.random()
    assert first == second


def test_synthetic_events_are_monotonic_and_matchable():
    generator = SyntheticLOBGenerator(SyntheticLOBConfig(seed=7))
    book = generator.create_book()
    events = list(generator.generate_events(100))
    for event in events:
        book.advance_time(event.timestamp_ns)
        if event.event_type is EventType.ADD_LIMIT:
            book.submit_limit(event.side, event.price, event.quantity, order_id=event.order_id)
        elif event.event_type is EventType.CANCEL:
            book.cancel(event.order_id)
        else:
            book.submit_market(event.side, event.quantity, order_id=event.order_id)
    assert len(events) == 100
    assert all(
        a.timestamp_ns <= b.timestamp_ns
        for a, b in zip(events[:-1], events[1:], strict=True)
    )
    assert {event.event_type for event in events} <= set(EventType)
    assert book.snapshot().best_bid < book.snapshot().best_ask


class AlwaysBuyOne:
    def on_book(self, book):
        if book.best_ask is not None:
            return [OrderIntent(Side.BUY, 1, "market")]
        return []


def test_backtester_uses_strategy_intents_against_replayed_book():
    generator = SyntheticLOBGenerator(SyntheticLOBConfig(seed=5))
    runner = LOBBacktester()
    result = runner.run(generator, AlwaysBuyOne(), 20)
    replay = runner.run(generator, AlwaysBuyOne(), 20)
    assert result.events_processed == 20
    assert result.reports
    assert result.strategy_filled_quantity > 0
    assert result.final_snapshot.timestamp_ns >= result.initial_snapshot.timestamp_ns
    assert result == replay


class RestingAsk:
    def __init__(self):
        self.submitted = False

    def on_book(self, book):
        if not self.submitted and book.best_ask is not None:
            self.submitted = True
            return [OrderIntent(Side.SELL, 5, "limit", limit_price=book.best_ask)]
        return []


def test_backtester_attributes_later_passive_fills_to_strategy():
    config = SyntheticLOBConfig(
        seed=11,
        depth_levels=2,
        base_depth=10,
        limit_order_probability=0.0,
        cancel_probability=0.0,
        market_order_probability=1.0,
        mean_order_size=1_000,
        volatility=0.0,
        order_size_sigma=0.0,
        market_order_persistence=0.999,
    )
    result = LOBBacktester().run(SyntheticLOBGenerator(config), RestingAsk(), 3)
    assert result.strategy_filled_quantity >= 5
    assert any(
        trade.maker_order_id.startswith("SAGAN-")
        for trade in result.strategy_trades
    )


def test_ioc_limit_does_not_rest_unfilled_quantity():
    book = OrderBook()
    book.submit_limit("sell", 100.00, 2, order_id="ask")
    report = book.submit_limit("buy", 100.00, 5, allow_resting=False)
    assert report.filled_quantity == 2
    assert report.resting_quantity == 0
    assert report.unfilled_quantity == 3
    assert report.status == "partially_filled"
    assert not book.snapshot().bids


def test_external_order_inventory_tracks_partial_and_full_market_fills():
    config = SyntheticLOBConfig(seed=123, volatility=0.8)
    generator = SyntheticLOBGenerator(config)
    events = list(generator.generate_events(2_000))
    added_ids = {
        event.order_id
        for event in events
        if event.event_type is EventType.ADD_LIMIT
    }
    active_ids = set(generator._active_external_orders)
    live_external_ids = {
        order_id for order_id in added_ids if generator._reference_book.has_order(order_id)
    }
    assert active_ids == live_external_ids


def test_market_order_cannot_reuse_a_live_limit_order_id():
    book = OrderBook()
    book.submit_limit("sell", 100.00, 10, order_id="reserved")
    with pytest.raises(ValueError, match="duplicate live order_id"):
        book.submit_market("buy", 1, order_id="reserved")


def test_config_rejects_invalid_depth_geometry_and_non_integer_depth():
    with pytest.raises(ValueError, match="too low"):
        SyntheticLOBConfig(initial_mid=0.02, tick_size=0.01, depth_levels=5)
    with pytest.raises(ValueError, match="must be integers"):
        SyntheticLOBConfig(depth_levels=2.5)


def test_snapshot_and_intents_are_json_friendly():
    book = OrderBook()
    book.submit_limit("sell", 100.00, 10, order_id="ask")
    intent = OrderIntent(Side.BUY, 2, order_type="limit", limit_price=99.99)
    json.dumps(book.snapshot().to_dict())
    json.dumps(intent.to_dict())
