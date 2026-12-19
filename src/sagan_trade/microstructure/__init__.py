"""Synthetic limit-order-book simulation and event-driven backtesting."""

from .backtest import LOBBacktester, LOBBacktestResult, OrderIntent, Strategy
from .orderbook import BookSnapshot, ExecutionReport, Order, OrderBook, Side, Trade
from .synthetic import EventType, SyntheticEvent, SyntheticLOBConfig, SyntheticLOBGenerator

__all__ = [
    "BookSnapshot",
    "EventType",
    "ExecutionReport",
    "LOBBacktestResult",
    "LOBBacktester",
    "Order",
    "OrderBook",
    "OrderIntent",
    "Side",
    "Strategy",
    "SyntheticEvent",
    "SyntheticLOBConfig",
    "SyntheticLOBGenerator",
    "Trade",
]
