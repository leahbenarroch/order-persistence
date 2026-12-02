"""Probe Bitstamp public individual-order feed (live_orders) + trades (live_trades).

live_orders gives order_created / order_changed / order_deleted per order id.
live_trades carries buy_order_id / sell_order_id, which lets us tell a deleted
order that was FILLED apart from one that was CANCELLED.
"""
import asyncio
import sys

from common import probe

URL = "wss://ws.bitstamp.net"
SUB = [
    {"event": "bts:subscribe", "data": {"channel": "live_orders_btcusd"}},
    {"event": "bts:subscribe", "data": {"channel": "live_trades_btcusd"}},
]


def classify(msg):
    ch = msg.get("channel", "")
    ev = msg.get("event", "?")
    return f"{ch}:{ev}" if ch else ev


if __name__ == "__main__":
    asyncio.run(probe("bitstamp", URL, SUB, classify, seconds=int(sys.argv[1]) if len(sys.argv) > 1 else 30))
