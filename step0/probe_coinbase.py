"""Probe Coinbase Exchange 'full' channel (order-by-order) without authentication.

If Coinbase requires auth for this channel, we expect an error message back
instead of received/open/match/done events.
"""
import asyncio
import sys

from common import probe

URL = "wss://ws-feed.exchange.coinbase.com"
SUB = [{"type": "subscribe", "product_ids": ["BTC-USD"], "channels": ["full", "heartbeat"]}]


def classify(msg):
    t = msg.get("type", "?")
    if t == "error":
        return f"error: {msg.get('message')} / {msg.get('reason')}"
    return t


if __name__ == "__main__":
    asyncio.run(probe("coinbase", URL, SUB, classify, seconds=int(sys.argv[1]) if len(sys.argv) > 1 else 30))
