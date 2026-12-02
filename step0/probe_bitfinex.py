"""Probe Bitfinex raw order book (prec=R0, one entry per order) + public trades.

Raw book updates are [ORDER_ID, PRICE, AMOUNT]; PRICE == 0 means the order was
removed (filled OR cancelled -- the feed does not say which). Amount > 0 = bid,
< 0 = ask. Public trades do NOT carry order ids, so fills must be inferred.
"""
import asyncio
import sys

from common import probe

URL = "wss://api-pub.bitfinex.com/ws/2"
SUB = [
    {"event": "subscribe", "channel": "book", "symbol": "tBTCUSD", "prec": "R0", "len": "250"},
    {"event": "subscribe", "channel": "trades", "symbol": "tBTCUSD"},
]

_channels = {}  # chanId -> channel name, filled from 'subscribed' events


def classify(msg):
    if isinstance(msg, dict):
        if msg.get("event") == "subscribed":
            _channels[msg["chanId"]] = msg["channel"]
        return f"event:{msg.get('event')}"
    chan = _channels.get(msg[0], "?")
    payload = msg[1]
    if payload == "hb":
        return f"{chan}:heartbeat"
    if chan == "book":
        if isinstance(payload[0], list):
            return "book:snapshot"
        order_id, price, amount = payload
        side = "bid" if amount > 0 else "ask"
        return f"book:{'remove' if price == 0 else 'add/update'}:{side}"
    if chan == "trades":
        if isinstance(payload, list) and payload and isinstance(payload[0], list):
            return "trades:snapshot"
        return f"trades:{payload}"  # 'te' / 'tu'
    return f"{chan}:?"


if __name__ == "__main__":
    asyncio.run(probe("bitfinex", URL, SUB, classify, seconds=int(sys.argv[1]) if len(sys.argv) > 1 else 30))
