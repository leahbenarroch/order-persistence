"""Price-time priority L3 order book.

Prices are integer cents, sizes integer satoshis (1e-8 BTC): exact arithmetic, no float drift.
Each price level is an insertion-ordered dict {order_key: size}, so iteration order is the FIFO queue.
"""
from sortedcontainers import SortedDict

BID, ASK = 0, 1


class L3Book:
    def __init__(self):
        self.clear()

    def clear(self):
        self.levels = (SortedDict(), SortedDict())   # price -> {key: size}
        self.level_size = ({}, {})                   # price -> total size
        self.where = {}                              # key -> (side, price)

    def __len__(self):
        return len(self.where)

    def __contains__(self, key):
        return key in self.where

    def add(self, key, side, price, size):
        """Append to the back of the queue at `price`. Re-adding an existing key replaces it."""
        if key in self.where:
            self.remove(key)
        lvl = self.levels[side].get(price)
        if lvl is None:
            lvl = self.levels[side][price] = {}
            self.level_size[side][price] = 0
        lvl[key] = size
        self.level_size[side][price] += size
        self.where[key] = (side, price)

    def remove(self, key):
        """Remove an order; returns its remaining size, or None if unknown."""
        loc = self.where.pop(key, None)
        if loc is None:
            return None
        side, price = loc
        lvl = self.levels[side][price]
        size = lvl.pop(key)
        if lvl:
            self.level_size[side][price] -= size
        else:
            del self.levels[side][price]
            del self.level_size[side][price]
        return size

    def size_of(self, key):
        loc = self.where.get(key)
        return None if loc is None else self.levels[loc[0]][loc[1]][key]

    def reduce(self, key, amount):
        """Partial fill / size decrease keeping queue priority. Removes the order at zero."""
        loc = self.where.get(key)
        if loc is None:
            return False
        side, price = loc
        lvl = self.levels[side][price]
        new = lvl[key] - amount
        if new <= 0:
            self.remove(key)
        else:
            lvl[key] = new
            self.level_size[side][price] -= amount
        return True

    def modify(self, key, new_price, new_size):
        """Coinbase `change`: a size decrease at the same price keeps priority;
        a price change or size increase sends the order to the back of the queue."""
        loc = self.where.get(key)
        if loc is None:
            return False
        side, price = loc
        old = self.levels[side][price][key]
        if new_price == price and new_size <= old:
            if new_size < old:
                self.reduce(key, old - new_size)
            return True
        self.remove(key)
        if new_size > 0:
            self.add(key, side, new_price, new_size)
        return True

    def best(self, side):
        lv = self.levels[side]
        if not lv:
            return None
        return lv.peekitem(-1)[0] if side == BID else lv.peekitem(0)[0]

    def crossed(self):
        b, a = self.best(BID), self.best(ASK)
        return b is not None and a is not None and b >= a

    def queue_ahead(self, key):
        """Total size queued in front of `key` at its price level."""
        side, price = self.where[key]
        ahead = 0
        for k, s in self.levels[side][price].items():
            if k == key:
                return ahead
            ahead += s
        raise KeyError(key)

    def levels_within(self, side, lo, hi):
        """Price levels with lo <= price <= hi, ordered from the best price outward."""
        return self.levels[side].irange(minimum=lo, maximum=hi, reverse=(side == BID))
