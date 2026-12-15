from collections import OrderedDict


class KVCapacityError(RuntimeError):
    pass


class PageArena:
    """Page zero is a read-only, zero-filled entry for unused table cells."""

    def __init__(self, total_pages):
        if total_pages < 2:
            raise ValueError("KV pool needs a sentinel and at least one data page")
        self._refs = [0] * total_pages
        self._free = OrderedDict.fromkeys(range(1, total_pages))

    def allocate(self, preferred=None):
        if not self._free:
            raise KVCapacityError("all physical KV pages are in use")
        if preferred in self._free:
            page = preferred
            del self._free[page]
        else:
            page, _ = self._free.popitem(last=False)
        self._refs[page] = 1
        return page

    def _validate_live(self, pages):
        for page in pages:
            if not 0 < page < len(self._refs) or self._refs[page] < 1:
                raise ValueError(f"KV page {page} does not have a live owner")

    def retain(self, pages):
        pages = tuple(pages)
        self._validate_live(pages)
        for page in pages:
            self._refs[page] += 1

    def release(self, pages):
        pages = tuple(pages)
        if len(set(pages)) != len(pages):
            raise ValueError("a KV owner cannot release the same page twice")
        self._validate_live(pages)
        for page in pages:
            self._refs[page] -= 1
            if self._refs[page] == 0:
                self._free[page] = None

    def check_private(self, page):
        self._validate_live((page,))
        if self._refs[page] != 1:
            raise RuntimeError("cannot append to a shared KV page")

    @property
    def free_pages(self):
        return len(self._free)

    @property
    def capacity(self):
        return len(self._refs) - 1


class PrefixEntries:
    """Keep only sealed prefixes. Eviction releases the cache's ownership."""

    def __init__(self, arena, page_size, limit):
        if page_size < 1 or limit < 1:
            raise ValueError("positive page size and prefix capacity are required")
        self.arena = arena
        self.page_size = page_size
        self.limit = limit
        self._entries = OrderedDict()
        from rings_index import Published
        self._published=Published()

    def put(self, tokens, pages, checkpoint, *, namespace=None, replace=False):
        key = namespace, tuple(tokens)
        pages = tuple(pages)
        if not pages or len(set(pages)) != len(pages) or len(key[1]) != len(pages) * self.page_size:
            raise ValueError("prefix must contain complete, distinct physical pages")
        previous = self._entries.get(key)
        if previous is not None and not replace:
            self._entries.move_to_end(key)
            return
        self.arena.retain(pages)
        self._entries[key] = (pages, checkpoint)
        if previous is not None:
            self._entries.move_to_end(key)
            self.arena.release(previous[0])
        while len(self._entries) > self.limit:

            children = {}
            for (scope, ids), (owned, payload) in self._entries.items():
                if len(owned) > 1:
                    parent = scope, owned[:-1]
                    children[parent] = children.get(parent, 0) + 1
            for candidate, (owned, payload) in self._entries.items():
                if children.get((candidate[0], owned)) == 1 and payload[0].prefix_readout is None:
                    self._entries.pop(candidate)
                    self.arena.release(owned)
                    break
            else:
                self.evict()
        self._published.publish(self._entries)

    def exact(self, tokens, *, namespace=None):
        key = namespace, tuple(tokens)
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
        return entry

    def match(self, tokens, *, touch=True, namespace=None):

        maximum = len(tokens) - 1
        compared = None
        for key in sorted(self._entries, key=lambda item: len(item[1]), reverse=True):
            scope, prefix = key
            if scope != namespace:
                continue
            length = len(prefix)
            if length > maximum:
                continue
            if compared is None or len(compared) != length:
                compared = tuple(tokens[:length])
            if prefix == compared:
                if touch:
                    self._entries.move_to_end(key)
                return self._entries[key]
        return None

    def device_window_count(self):
        return sum(not entry[1][0].host_windows for entry in self._entries.values())

    def reserve(self, tokens, namespace, readout, adjacent):
        key = namespace, tuple(tokens)
        old = self._entries.get(key)
        if old is not None:
            if not readout or old[1][0].prefix_readout is not None:
                if not adjacent:
                    old[1][0].adjacent = False
                self._entries.move_to_end(key)
                return False
            victim = key
        elif len(self._entries) < self.limit:
            return True
        else:
            victim = next((k for k, value in self._entries.items()
                           if getattr(value[1][0], "adjacent", False)), None)
            if victim is None:
                if adjacent:
                    return False
                victim = next(iter(self._entries))
        pages, _ = self._entries.pop(victim)
        self.arena.release(pages)
        self._published.publish(self._entries)
        return True

    def evict(self):
        if not self._entries:
            return False
        _, (pages, _) = self._entries.popitem(last=False)
        self.arena.release(pages)
        self._published.publish(self._entries)
        return True

    def claim(self, preferred=None):
        while not self.arena.free_pages and self.evict():
            pass
        return self.arena.allocate(preferred)
