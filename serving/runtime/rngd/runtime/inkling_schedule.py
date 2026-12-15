from collections.abc import Iterator, Sequence


DENSE_LIMIT = 1024
BATCH_WIDTHS = (1, 2, 4)


def dense_bucket(required: int) -> int:
    return max(32, 1 << (required - 1).bit_length())


def execution_ranges(required: Sequence[int], physical_width: int, paged_budget=None,
                     cached_pages=None) -> Iterator[range]:
    """Batch consecutive dense lanes in one bucket. Paged lanes own KV serially."""
    if physical_width not in BATCH_WIDTHS or any(length < 1 for length in required):
        raise ValueError("expected physical width 1, 2 or 4 and positive context lengths")
    def cached(index):
        if cached_pages is None:
            return set()
        return set(cached_pages(index) if callable(cached_pages) else cached_pages[index])
    start = 0
    while start < len(required):
        end = start + 1
        if physical_width > 1 and required[start] <= DENSE_LIMIT:
            bucket = dense_bucket(required[start])
            while (
                end < min(len(required), start + physical_width)
                and required[end] <= DENSE_LIMIT
                and dense_bucket(required[end]) == bucket
            ):
                end += 1
            width = max(width for width in BATCH_WIDTHS if width <= end - start)
            end = start + width
        elif physical_width > 1 and paged_budget is not None:
            limit, page = paged_budget
            reused = cached(start)
            used = (required[start] + page - 1) // page
            while end < min(len(required), start + physical_width) and required[end] > DENSE_LIMIT:
                prefix = cached(end)
                pages = (required[end] + page - 1) // page - len(prefix & reused)
                if used + pages > limit:
                    break
                used += pages
                reused.update(prefix)
                end += 1
            end = start + max(width for width in BATCH_WIDTHS if width <= end - start)
        yield range(start, end)
        start = end
