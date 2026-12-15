from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import time
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from inkling_schedule import DENSE_LIMIT

_LOG = logging.getLogger("uvicorn.error")
_MODE = os.getenv("INKLING_PROFILE", "off")
_STRIDE = max(1, int(os.getenv("INKLING_PROFILE_STRIDE", "32")))
_LIMIT = max(0, int(os.getenv("INKLING_PROFILE_MAX_EVENTS", "512")))
_PROGRESS = max(0, int(os.getenv("INKLING_PROFILE_PROGRESS_SECONDS", "15")))
_POSITIONS = {int(x) for x in os.getenv("INKLING_PROFILE_POSITIONS", "").split(",") if x}
_LAYERS = {int(x) for x in os.getenv("INKLING_PROFILE_LAYERS", "0,5,6,11,18,20,23").split(",") if x}
_RUN = os.getenv("INKLING_PROFILE_RUN_ID", "")
_SOURCE = os.getenv("INKLING_SOURCE_ID", "")
_STAGE_MARKERS = os.getenv("INKLING_PROFILE_STAGE_MARKERS") == "1"
_SDK_TRACE_PATH = os.getenv("INKLING_SDK_TRACE")
_SDK_TRACE_WIDTH = int(os.getenv("INKLING_SDK_TRACE_WIDTH", "8"))
_SDK_TRACE_AFTER = int(os.getenv("INKLING_SDK_TRACE_AFTER", "16"))
_sdk_trace_steps = 0
_MAX_OUTPUT_GAPS = 512
if _MODE not in {"off", "host", "device", "fence"}:
    raise ValueError("INKLING_PROFILE must be off, host, device or fence")

_CURRENT = ContextVar("inkling_profile", default=None)
_LOCATION = ContextVar("inkling_location", default={})
_SDK_TRACE_ACTIVE = ContextVar("inkling_sdk_trace_active", default=False)


def _publish(kind, trace_id, **data):
    payload = {"kind": kind, "trace_id": trace_id, "run_id": _RUN, "source_id": _SOURCE, "mode": _MODE, **data}
    _LOG.info("INKLING_PROFILE %s", json.dumps(payload, separators=(",", ":")))


@contextmanager
def sdk_decode_trace(device, width):
    global _sdk_trace_steps
    if not _SDK_TRACE_PATH or width != _SDK_TRACE_WIDTH:
        yield
        return
    _sdk_trace_steps += 1
    if _sdk_trace_steps != _SDK_TRACE_AFTER:
        yield
        return
    from furiosa.torch import current_stream
    from furiosa.torch.profiler import Profiler, RecordFunction

    stream = current_stream(device)
    stream.synchronize()
    token = _SDK_TRACE_ACTIVE.set(True)
    try:
        with Profiler(_SDK_TRACE_PATH), RecordFunction(f"inkling_decode_batch_{width}"):
            yield
            stream.synchronize()
    finally:
        _SDK_TRACE_ACTIVE.reset(token)


def record_program_plan(labels, *, phase, width, shared_chunks=0, partial_tail=False):
    """Count graph nodes at compilation; timing and HBM traffic require separate evidence."""
    if _MODE != "off":
        current = _CURRENT.get()
        _publish("program_plan", current.id if current is not None else None,
                 phase=phase, width=width, shared_chunks=shared_chunks, partial_tail=partial_tail,
                 program_count=len(labels), programs=dict(Counter(labels)))


def sdk_sequence_labels(labels):
    if _SDK_TRACE_ACTIVE.get():
        path = Path(_SDK_TRACE_PATH).with_suffix(".labels.json")
        path.write_text(json.dumps(labels, separators=(",", ":")) + "\n")


@dataclass
class Timing:
    calls: int = 0
    total_ns: int = 0
    maximum_ns: int = 0

    def record(self, elapsed_ns):
        self.calls += 1
        self.total_ns += elapsed_ns
        self.maximum_ns = max(elapsed_ns, self.maximum_ns)

    def report(self):
        return {"calls": self.calls, "total_ms": self.total_ns / 1e6,
                "max_ms": self.maximum_ns / 1e6}


class Trace:
    def __init__(self, trace_id, queued_ns, now):
        self.id = trace_id
        self.start = now
        self.queued_ns = queued_ns
        self.host = {}
        self.device = {}
        self.events = []
        self.events_dropped = 0
        self.phase_events = {}
        self.event_error = None
        self.failure = None
        self.last = None
        self.shape = {}
        self.counts = {}
        self.memory = {}
        self.last_lane_token = {}
        self.first_lane_token = {}
        self.output_gaps_ns = []
        self.next_progress = now + _PROGRESS * 1_000_000_000
        self.clock = None

    def use_stream(self, device):
        if self.clock is None:
            from furiosa.torch import Event, current_stream

            self.clock = (device, Event, current_stream(device))
        return self.clock

    def output_gap_percentiles(self):
        if not self.output_gaps_ns:
            return None
        ordered = sorted(self.output_gaps_ns)
        def percentile(fraction):
            return ordered[math.ceil(len(ordered) * fraction) - 1] / 1e6
        return {"samples": len(ordered), "p50": percentile(.50), "p95": percentile(.95)}

    def sample(self, device, phase):
        if self.event_error is not None:
            return None
        if len(self.events) >= _LIMIT or self.phase_events.get(phase, 0) >= max(1, _LIMIT // 3):
            self.events_dropped += 1
            return None
        try:
            device, event, stream = self.use_stream(device)
            start = event(device)
            start.record(stream)
            self.phase_events[phase] = self.phase_events.get(phase, 0) + 1
            return start
        except Exception as error:
            self.event_error = f"{type(error).__name__}: {str(error)[:240]}"
            return None

    def stop(self, name, start):
        try:
            device, event, stream = self.clock
            stop = event(device)
            stop.record(stream)
            self.events.append((name, start, stop))
        except Exception as error:
            self.event_error = f"{type(error).__name__}: {str(error)[:240]}"

    def collect(self):
        if not self.events:
            return
        try:
            self.clock[2].synchronize()
        except Exception as error:
            self.event_error = f"{type(error).__name__}: {str(error)[:240]}"
            if self.failure is None:
                self.failure = {"span": "device_event_fence", "type": type(error).__name__,
                                "message": str(error)[:400], "last_submission": self.last}
                raise
            return
        for name, start, stop in self.events:
            try:
                start.synchronize()
                stop.synchronize()
                ms = start.elapsed_time(stop)
                self.device.setdefault(name, Timing()).record(int(ms * 1e6))
            except Exception as error:
                self.event_error = f"{type(error).__name__}: {str(error)[:240]}"

    def publish(self, kind, **data):
        _publish(kind, self.id, **data)


def set_shape(**shape):
    trace = _CURRENT.get()
    if trace is not None:
        trace.shape.update(shape)


def count(name, value=1):
    trace = _CURRENT.get()
    if trace is not None:
        trace.counts[name] = trace.counts.get(name, 0) + value


def allocate(name, tensors):
    """Record bytes logically owned by this request, excluding compiler scratch and allocator padding."""
    trace = _CURRENT.get()
    if trace is not None:
        bytes_added = sum(t.numel() * t.element_size() for t in tensors)
        trace.memory[name] = trace.memory.get(name, 0) + bytes_added


def output_token(lane):
    trace = _CURRENT.get()
    if trace is None:
        return
    now = time.perf_counter_ns()
    previous = trace.last_lane_token.get(lane)
    if previous is None:
        trace.first_lane_token[lane] = (now - trace.queued_ns) / 1e6
    else:
        gap = now - previous
        trace.host.setdefault("output_gap", Timing()).record(gap)
        if len(trace.output_gaps_ns) < _MAX_OUTPUT_GAPS:
            trace.output_gaps_ns.append(gap)
    trace.last_lane_token[lane] = now


def current_trace_id():
    trace = _CURRENT.get()
    return trace.id if trace is not None else None


@contextmanager
def location(**fields):
    if _CURRENT.get() is None:
        yield
        return
    where = _LOCATION.get()
    token = _LOCATION.set({**where, **fields})
    try:
        yield
    finally:
        _LOCATION.reset(token)


@contextmanager
def span(name, *, device=None):
    trace = _CURRENT.get()
    if trace is None:
        yield
        return
    fields = _LOCATION.get()
    phase = fields.get("phase", "request")
    position = fields.get("position", 0)
    key = f"{phase}.{name}"
    trace.last = {"span": key, **fields}
    sample = None
    selected_position = position in _POSITIONS if _POSITIONS else position % _STRIDE == 0
    selected_layer = not _LAYERS or "layer" not in fields or fields["layer"] in _LAYERS
    if device is not None and _MODE == "device" and selected_position and selected_layer:
        sample = trace.sample(device, phase)
    marker = device is not None and _STAGE_MARKERS and selected_position and selected_layer
    if marker:
        trace.publish("device_begin", location=trace.last)
    begin = time.perf_counter_ns()
    try:
        yield
        if device is not None and _MODE == "fence":
            trace.use_stream(device)[2].synchronize()
    except Exception as error:
        if trace.failure is None:
            trace.failure = {"span": key, **fields, "type": type(error).__name__,
                             "message": str(error)[:2400]}
        raise
    finally:
        trace.host.setdefault(key, Timing()).record(time.perf_counter_ns() - begin)
        if sample is not None:
            trace.stop(key, sample)
        if marker:
            trace.publish("device_end", location={"span": key, **fields})


def progress(position):
    trace = _CURRENT.get()
    if trace is None or not _PROGRESS:
        return
    now = time.perf_counter_ns()
    if now >= trace.next_progress:
        trace.next_progress = now + _PROGRESS * 1_000_000_000
        trace.publish("progress", position=position, elapsed_ms=(now-trace.start)/1e6,
                      shape=trace.shape, counts=trace.counts, allocated_tensor_bytes=trace.memory,
                      last_stage=trace.last)


def run_profiled(queued_ns, trace_id, function, *args):
    if _MODE == "off":
        return function(*args)
    now = time.perf_counter_ns()
    trace = Trace(trace_id, queued_ns, now)
    context = _CURRENT.set(trace)
    try:
        trace.publish("request_begin", queue_ms=(now-queued_ns)/1e6)
        with span("request"):
            return function(*args)
    finally:


        execution_ns = time.perf_counter_ns() - now
        try:
            trace.collect()
        finally:
            event_collection_ns = time.perf_counter_ns() - now - execution_ns
            trace.publish(
                "request", status="error" if trace.failure else "ok", shape=trace.shape,
                queue_ms=(now-queued_ns)/1e6, worker_ms=execution_ns/1e6,
                event_collection_ms=event_collection_ns/1e6,
                host={key: timing.report() for key, timing in trace.host.items()},
                device_samples={key: timing.report() for key, timing in trace.device.items()},
                counts=trace.counts, allocated_tensor_bytes=trace.memory,
                first_output_ms_by_lane=trace.first_lane_token,
                output_gap_percentiles_ms=trace.output_gap_percentiles(), failure=trace.failure,
                last_stage=trace.last, event_error=trace.event_error, dropped_events=trace.events_dropped,
            )
            _CURRENT.reset(context)


def mode():
    return _MODE


def slow_schedule(trace_id, start_ns, stop_ns, batches, scheduled):
    _publish("slow_schedule", trace_id, start_monotonic_ns=start_ns, stop_monotonic_ns=stop_ns,
             elapsed_ms=(stop_ns - start_ns) / 1e6, physical_batches=batches,
             scheduled_requests=len(scheduled), scheduled_tokens=sum(count for _, _, count in scheduled))


def call(name, function, *args, device=None, **kwargs):
    with span(name, device=device):
        return function(*args, **kwargs)


@contextmanager
def compiling(kernel, *, width=None, bucket=None):
    trace = _CURRENT.get()
    name = getattr(kernel, "__name__", None) or getattr(kernel, "name", None) or type(kernel).__name__
    with location(kernel=name, compile_width=width, compile_bucket=bucket):
        trace_id = trace.id if trace is not None else None
        log_compile = trace is not None or _MODE != "off"
        if log_compile:
            _publish("compile_begin", trace_id, kernel=name, width=width, bucket=bucket, location=_LOCATION.get())
        start = time.perf_counter_ns()
        status = "error"
        try:
            with span("compile"):
                yield
            status = "ok"
        finally:
            if log_compile:
                _publish("compile_end", trace_id, kernel=name, width=width, bucket=bucket, status=status,
                         elapsed_ms=(time.perf_counter_ns()-start)/1e6)


def estimated_paged_kv_bytes(required, element_size=1):
    """Eight visits × K/V × 1,024 channels, at the engine bucket size."""
    if required <= DENSE_LIMIT:
        return 0
    return (1 << (required - 1).bit_length()) * 8 * 2 * 1024 * element_size


class QueueFull(Exception):
    pass


class Admission:
    """Bound queued plus active requests, releasing a slot when the worker actually exits."""

    def __init__(self, maximum):
        from threading import Lock

        self.maximum = maximum
        self.lock = Lock()
        self.pending = 0
        self.active = 0
        self.rejected = 0

    def submit(self, executor, trace_id, function, *args):
        with self.lock:
            if self.maximum and self.pending >= self.maximum:
                self.rejected += 1
                raise QueueFull
            self.pending += 1
        queued_ns = time.perf_counter_ns()

        def execute():
            with self.lock:
                self.active += 1
            try:
                return run_profiled(queued_ns, trace_id, function, *args)
            finally:
                with self.lock:
                    self.active -= 1

        try:
            future = executor.submit(execute)
        except BaseException:
            self._release()
            raise
        future.add_done_callback(lambda _: self._release())
        return future

    def _release(self):
        with self.lock:
            self.pending -= 1

    def snapshot(self):
        with self.lock:
            return {"pending_requests": self.pending, "rejected_requests": self.rejected,
                    "pending_limit": self.maximum, "active_requests": self.active,
                    "queued_requests": self.pending - self.active}
