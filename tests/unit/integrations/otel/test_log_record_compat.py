"""log_record_span_kwargs keeps the span ids on LogRecords that take them and
falls back to a span-carrying context on opentelemetry-api >= 1.46."""

from opentelemetry import trace
from opentelemetry._logs import LogRecord
from opentelemetry.trace import SpanContext, TraceFlags

from litellm.integrations.opentelemetry_utils.log_record_compat import (
    log_record_span_kwargs,
)

SPAN_CONTEXT = SpanContext(
    trace_id=0x4BF92F3577B34DA6A3CE929D0E0E4736,
    span_id=0x00F067AA0BA902B7,
    is_remote=False,
    trace_flags=TraceFlags(TraceFlags.SAMPLED),
)


class _RecordWithSpanIds:  # opentelemetry-api < 1.46
    def __init__(self, *, timestamp=None, trace_id=None, span_id=None, trace_flags=None, context=None):
        pass


class _RecordWithContextOnly:  # opentelemetry-api >= 1.46
    def __init__(self, *, timestamp=None, context=None):
        pass


class _RecordWithKwargs:
    def __init__(self, **kwargs):
        pass


def test_a_record_that_takes_span_ids_gets_exactly_them():
    assert log_record_span_kwargs(_RecordWithSpanIds, SPAN_CONTEXT) == {
        "trace_id": SPAN_CONTEXT.trace_id,
        "span_id": SPAN_CONTEXT.span_id,
        "trace_flags": SPAN_CONTEXT.trace_flags,
    }


def test_a_record_that_takes_kwargs_keeps_the_span_ids():
    assert set(log_record_span_kwargs(_RecordWithKwargs, SPAN_CONTEXT)) == {"trace_id", "span_id", "trace_flags"}


def test_a_context_only_record_gets_a_context_carrying_the_span():
    kwargs = log_record_span_kwargs(_RecordWithContextOnly, SPAN_CONTEXT)
    assert set(kwargs) == {"context"}
    assert trace.get_current_span(kwargs["context"]).get_span_context() == SPAN_CONTEXT


def test_the_installed_api_log_record_accepts_the_kwargs_and_keeps_the_span():
    record = LogRecord(timestamp=1, **log_record_span_kwargs(LogRecord, SPAN_CONTEXT))
    if getattr(record, "trace_id", None) is not None:
        assert (record.trace_id, record.span_id) == (SPAN_CONTEXT.trace_id, SPAN_CONTEXT.span_id)
    else:
        assert trace.get_current_span(record.context).get_span_context() == SPAN_CONTEXT
