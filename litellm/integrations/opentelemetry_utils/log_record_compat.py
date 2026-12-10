"""Correlate an OTel ``LogRecord`` with a span across opentelemetry-python versions.

opentelemetry-api 1.46 removed ``trace_id``/``span_id``/``trace_flags`` from
``LogRecord.__init__``; the span now travels in ``context``. Releases that still
take the three keyword arguments keep getting exactly those, so nothing changes
for them.
"""

import inspect
from functools import cache
from typing import Any


@cache
def _takes_span_ids(log_record_cls: type) -> bool:
    params = inspect.signature(log_record_cls.__init__).parameters
    return "trace_id" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def log_record_span_kwargs(log_record_cls: type, span_context: Any) -> dict[str, Any]:
    """Keyword arguments that tie a ``log_record_cls(...)`` to ``span_context``."""
    if _takes_span_ids(log_record_cls):
        return {
            "trace_id": span_context.trace_id,
            "span_id": span_context.span_id,
            "trace_flags": span_context.trace_flags,
        }
    from opentelemetry.trace import NonRecordingSpan, set_span_in_context

    return {"context": set_span_in_context(NonRecordingSpan(span_context))}
