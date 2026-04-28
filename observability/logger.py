"""
Observability layer for productivity-mcp.

Provides:
- setup_logging(log_path): configures loguru to write serialized JSON logs
- get_tracer(): returns a basic OpenTelemetry tracer named 'productivity-mcp'
- @observe: decorator that logs entry/exception and creates OTel spans for agent methods
"""

from __future__ import annotations

import asyncio
import functools
import traceback
from datetime import datetime, timezone
from typing import Any, Callable

from loguru import logger
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_path: str) -> None:
    """Configure loguru to write serialized JSON log entries to *log_path*.

    Parameters
    ----------
    log_path:
        File path where structured JSON logs will be written.
        The file is created if it does not exist.
    """
    logger.add(log_path, format="{message}", serialize=True)


# ---------------------------------------------------------------------------
# OpenTelemetry tracer
# ---------------------------------------------------------------------------

_tracer: trace.Tracer | None = None


def get_tracer() -> trace.Tracer:
    """Initialize (once) and return a basic OpenTelemetry tracer named ``productivity-mcp``.

    Returns
    -------
    trace.Tracer
        A tracer instance for creating spans.
    """
    global _tracer
    if _tracer is None:
        # Ensure a TracerProvider is set so spans are actually recorded.
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
        _tracer = trace.get_tracer("productivity-mcp")
    return _tracer


# ---------------------------------------------------------------------------
# @observe decorator
# ---------------------------------------------------------------------------

def _input_summary(args: tuple, kwargs: dict, max_len: int = 200) -> str:
    """Build a truncated string summary of the call arguments."""
    # Skip 'self' (first positional arg for instance methods)
    positional = args[1:] if args else ()
    parts: list[str] = []
    if positional:
        parts.append(repr(positional) if len(positional) > 1 else repr(positional[0]))
    if kwargs:
        parts.append(repr(kwargs))
    summary = ", ".join(parts) if parts else ""
    return summary[:max_len]


def observe(func: Callable) -> Callable:
    """Decorator that instruments agent methods with structured logging and OTel spans.

    On entry logs:
        - agent name (class name of ``self``)
        - method name
        - input summary (truncated to 200 chars)
        - invocation timestamp (ISO-8601 UTC)

    On exception logs at ERROR level:
        - component name
        - exception type
        - exception message
        - full stack trace

    Also creates an OpenTelemetry span for each invocation with ``tool.name``
    and ``input.summary`` as span attributes.

    Works transparently on both sync and async methods.
    """

    if asyncio.iscoroutinefunction(func):
        @functools.wraps(func)
        async def async_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            agent_name = type(self).__name__
            method_name = func.__name__
            summary = _input_summary(args, kwargs)
            timestamp = datetime.now(timezone.utc).isoformat()

            logger.info(
                "agent_call",
                agent=agent_name,
                method=method_name,
                input_summary=summary,
                timestamp=timestamp,
            )

            tracer = get_tracer()
            with tracer.start_as_current_span(f"{agent_name}.{method_name}") as span:
                span.set_attribute("tool.name", method_name)
                span.set_attribute("input.summary", summary)
                try:
                    return await func(self, *args, **kwargs)
                except Exception as exc:
                    logger.error(
                        "agent_exception",
                        component=agent_name,
                        exception_type=type(exc).__name__,
                        exception_message=str(exc),
                        stack_trace=traceback.format_exc(),
                    )
                    raise

        return async_wrapper

    else:
        @functools.wraps(func)
        def sync_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            agent_name = type(self).__name__
            method_name = func.__name__
            summary = _input_summary(args, kwargs)
            timestamp = datetime.now(timezone.utc).isoformat()

            logger.info(
                "agent_call",
                agent=agent_name,
                method=method_name,
                input_summary=summary,
                timestamp=timestamp,
            )

            tracer = get_tracer()
            with tracer.start_as_current_span(f"{agent_name}.{method_name}") as span:
                span.set_attribute("tool.name", method_name)
                span.set_attribute("input.summary", summary)
                try:
                    return func(self, *args, **kwargs)
                except Exception as exc:
                    logger.error(
                        "agent_exception",
                        component=agent_name,
                        exception_type=type(exc).__name__,
                        exception_message=str(exc),
                        stack_trace=traceback.format_exc(),
                    )
                    raise

        return sync_wrapper
