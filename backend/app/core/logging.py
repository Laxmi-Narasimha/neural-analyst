"""Structured logging with request context."""

from __future__ import annotations

import json
import logging
import sys
import time
import traceback
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Callable, Optional, ParamSpec, TypeVar
from uuid import uuid4

from pydantic import BaseModel

from app.core.config import settings

# Type variables for decorator typing
P = ParamSpec("P")
T = TypeVar("T")

# Context variables for request tracking (thread-safe)
request_id_ctx: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
user_id_ctx: ContextVar[Optional[str]] = ContextVar("user_id", default=None)
session_id_ctx: ContextVar[Optional[str]] = ContextVar("session_id", default=None)


class LogContext(BaseModel):
    """Structured log context for correlation and debugging."""

    request_id: Optional[str] = None
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    component: Optional[str] = None
    operation: Optional[str] = None
    duration_ms: Optional[float] = None
    extra: dict[str, Any] = {}

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary, excluding None values."""
        return {k: v for k, v in self.model_dump().items() if v is not None and v != {}}


class JSONFormatter(logging.Formatter):
    """One JSON object per line, for log collectors."""

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": _timestamp(record).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "function": record.funcName,
            "line": record.lineno,
        }
        for key, value in (
            ("request_id", request_id_ctx.get()),
            ("user_id", user_id_ctx.get()),
            ("session_id", session_id_ctx.get()),
        ):
            if value:
                log_data[key] = value

        context = getattr(record, "context", None)
        if isinstance(context, LogContext):
            log_data["context"] = context.to_dict()
        if extra := getattr(record, "extra_data", None):
            log_data["extra"] = extra
        if record.exc_info and record.exc_info[0]:
            log_data["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "traceback": traceback.format_exception(*record.exc_info),
            }
        return json.dumps(log_data, default=str)


class TextFormatter(logging.Formatter):
    """Readable lines for a terminal, coloured only when one is attached."""

    COLORS = {
        "DEBUG": "\033[36m",
        "INFO": "\033[32m",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[35m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        level = f"{record.levelname:8}"
        if sys.stdout.isatty():
            level = f"{self.COLORS.get(record.levelname, '')}{level}{self.RESET}"

        parts = [
            _timestamp(record).strftime("%Y-%m-%d %H:%M:%S"),
            level,
            f"{record.name}:{record.lineno}",
        ]
        if request_id := request_id_ctx.get():
            parts.append(f"[{request_id[:8]}]")
        parts.append(record.getMessage())
        if extra := getattr(record, "extra_data", None):
            parts.append(" ".join(f"{k}={v}" for k, v in extra.items()))

        line = " ".join(parts)
        if record.exc_info:
            line += "\n" + "".join(traceback.format_exception(*record.exc_info))
        return line


def _timestamp(record: logging.LogRecord) -> datetime:
    return datetime.fromtimestamp(record.created, tz=timezone.utc)


class StructuredLogger:
    """Standard library logger that takes extra fields as keyword arguments."""

    def __init__(self, name: str, level: int = logging.INFO, use_json: bool = False) -> None:
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)
        self._logger.propagate = False
        self._logger.handlers.clear()

        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter() if use_json else TextFormatter())
        self._logger.addHandler(handler)

    def _log(
        self,
        level: int,
        message: str,
        context: Optional[LogContext],
        extra: dict[str, Any],
        exc_info: bool = False,
    ) -> None:
        # stacklevel 3: report the line that called info(), warning() and so on.
        self._logger.log(
            level,
            message,
            exc_info=exc_info,
            extra={"context": context, "extra_data": extra},
            stacklevel=3,
        )

    def debug(self, message: str, context: Optional[LogContext] = None, **extra: Any) -> None:
        self._log(logging.DEBUG, message, context, extra)

    def info(self, message: str, context: Optional[LogContext] = None, **extra: Any) -> None:
        self._log(logging.INFO, message, context, extra)

    def warning(self, message: str, context: Optional[LogContext] = None, **extra: Any) -> None:
        self._log(logging.WARNING, message, context, extra)

    def error(
        self,
        message: str,
        context: Optional[LogContext] = None,
        exc_info: bool = False,
        **extra: Any,
    ) -> None:
        self._log(logging.ERROR, message, context, extra, exc_info)

    def exception(self, message: str, context: Optional[LogContext] = None, **extra: Any) -> None:
        """Log an error with the current traceback."""
        self._log(logging.ERROR, message, context, extra, exc_info=True)


def log_execution_time(
    logger: Optional[StructuredLogger] = None,
    operation_name: Optional[str] = None,
    log_args: bool = False,
    log_result: bool = False,
    warn_threshold_ms: float = 1000.0,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """
    Log how long the decorated function takes.

    Args:
        logger: Logger instance (uses default if None)
        operation_name: Custom operation name (uses function name if None)
        log_args: Whether to log function arguments
        log_result: Whether to log function result
        warn_threshold_ms: Threshold in ms for warning log level
    """

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        _logger = logger or StructuredLogger(func.__module__)
        _operation = operation_name or func.__name__

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            start_time = time.perf_counter()

            context = LogContext(operation=_operation, request_id=request_id_ctx.get())

            extra: dict[str, Any] = {}
            if log_args:
                extra["args"] = str(args)[:200]
                extra["kwargs"] = str(kwargs)[:200]

            _logger.debug(f"Starting {_operation}", context=context, **extra)

            try:
                result = func(*args, **kwargs)

                duration_ms = (time.perf_counter() - start_time) * 1000
                context.duration_ms = round(duration_ms, 2)

                if log_result:
                    extra["result"] = str(result)[:200]

                log_method = _logger.warning if duration_ms > warn_threshold_ms else _logger.info
                log_method(
                    f"Completed {_operation} in {duration_ms:.2f}ms", context=context, **extra
                )

                return result

            except Exception as e:
                duration_ms = (time.perf_counter() - start_time) * 1000
                context.duration_ms = round(duration_ms, 2)

                _logger.error(
                    f"Failed {_operation} after {duration_ms:.2f}ms: {str(e)}",
                    context=context,
                    exc_info=True,
                )
                raise

        return wrapper

    return decorator


def set_request_context(
    request_id: Optional[str] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> None:
    """Set request context for all logs in the current context."""
    if request_id:
        request_id_ctx.set(request_id)
    if user_id:
        user_id_ctx.set(user_id)
    if session_id:
        session_id_ctx.set(session_id)


def clear_request_context() -> None:
    """Clear request context after request completion."""
    request_id_ctx.set(None)
    user_id_ctx.set(None)
    session_id_ctx.set(None)


def generate_request_id() -> str:
    """Generate unique request ID for correlation."""
    return str(uuid4())


def get_logger(
    name: str, use_json: Optional[bool] = None, level: Optional[int] = None
) -> StructuredLogger:
    """Return a logger named ``name``. LOG_LEVEL and LOG_FORMAT apply unless overridden here."""
    if use_json is None:
        use_json = settings.log_format.lower() == "json"
    if level is None:
        level = getattr(logging, settings.log_level.value)
    return StructuredLogger(name=name, level=level, use_json=use_json)
