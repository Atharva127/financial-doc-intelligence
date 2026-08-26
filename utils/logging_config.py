"""
utils/logging_config.py

Centralized logging setup for the entire project.

Usage in any module:
    from utils.logging_config import get_logger
    logger = get_logger(__name__)

    logger.info("ColQwen2 loaded successfully")
    logger.warning("Retrying OpenAI call", extra={"attempt": 2, "delay": 4.0})
    logger.error("Agent failed", extra={"component": "table_agent", "error": str(e)})
"""

import functools
import logging
import os
import time
from datetime import datetime


# ── Log format ────────────────────────────────────────────────────────────────
# Human-readable in development, easy to parse in production
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Log level from environment - default INFO, set LOG_LEVEL=DEBUG for verbose
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()


def setup_logging():
    """
    Initialize logging for the application.
    Call once at startup in main.py and entry point scripts.
    """
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format=LOG_FORMAT,
        datefmt=DATE_FORMAT,
        handlers=[
            logging.StreamHandler(),               # console output
        ]
    )

    # Suppress noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Get a named logger for a module.

    Args:
        name: typically __name__ from the calling module

    Returns:
        Configured logger instance
    """
    # Shorten names like "ingestion.embedder" to "embedder" for cleaner logs
    short_name = name.split(".")[-1] if "." in name else name
    return logging.getLogger(short_name)


# ── Retry decorator ───────────────────────────────────────────────────────────

def with_retry(
    max_attempts: int = 3,
    base_delay: float = 2.0,
    retryable_exceptions: tuple = (Exception,)
):
    """
    Decorator that retries a function with exponential backoff.

    Args:
        max_attempts:          Maximum number of attempts (including first)
        base_delay:            Base delay in seconds. Actual delay = base_delay^attempt
                               attempt=0 -> 1s, attempt=1 -> 2s, attempt=2 -> 4s
        retryable_exceptions:  Exception types that trigger a retry.
                               Non-listed exceptions fail immediately.

    Usage:
        @with_retry(max_attempts=3, base_delay=2.0)
        def call_openai(...):
            ...
    """
    _logger = get_logger("retry")

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None

            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)

                except retryable_exceptions as e:
                    last_exception = e

                    if attempt == max_attempts - 1:
                        _logger.error(
                            f"{func.__name__} failed after {max_attempts} attempts: {e}"
                        )
                        raise

                    delay = base_delay ** attempt
                    _logger.warning(
                        f"{func.__name__} attempt {attempt + 1}/{max_attempts} failed: "
                        f"{type(e).__name__}: {e}. Retrying in {delay:.1f}s"
                    )
                    time.sleep(delay)

                except Exception as e:
                    # Non-retryable exception - fail immediately
                    _logger.error(
                        f"{func.__name__} failed with non-retryable error: "
                        f"{type(e).__name__}: {e}"
                    )
                    raise

            raise last_exception

        return wrapper
    return decorator


# ── Timer context manager ─────────────────────────────────────────────────────

class Timer:
    """
    Context manager for timing code blocks.

    Usage:
        with Timer() as t:
            result = expensive_call()
        logger.info(f"Call completed in {t.elapsed:.2f}s")
    """
    def __enter__(self):
        self._start = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = round(time.time() - self._start, 2)
