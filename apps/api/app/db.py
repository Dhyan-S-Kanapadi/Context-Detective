from dataclasses import dataclass
import math

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


def session_factory(database_url: str):
    """Operator/CLI factory; bulk ingestion and migrations set their own budgets."""
    return sessionmaker(bind=create_engine(database_url, pool_pre_ping=True), expire_on_commit=False)


@dataclass(frozen=True)
class RuntimeDbLimits:
    """Per-process service budgets. PostgreSQL timeouts are per statement."""
    pool_size: int = 5
    pool_timeout_seconds: float = 5
    connect_timeout_seconds: int = 5
    statement_timeout_ms: int = 30000
    lock_timeout_ms: int = 5000

    def __post_init__(self):
        for name, value, low, high in (
            ("pool_size", self.pool_size, 1, 32),
            ("connect_timeout_seconds", self.connect_timeout_seconds, 2, 60),
            ("statement_timeout_ms", self.statement_timeout_ms, 100, 120000),
            ("lock_timeout_ms", self.lock_timeout_ms, 100, 30000),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"invalid runtime database limit: {name}")
        if (isinstance(self.pool_timeout_seconds, bool)
                or not isinstance(self.pool_timeout_seconds, (int, float))
                or not math.isfinite(self.pool_timeout_seconds)
                or not .05 <= self.pool_timeout_seconds <= 60):
            raise ValueError("invalid runtime database limit: pool_timeout_seconds")
        if self.lock_timeout_ms > self.statement_timeout_ms:
            raise ValueError("lock timeout must not exceed statement timeout")


def runtime_session_factory(database_url: str, *, limits: RuntimeDbLimits = RuntimeDbLimits()):
    """A bounded PostgreSQL pool for the long-lived API or worker process.

    Preserve trusted operator-supplied PostgreSQL startup options, but append
    runtime timeouts last so they cannot accidentally be disabled there.
    Limits are internal code configuration, not per-request input.
    """
    url = make_url(database_url)
    if url.get_backend_name() != "postgresql":
        raise ValueError("runtime database must be PostgreSQL")
    options = url.query.get("options", "")
    if not isinstance(options, str):
        raise ValueError("runtime database options must be a single value")
    options = (options + f" -c statement_timeout={limits.statement_timeout_ms}"
               f" -c lock_timeout={limits.lock_timeout_ms}").strip()
    engine = create_engine(
        url, pool_pre_ping=True, pool_size=limits.pool_size, max_overflow=0,
        pool_timeout=limits.pool_timeout_seconds,
        connect_args={"connect_timeout": limits.connect_timeout_seconds,
                      "options": options},
        hide_parameters=True,
    )
    return sessionmaker(bind=engine, expire_on_commit=False)
