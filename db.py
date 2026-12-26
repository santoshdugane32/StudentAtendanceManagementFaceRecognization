"""Pooled PostgreSQL + pgvector connection management."""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Iterator

import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2 import pool
from psycopg2.extensions import connection as PgConnection

from config import Settings

logger = logging.getLogger("face_service.db")


class DatabaseUnavailableError(RuntimeError):
    """Raised when a database connection cannot be established."""


class DatabasePool:
    """Thread-safe PostgreSQL connection pool with pgvector registration."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pool: pool.ThreadedConnectionPool | None = None
        self._lock = threading.Lock()

    def init_pool(self) -> None:
        if self._pool is not None:
            return
        with self._lock:
            if self._pool is not None:
                return
            try:
                pool_kwargs: dict[str, object] = {
                    "minconn": self._settings.db_pool_min,
                    "maxconn": self._settings.db_pool_max,
                    "host": self._settings.db_host,
                    "port": self._settings.db_port,
                    "dbname": self._settings.db_name,
                    "user": self._settings.db_user,
                    "password": self._settings.db_password,
                    "connect_timeout": self._settings.db_connect_timeout,
                    "options": f"-c statement_timeout={self._settings.db_statement_timeout_ms}",
                }
                sslmode = (self._settings.db_sslmode or "").strip().lower()
                if sslmode:
                    pool_kwargs["sslmode"] = sslmode
                sslrootcert = (self._settings.db_sslrootcert or "").strip()
                if sslrootcert and sslmode != "disable":
                    pool_kwargs["sslrootcert"] = sslrootcert

                self._pool = pool.ThreadedConnectionPool(**pool_kwargs)
                logger.info(
                    "Initialized PostgreSQL connection pool (min=%s, max=%s)",
                    self._settings.db_pool_min,
                    self._settings.db_pool_max,
                )
            except psycopg2.Error as exc:
                logger.error("Failed to initialize database pool: %s", type(exc).__name__)
                raise DatabaseUnavailableError(
                    "Could not connect to the face database."
                ) from exc

    def close(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.closeall()
                self._pool = None
                logger.info("Closed PostgreSQL connection pool")

    @contextmanager
    def connection(self) -> Iterator[PgConnection]:
        if self._pool is None:
            self.init_pool()

        assert self._pool is not None
        conn: PgConnection | None = None
        broken = False

        try:
            conn = self._pool.getconn()
            if conn.closed:
                broken = True
                raise DatabaseUnavailableError("Database connection is closed")
            register_vector(conn)
            yield conn
        except DatabaseUnavailableError:
            raise
        except psycopg2.OperationalError as exc:
            broken = True
            logger.error("Database operational error: %s", type(exc).__name__)
            if conn is not None and not conn.closed:
                try:
                    conn.rollback()
                except psycopg2.Error:
                    pass
            raise
        except Exception:
            if conn is not None and not conn.closed:
                try:
                    conn.rollback()
                except psycopg2.Error:
                    broken = True
            raise
        finally:
            if conn is not None and self._pool is not None:
                try:
                    self._pool.putconn(conn, close=broken)
                except (psycopg2.Error, pool.PoolError):
                    logger.warning("Failed to return connection to pool cleanly")

    def check_health(self) -> dict[str, object]:
        """Verify PostgreSQL connectivity and that the pgvector extension is installed."""
        try:
            with self.connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT 1")
                    cursor.execute(
                        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
                    )
                    row = cursor.fetchone()
            if row is None:
                return {"database": "UP", "pgvector": "MISSING"}
            return {"database": "UP", "pgvector": "UP"}
        except (DatabaseUnavailableError, psycopg2.Error) as exc:
            logger.error("Database health check failed: %s", type(exc).__name__)
            return {"database": "DOWN", "pgvector": "UNKNOWN"}
