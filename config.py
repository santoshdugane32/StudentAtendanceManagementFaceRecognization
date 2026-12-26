"""Centralized environment-based configuration for the Face Recognition Service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

SERVICE_DIR = Path(__file__).resolve().parent
ENV_FILE = SERVICE_DIR / ".env"

# Load local .env relative to this service directory without overriding real OS env vars.
load_dotenv(dotenv_path=ENV_FILE, override=False)


MIN_SERVICE_API_KEY_LENGTH = 32
_PRODUCTION_ENVS = frozenset({"prod", "production"})
_ALLOWED_SSLMODES = frozenset({"disable", "allow", "prefer", "require", "verify-ca", "verify-full"})
_PRODUCTION_SSLMODES = frozenset({"require", "verify-ca", "verify-full"})
_CA_REQUIRED_SSLMODES = frozenset({"verify-ca", "verify-full"})


def _get_env(primary: str, fallback: str | None = None, default: str = "") -> str:
    value = os.getenv(primary)
    if value is not None and value.strip() != "":
        return value.strip()
    if fallback:
        fallback_value = os.getenv(fallback)
        if fallback_value is not None and fallback_value.strip() != "":
            return fallback_value.strip()
    return default


def _get_int(
    primary: str,
    fallback: str | None,
    default: int,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    raw = _get_env(primary, fallback, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Configuration variable {primary} must be an integer") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"Configuration variable {primary} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"Configuration variable {primary} must be <= {maximum}")
    return value


def _get_float(
    primary: str,
    default: float,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    raw = _get_env(primary, None, str(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Configuration variable {primary} must be a number") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"Configuration variable {primary} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"Configuration variable {primary} must be <= {maximum}")
    return value


def _get_bool(primary: str, default: bool = False) -> bool:
    raw = os.getenv(primary)
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"Configuration variable {primary} must be a boolean (true/false)")


def _get_list(primary: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(primary)
    if raw is None or raw.strip() == "":
        return default
    items = tuple(item.strip() for item in raw.split(",") if item.strip())
    return items or default


@dataclass(frozen=True)
class Settings:
    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str
    db_pool_min: int
    db_pool_max: int
    db_connect_timeout: int
    db_statement_timeout_ms: int
    embedding_dim: int
    similarity_threshold: float
    duplicate_threshold: float
    max_upload_bytes: int
    allowed_mime_types: tuple[str, ...]
    allowed_origins: tuple[str, ...]
    max_image_dimension: int
    service_api_key: str
    service_api_key_header: str
    environment: str = "development"
    docs_enabled: bool = False
    db_sslmode: str = "prefer"
    db_sslrootcert: str = ""

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() in _PRODUCTION_ENVS


def validate_production_settings(settings: Settings) -> None:
    """Fail fast in production if required service-key or DB TLS settings are missing or weak.

    Never includes secret values, key lengths, or certificate contents in error messages.
    """
    sslmode = (settings.db_sslmode or "").strip().lower()
    if sslmode and sslmode not in _ALLOWED_SSLMODES:
        raise ValueError(
            "FACE_DB_SSLMODE must be one of: "
            + ", ".join(sorted(_ALLOWED_SSLMODES))
        )

    if not settings.is_production:
        return
    if not settings.service_api_key or len(settings.service_api_key) < MIN_SERVICE_API_KEY_LENGTH:
        raise ValueError(
            "FACE_SERVICE_API_KEY must be configured with at least "
            f"{MIN_SERVICE_API_KEY_LENGTH} characters in production"
        )
    if sslmode not in _PRODUCTION_SSLMODES:
        raise ValueError(
            "FACE_DB_SSLMODE must be one of require, verify-ca, or verify-full in production"
        )
    if sslmode in _CA_REQUIRED_SSLMODES:
        cert_path = (settings.db_sslrootcert or "").strip()
        if not cert_path:
            raise ValueError(
                f"FACE_DB_SSLROOTCERT must be configured when FACE_DB_SSLMODE is {sslmode}"
            )
        p = Path(cert_path)
        if not p.is_file() or not os.access(p, os.R_OK):
            raise ValueError(
                f"FACE_DB_SSLROOTCERT must point to an existing readable file when FACE_DB_SSLMODE is {sslmode}"
            )


def load_settings() -> Settings:
    pool_min = _get_int("FACE_DB_POOL_MIN", None, 1, minimum=1, maximum=100)
    pool_max = _get_int("FACE_DB_POOL_MAX", None, 10, minimum=1, maximum=100)
    if pool_max < pool_min:
        raise ValueError("FACE_DB_POOL_MAX must be >= FACE_DB_POOL_MIN")

    environment = _get_env("FACE_ENV", "APP_ENV", "development").lower()
    default_sslmode = "require" if environment in _PRODUCTION_ENVS else "prefer"
    db_sslmode = _get_env("FACE_DB_SSLMODE", None, default_sslmode).lower()
    if db_sslmode not in _ALLOWED_SSLMODES:
        raise ValueError(
            "FACE_DB_SSLMODE must be one of: "
            + ", ".join(sorted(_ALLOWED_SSLMODES))
        )
    db_sslrootcert = _get_env("FACE_DB_SSLROOTCERT", None, "")

    return Settings(
        db_host=_get_env("FACE_DB_HOST", "DB_HOST", "localhost"),
        db_port=_get_int("FACE_DB_PORT", "DB_PORT", 5432, minimum=1, maximum=65535),
        db_name=_get_env("FACE_DB_NAME", "DB_NAME", "attendance_db"),
        db_user=_get_env("FACE_DB_USER", "DB_USER", "postgres"),
        db_password=_get_env("FACE_DB_PASSWORD", "DB_PASSWORD", ""),
        db_pool_min=pool_min,
        db_pool_max=pool_max,
        db_connect_timeout=_get_int("FACE_DB_CONNECT_TIMEOUT", None, 5, minimum=1, maximum=60),
        db_statement_timeout_ms=_get_int(
            "FACE_DB_STATEMENT_TIMEOUT_MS", None, 5000, minimum=100, maximum=60000
        ),
        embedding_dim=_get_int("FACE_EMBEDDING_DIM", None, 512, minimum=1, maximum=4096),
        similarity_threshold=_get_float(
            "FACE_SIMILARITY_THRESHOLD", 0.50, minimum=0.0, maximum=1.0
        ),
        duplicate_threshold=_get_float(
            "FACE_DUPLICATE_THRESHOLD", 0.55, minimum=0.0, maximum=1.0
        ),
        max_upload_bytes=_get_int(
            "FACE_MAX_UPLOAD_BYTES", None, 5 * 1024 * 1024, minimum=1024, maximum=25 * 1024 * 1024
        ),
        allowed_mime_types=tuple(
            mime.lower()
            for mime in _get_list(
                "FACE_ALLOWED_MIME_TYPES",
                ("image/jpeg", "image/jpg", "image/png", "image/webp"),
            )
        ),
        allowed_origins=_get_list("FACE_ALLOWED_ORIGINS", ()),
        max_image_dimension=_get_int(
            "FACE_MAX_IMAGE_DIMENSION", None, 4096, minimum=64, maximum=16384
        ),
        service_api_key=_get_env("FACE_SERVICE_API_KEY", None, ""),
        service_api_key_header=_get_env(
            "FACE_SERVICE_API_KEY_HEADER", None, "X-Service-Key"
        ),
        environment=environment,
        docs_enabled=_get_bool("FACE_DOCS_ENABLED", default=False),
        db_sslmode=db_sslmode,
        db_sslrootcert=db_sslrootcert,
    )
