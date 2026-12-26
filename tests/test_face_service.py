"""Unit tests for FaceRecognitionService using Python stdlib unittest (no live DB writes)."""

from __future__ import annotations

import io
import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import psycopg2
from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

import config
import db
import main
import migrate_json_to_pgvector as migration
import validation


def _make_jpeg_bytes(width: int = 80, height: int = 80) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _make_upload(data: bytes, content_type: str = "image/jpeg", filename: str = "face.jpg") -> UploadFile:
    return UploadFile(
        file=io.BytesIO(data),
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )


def _valid_embedding(seed: int = 1, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec


class FakeCursor:
    def __init__(self, fetchone_results=None, execute_error=None):
        self._fetchone_results = list(fetchone_results or [])
        self._execute_error = execute_error
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))
        if self._execute_error is not None and "INSERT" in sql.upper():
            raise self._execute_error

    def fetchone(self):
        if self._fetchone_results:
            return self._fetchone_results.pop(0)
        return None


class FakeConnection:
    def __init__(self, cursor: FakeCursor):
        self._cursor = cursor
        self.closed = 0
        self.rolled_back = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.rolled_back = True
        return False

    def cursor(self, cursor_factory=None):
        return self._cursor

    def rollback(self):
        self.rolled_back = True


class FakePool:
    def __init__(self, conn: FakeConnection | None = None, error: Exception | None = None):
        self._conn = conn
        self._error = error

    @contextmanager
    def connection(self):
        if self._error is not None:
            raise self._error
        yield self._conn


class ConfigTests(unittest.TestCase):
    def test_face_db_overrides_legacy_db_vars(self):
        env = {
            "DB_HOST": "legacy-host",
            "FACE_DB_HOST": "primary-host",
            "DB_PORT": "5433",
            "DB_NAME": "legacy_db",
            "FACE_DB_NAME": "face_db",
            "DB_USER": "legacy_user",
            "DB_PASSWORD": "legacy_password",
        }
        with patch.dict(os.environ, env, clear=True):
            s = config.load_settings()
        self.assertEqual(s.db_host, "primary-host")
        self.assertEqual(s.db_port, 5433)
        self.assertEqual(s.db_name, "face_db")
        self.assertEqual(s.db_user, "legacy_user")
        self.assertEqual(s.db_password, "legacy_password")

    def test_pool_max_less_than_min_raises(self):
        with patch.dict(os.environ, {"FACE_DB_POOL_MIN": "5", "FACE_DB_POOL_MAX": "2"}, clear=True):
            with self.assertRaises(ValueError):
                config.load_settings()

    def test_docs_disabled_by_default_and_boolean_flag_validated(self):
        with patch.dict(os.environ, {}, clear=True):
            s = config.load_settings()
        self.assertFalse(s.docs_enabled)
        self.assertFalse(s.is_production)
        self.assertIsNone(main.app.docs_url)
        self.assertIsNone(main.app.redoc_url)
        self.assertIsNone(main.app.openapi_url)

        with patch.dict(os.environ, {"FACE_DOCS_ENABLED": "true"}, clear=True):
            self.assertTrue(config.load_settings().docs_enabled)

        with patch.dict(os.environ, {"FACE_DOCS_ENABLED": "maybe"}, clear=True):
            with self.assertRaises(ValueError):
                config.load_settings()

    def test_production_requires_strong_service_key_without_echoing_secret(self):
        base = config.load_settings()

        dev_short = config.Settings(**{**base.__dict__, "environment": "development", "service_api_key": "short"})
        config.validate_production_settings(dev_short)

        prod_empty = config.Settings(**{**base.__dict__, "environment": "production", "service_api_key": ""})
        with self.assertRaises(ValueError):
            config.validate_production_settings(prod_empty)

        short_secret = "too-short-secret-sentinel"
        prod_short = config.Settings(**{**base.__dict__, "environment": "prod", "service_api_key": short_secret})
        with self.assertRaises(ValueError) as ctx:
            config.validate_production_settings(prod_short)
        self.assertNotIn(short_secret, str(ctx.exception))
        self.assertIn("32", str(ctx.exception))

        prod_strong = config.Settings(
            **{
                **base.__dict__,
                "environment": "production",
                "service_api_key": "k" * 32,
                "db_sslmode": "require",
            }
        )
        config.validate_production_settings(prod_strong)

    def test_db_sslmode_defaults_validation_and_ca_file_checks(self):
        import tempfile

        # Development default is "prefer".
        with patch.dict(os.environ, {}, clear=True):
            dev = config.load_settings()
        self.assertEqual(dev.db_sslmode, "prefer")
        self.assertEqual(dev.db_sslrootcert, "")
        self.assertEqual(dev.similarity_threshold, 0.50)
        self.assertEqual(dev.duplicate_threshold, 0.55)

        # Production default is "require".
        with patch.dict(os.environ, {"FACE_ENV": "production"}, clear=True):
            prod = config.load_settings()
        self.assertEqual(prod.db_sslmode, "require")

        # Unknown SSL mode rejected.
        with patch.dict(os.environ, {"FACE_DB_SSLMODE": "bogus"}, clear=True):
            with self.assertRaises(ValueError):
                config.load_settings()

        # Production rejects disable, allow, and prefer.
        base_prod = config.Settings(**{**prod.__dict__, "service_api_key": "k" * 32})
        for insecure_mode in ("disable", "allow", "prefer"):
            s_bad = config.Settings(**{**base_prod.__dict__, "db_sslmode": insecure_mode})
            with self.assertRaises(ValueError):
                config.validate_production_settings(s_bad)

        # verify-ca and verify-full require existing readable CA file in production.
        for ca_mode in ("verify-ca", "verify-full"):
            s_missing_ca = config.Settings(**{**base_prod.__dict__, "db_sslmode": ca_mode, "db_sslrootcert": ""})
            with self.assertRaises(ValueError):
                config.validate_production_settings(s_missing_ca)

            s_bad_path = config.Settings(**{**base_prod.__dict__, "db_sslmode": ca_mode, "db_sslrootcert": r"Z:\nonexistent\ca.pem"})
            with self.assertRaises(ValueError) as ctx:
                config.validate_production_settings(s_bad_path)
            self.assertNotIn("nonexistent", str(ctx.exception))

            with tempfile.NamedTemporaryFile(delete=False) as tf:
                ca_path = tf.name
            try:
                s_ok = config.Settings(**{**base_prod.__dict__, "db_sslmode": ca_mode, "db_sslrootcert": ca_path})
                config.validate_production_settings(s_ok)
            finally:
                os.remove(ca_path)


class ValidationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.settings = config.load_settings()

    def test_validate_embedding_accepts_valid_vector(self):
        emb = _valid_embedding()
        out = validation.validate_embedding(emb, expected_dim=512)
        self.assertEqual(out.shape, (512,))
        self.assertEqual(out.dtype, np.float32)

    def test_validate_embedding_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            validation.validate_embedding(None)
        with self.assertRaises(ValueError):
            validation.validate_embedding(np.zeros(512, dtype=np.float32))
        with self.assertRaises(ValueError):
            validation.validate_embedding(np.ones(128, dtype=np.float32))
        nan_vec = _valid_embedding()
        nan_vec[0] = np.nan
        with self.assertRaises(ValueError):
            validation.validate_embedding(nan_vec)
        inf_vec = _valid_embedding()
        inf_vec[5] = np.inf
        with self.assertRaises(ValueError):
            validation.validate_embedding(inf_vec)
        with self.assertRaises(ValueError):
            validation.validate_embedding(["bad"] * 512)

    async def test_read_validated_upload_checks_mime_empty_and_size(self):
        jpeg = _make_jpeg_bytes()
        data, content_type = await validation.read_validated_upload(
            _make_upload(jpeg, "image/jpeg"), self.settings
        )
        self.assertEqual(data, jpeg)
        self.assertEqual(content_type, "image/jpeg")

        with self.assertRaises(HTTPException) as bad_mime:
            await validation.read_validated_upload(
                _make_upload(jpeg, "text/plain"), self.settings
            )
        self.assertEqual(bad_mime.exception.status_code, 400)

        with self.assertRaises(HTTPException) as empty_err:
            await validation.read_validated_upload(
                _make_upload(b"", "image/jpeg"), self.settings
            )
        self.assertEqual(empty_err.exception.status_code, 400)

        small_settings = config.Settings(**{**self.settings.__dict__, "max_upload_bytes": 1024})
        with self.assertRaises(HTTPException) as big_err:
            await validation.read_validated_upload(
                _make_upload(b"x" * 2048, "image/jpeg"), small_settings
            )
        self.assertEqual(big_err.exception.status_code, 413)

    def test_decode_image_rejects_invalid_and_oversized(self):
        with self.assertRaises(HTTPException) as invalid:
            validation.decode_image(b"not-an-image")
        self.assertEqual(invalid.exception.status_code, 400)

        jpeg = _make_jpeg_bytes(200, 200)
        with self.assertRaises(HTTPException) as too_big:
            validation.decode_image(jpeg, max_dimension=100)
        self.assertEqual(too_big.exception.status_code, 400)


class DatabasePoolTests(unittest.TestCase):
    def setUp(self):
        self.settings = config.load_settings()

    def test_init_pool_failure_does_not_leak_password(self):
        secret_settings = config.Settings(**{**self.settings.__dict__, "db_password": "secret-password-xyz"})
        pool_mgr = db.DatabasePool(secret_settings)
        with patch("db.pool.ThreadedConnectionPool", side_effect=psycopg2.OperationalError("bad secret-password-xyz")):
            with self.assertRaises(db.DatabaseUnavailableError) as ctx:
                pool_mgr.init_pool()
        self.assertNotIn("secret-password-xyz", str(ctx.exception))

    def test_connection_rolls_back_and_closes_on_operational_error(self):
        pool_mgr = db.DatabasePool(self.settings)
        raw_pool = MagicMock()
        fake_conn = MagicMock()
        fake_conn.closed = 0
        raw_pool.getconn.return_value = fake_conn
        pool_mgr._pool = raw_pool

        with patch("db.register_vector"):
            with self.assertRaises(psycopg2.OperationalError):
                with pool_mgr.connection():
                    raise psycopg2.OperationalError("connection dropped")

        fake_conn.rollback.assert_called_once()
        raw_pool.putconn.assert_called_once_with(fake_conn, close=True)

    def test_init_pool_passes_sslmode_and_sslrootcert_appropriately(self):
        # Default dev passes sslmode="prefer" and omits sslrootcert when empty.
        with patch("db.pool.ThreadedConnectionPool") as mock_pool:
            db.DatabasePool(self.settings).init_pool()
        kwargs = mock_pool.call_args.kwargs
        self.assertEqual(kwargs.get("sslmode"), "prefer")
        self.assertNotIn("sslrootcert", kwargs)

        # verify-full passes both sslmode and sslrootcert.
        tls_settings = config.Settings(
            **{**self.settings.__dict__, "db_sslmode": "verify-full", "db_sslrootcert": "/etc/ssl/rds/global-bundle.pem"}
        )
        with patch("db.pool.ThreadedConnectionPool") as mock_pool:
            db.DatabasePool(tls_settings).init_pool()
        kwargs = mock_pool.call_args.kwargs
        self.assertEqual(kwargs.get("sslmode"), "verify-full")
        self.assertEqual(kwargs.get("sslrootcert"), "/etc/ssl/rds/global-bundle.pem")

        # disable omits sslrootcert even if configured.
        disabled_settings = config.Settings(
            **{**self.settings.__dict__, "db_sslmode": "disable", "db_sslrootcert": "/etc/ssl/rds/global-bundle.pem"}
        )
        with patch("db.pool.ThreadedConnectionPool") as mock_pool:
            db.DatabasePool(disabled_settings).init_pool()
        kwargs = mock_pool.call_args.kwargs
        self.assertEqual(kwargs.get("sslmode"), "disable")
        self.assertNotIn("sslrootcert", kwargs)

    def test_check_health_states(self):
        pool_mgr = db.DatabasePool(self.settings)

        up_cur = FakeCursor(fetchone_results=[("0.8.7",)])
        with patch.object(pool_mgr, "connection", lambda: FakePool(FakeConnection(up_cur)).connection()):
            self.assertEqual(pool_mgr.check_health(), {"database": "UP", "pgvector": "UP"})

        missing_cur = FakeCursor(fetchone_results=[None])
        with patch.object(pool_mgr, "connection", lambda: FakePool(FakeConnection(missing_cur)).connection()):
            self.assertEqual(pool_mgr.check_health(), {"database": "UP", "pgvector": "MISSING"})

        with patch.object(
            pool_mgr,
            "connection",
            lambda: FakePool(error=db.DatabaseUnavailableError("down")).connection(),
        ):
            self.assertEqual(pool_mgr.check_health(), {"database": "DOWN", "pgvector": "UNKNOWN"})


class EndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.jpeg = _make_jpeg_bytes()
        self.emb = _valid_embedding(7)

    def test_home_and_health(self):
        self.assertEqual(main.home()["message"], "Student Face Recognition Service is running")

        with patch.object(main.db_pool, "check_health", return_value={"database": "UP", "pgvector": "UP"}):
            res = main.health()
            self.assertEqual(res["status"], "UP")

        with patch.object(main.db_pool, "check_health", return_value={"database": "DOWN", "pgvector": "UNKNOWN"}):
            res = main.health()
            self.assertEqual(res.status_code, 503)

    def test_get_single_face_embedding_no_face_and_multiple_faces(self):
        img = np.zeros((80, 80, 3), dtype=np.uint8)
        fake_analyzer = MagicMock()

        fake_analyzer.get.return_value = []
        with patch.object(main, "get_face_analyzer", return_value=fake_analyzer):
            with self.assertRaises(HTTPException) as no_face:
                main.get_single_face_embedding(img)
        self.assertEqual(no_face.exception.status_code, 400)

        fake_analyzer.get.return_value = [MagicMock(), MagicMock()]
        with patch.object(main, "get_face_analyzer", return_value=fake_analyzer):
            with self.assertRaises(HTTPException) as multi_face:
                main.get_single_face_embedding(img)
        self.assertEqual(multi_face.exception.status_code, 400)

    async def test_register_face_validation_404_409_500_503_and_success(self):
        # Invalid student ID
        with self.assertRaises(HTTPException) as bad_id:
            await main.register_face(student_id=0, file=_make_upload(self.jpeg))
        self.assertEqual(bad_id.exception.status_code, 400)

        with patch.object(main, "get_single_face_embedding", return_value=self.emb):
            # Missing student -> 404
            cur_404 = FakeCursor(fetchone_results=[None])
            with patch.object(main, "db_pool", FakePool(FakeConnection(cur_404))):
                with self.assertRaises(HTTPException) as err_404:
                    await main.register_face(student_id=999, file=_make_upload(self.jpeg))
            self.assertEqual(err_404.exception.status_code, 404)

            # Duplicate face -> 409 (never overwrites)
            cur_409 = FakeCursor(fetchone_results=[(1,), (10,)])
            with patch.object(main, "db_pool", FakePool(FakeConnection(cur_409))):
                with self.assertRaises(HTTPException) as err_409:
                    await main.register_face(student_id=1, file=_make_upload(self.jpeg))
            self.assertEqual(err_409.exception.status_code, 409)

            # DB IntegrityError -> 409
            cur_int = FakeCursor(
                fetchone_results=[(1,), None, None],
                execute_error=psycopg2.IntegrityError("duplicate key"),
            )
            with patch.object(main, "db_pool", FakePool(FakeConnection(cur_int))):
                with self.assertRaises(HTTPException) as err_int:
                    await main.register_face(student_id=1, file=_make_upload(self.jpeg))
            self.assertEqual(err_int.exception.status_code, 409)

            # DB Unavailable -> 503
            with patch.object(main, "db_pool", FakePool(error=db.DatabaseUnavailableError("down"))):
                with self.assertRaises(HTTPException) as err_503:
                    await main.register_face(student_id=1, file=_make_upload(self.jpeg))
            self.assertEqual(err_503.exception.status_code, 503)

            # DB error -> 500 without leaking SQL details
            cur_500 = FakeCursor(
                fetchone_results=[(1,), None, None],
                execute_error=psycopg2.ProgrammingError("SELECT secret_table password=abc"),
            )
            with patch.object(main, "db_pool", FakePool(FakeConnection(cur_500))):
                with self.assertRaises(HTTPException) as err_500:
                    await main.register_face(student_id=1, file=_make_upload(self.jpeg))
            self.assertEqual(err_500.exception.status_code, 500)
            self.assertNotIn("secret_table", err_500.exception.detail)
            self.assertNotIn("password", err_500.exception.detail)

            # Success -> exact contract
            cur_ok = FakeCursor(fetchone_results=[(1,), None, (0.18,)])
            with patch.object(main, "db_pool", FakePool(FakeConnection(cur_ok))):
                res = await main.register_face(student_id=1, file=_make_upload(self.jpeg))
            self.assertEqual(
                res,
                {
                    "success": True,
                    "student_id": 1,
                    "embedding_dimensions": 512,
                    "message": "Face registered successfully in PostgreSQL",
                },
            )

    async def test_recognize_face_match_unknown_empty_and_db_errors(self):
        with patch.object(main, "get_single_face_embedding", return_value=self.emb):
            # Empty table
            cur_empty = FakeCursor(fetchone_results=[None])
            with patch.object(main, "db_pool", FakePool(FakeConnection(cur_empty))):
                res = await main.recognize_face(file=_make_upload(self.jpeg))
            self.assertEqual(res, {"recognized": False, "message": "No student faces registered"})

            # Below threshold (0.50)
            cur_low = FakeCursor(fetchone_results=[{"student_id": 3, "similarity": 0.42}])
            with patch.object(main, "db_pool", FakePool(FakeConnection(cur_low))):
                res = await main.recognize_face(file=_make_upload(self.jpeg))
            self.assertFalse(res["recognized"])
            self.assertEqual(res["similarity"], 0.42)

            # Above threshold
            cur_match = FakeCursor(fetchone_results=[{"student_id": 7, "similarity": 0.781234}])
            with patch.object(main, "db_pool", FakePool(FakeConnection(cur_match))):
                res = await main.recognize_face(file=_make_upload(self.jpeg))
            self.assertEqual(
                res,
                {
                    "recognized": True,
                    "student_id": 7,
                    "similarity": 0.7812,
                    "message": "Student face matched",
                },
            )

            # DB unavailable -> 503
            with patch.object(main, "db_pool", FakePool(error=db.DatabaseUnavailableError("down"))):
                with self.assertRaises(HTTPException) as err_503:
                    await main.recognize_face(file=_make_upload(self.jpeg))
            self.assertEqual(err_503.exception.status_code, 503)

    async def test_detect_and_analyze_validate_upload_type(self):
        with self.assertRaises(HTTPException) as d_err:
            await main.detect_face(file=_make_upload(b"abc", content_type="application/pdf"))
        self.assertEqual(d_err.exception.status_code, 400)

        with self.assertRaises(HTTPException) as a_err:
            await main.analyze_face(file=_make_upload(b"abc", content_type="text/plain"))
        self.assertEqual(a_err.exception.status_code, 400)


class MigrationAnalysisTests(unittest.TestCase):
    def test_detects_duplicates_invalid_missing_and_existing_records(self):
        dup_emb = _valid_embedding(1).tolist()
        unique_new = _valid_embedding(2).tolist()
        unique_existing = _valid_embedding(3).tolist()
        unique_missing = _valid_embedding(4).tolist()

        raw = {
            "1": {"embedding": dup_emb},
            "2": {"embedding": dup_emb},          # duplicate embedding!
            "3": {"embedding": unique_existing},  # already in student_faces
            "4": {"embedding": unique_missing},   # not in students
            "5": {"embedding": unique_new},       # valid new candidate
            "bad": {"embedding": unique_new},     # invalid key
            "6": {"embedding": [0.1, 0.2]},       # wrong dim
            "7": {},                              # missing embedding
        }

        candidates, report = migration.analyze_json_records(
            raw,
            expected_dim=512,
            existing_student_ids={1, 2, 3, 5, 6, 7},
            registered_student_ids={3},
        )

        self.assertEqual(report.total, 8)
        self.assertEqual(report.valid_candidates, 2)
        self.assertEqual([c[0] for c in candidates], [1, 5])
        self.assertEqual(report.skipped_duplicate_embedding, 1)
        self.assertEqual(report.skipped_existing, 1)
        self.assertEqual(report.skipped_missing_student, 1)
        self.assertEqual(report.invalid, 3)

        # Ensure raw embedding values never appear in notes
        joined_notes = " ".join(report.notes)
        self.assertNotIn(str(dup_emb[0]), joined_notes)


class ServiceAuthTests(unittest.TestCase):
    def _make_request(self, headers: dict[str, str] | None = None):
        req = MagicMock()
        req.headers = headers or {}
        return req

    def test_default_cors_origins_are_empty(self):
        with patch.dict(os.environ, {}, clear=True):
            s = config.load_settings()
        self.assertEqual(s.allowed_origins, ())

    def test_verify_service_key_fails_closed_when_unconfigured(self):
        s = config.Settings(**{**main.settings.__dict__, "service_api_key": ""})
        with patch.object(main, "settings", s):
            with self.assertRaises(HTTPException) as ctx:
                main.verify_service_key(self._make_request({"X-Service-Key": "anything"}))
        self.assertEqual(ctx.exception.status_code, 503)

    def test_verify_service_key_rejects_missing_or_invalid_header(self):
        expected = "very-strong-test-shared-secret-value-12345"
        s = config.Settings(**{**main.settings.__dict__, "service_api_key": expected})
        with patch.object(main, "settings", s):
            with self.assertRaises(HTTPException) as missing:
                main.verify_service_key(self._make_request({}))
            self.assertEqual(missing.exception.status_code, 401)
            self.assertNotIn(expected, missing.exception.detail)

            wrong = "wrong-secret-should-not-echo"
            with self.assertRaises(HTTPException) as invalid:
                main.verify_service_key(self._make_request({"X-Service-Key": wrong}))
            self.assertEqual(invalid.exception.status_code, 401)
            self.assertNotIn(expected, invalid.exception.detail)
            self.assertNotIn(wrong, invalid.exception.detail)

    def test_verify_service_key_accepts_valid_header(self):
        expected = "very-strong-test-shared-secret-value-12345"
        s = config.Settings(**{**main.settings.__dict__, "service_api_key": expected})
        with patch.object(main, "settings", s):
            self.assertIsNone(main.verify_service_key(self._make_request({"X-Service-Key": expected})))

    def test_all_functional_routes_require_verify_service_key(self):
        protected = {"/detect-face", "/analyze-face", "/register-face", "/recognize-face"}
        found = set()
        for route in main.app.routes:
            path = getattr(route, "path", None)
            if path in protected:
                found.add(path)
                deps = [dep.call for dep in route.dependant.dependencies]
                self.assertIn(
                    main.verify_service_key,
                    deps,
                    f"Route {path} is missing verify_service_key dependency",
                )
        self.assertEqual(found, protected)


class DuplicateFaceDetectionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.jpeg = _make_jpeg_bytes()
        self.emb = _valid_embedding(42)

    def test_duplicate_threshold_configured_separately_from_recognition(self):
        with patch.dict(os.environ, {}, clear=True):
            s = config.load_settings()
        self.assertEqual(s.similarity_threshold, 0.50)
        self.assertEqual(s.duplicate_threshold, 0.55)

        with patch.dict(
            os.environ,
            {"FACE_SIMILARITY_THRESHOLD": "0.50", "FACE_DUPLICATE_THRESHOLD": "0.62"},
            clear=True,
        ):
            s2 = config.load_settings()
        self.assertEqual(s2.similarity_threshold, 0.50)
        self.assertEqual(s2.duplicate_threshold, 0.62)

    async def test_rejects_duplicate_face_with_safe_409_and_acquires_advisory_lock(self):
        with patch.object(main, "get_single_face_embedding", return_value=self.emb):
            # Exact same face (similarity = 1.0) under a different student ID.
            cur_exact = FakeCursor(fetchone_results=[(2,), None, (1.0,)])
            with patch.object(main, "db_pool", FakePool(FakeConnection(cur_exact))):
                with self.assertRaises(HTTPException) as err_exact:
                    await main.register_face(student_id=2, file=_make_upload(self.jpeg))
            self.assertEqual(err_exact.exception.status_code, 409)
            self.assertEqual(err_exact.exception.detail, main.DUPLICATE_FACE_MESSAGE)
            self.assertNotIn("student_id", err_exact.exception.detail.lower())

            # Verify advisory lock ran BEFORE duplicate check, and duplicate query does NOT select PII/student_id.
            sqls = [q[0] for q in cur_exact.executed]
            self.assertTrue("pg_advisory_xact_lock" in sqls[0])
            dup_query = next(s for s in sqls if "face_embedding <=>" in s)
            self.assertNotIn("student_id", dup_query)
            self.assertFalse(any("INSERT INTO student_faces" in s for s in sqls))

            # Same person in a different image (similarity = 0.5769 >= default 0.55).
            cur_diff_photo = FakeCursor(fetchone_results=[(3,), None, (0.5769,)])
            with patch.object(main, "db_pool", FakePool(FakeConnection(cur_diff_photo))):
                with self.assertRaises(HTTPException) as err_diff_photo:
                    await main.register_face(student_id=3, file=_make_upload(self.jpeg))
            self.assertEqual(err_diff_photo.exception.status_code, 409)
            self.assertEqual(err_diff_photo.exception.detail, main.DUPLICATE_FACE_MESSAGE)

            # Different person (similarity = 0.28 < default 0.55) succeeds.
            cur_new = FakeCursor(fetchone_results=[(4,), None, (0.28,)])
            with patch.object(main, "db_pool", FakePool(FakeConnection(cur_new))):
                res = await main.register_face(student_id=4, file=_make_upload(self.jpeg))
            self.assertTrue(res["success"])
            self.assertEqual(res["student_id"], 4)

    def test_concurrent_same_face_registration_allows_only_one(self):
        """Simulate two simultaneous registrations hitting pg_advisory_xact_lock."""
        import asyncio
        import threading
        import time

        advisory_lock = threading.Lock()
        stored_faces: dict[int, np.ndarray] = {}
        valid_students = {10, 20}
        barrier = threading.Barrier(2)

        class SharedCursor:
            def __init__(self, state):
                self._state = state
                self._last_result = None

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def execute(self, sql, params=None):
                if "pg_advisory_xact_lock" in sql:
                    advisory_lock.acquire()
                    self._state["holds_lock"] = True
                elif "FROM students WHERE id" in sql:
                    sid = params[0]
                    self._last_result = (sid,) if sid in valid_students else None
                elif "FROM student_faces WHERE student_id" in sql:
                    sid = params[0]
                    self._last_result = (1,) if sid in stored_faces else None
                elif "face_embedding <=>" in sql:
                    vec = np.asarray(params[0], dtype=np.float32)
                    # Small yield to widen the race window if locking were missing.
                    time.sleep(0.02)
                    if not stored_faces:
                        self._last_result = None
                    else:
                        best = max(
                            float(np.dot(vec / np.linalg.norm(vec), v / np.linalg.norm(v)))
                            for v in stored_faces.values()
                        )
                        self._last_result = (best,)
                elif "INSERT INTO student_faces" in sql:
                    sid, vec = params[0], np.asarray(params[1], dtype=np.float32)
                    self._state["pending_insert"] = (sid, vec)

            def fetchone(self):
                return self._last_result

        class SharedConn:
            def __init__(self):
                self._state = {"holds_lock": False, "pending_insert": None}
                self.closed = 0

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                try:
                    if exc_type is None and self._state["pending_insert"] is not None:
                        sid, vec = self._state["pending_insert"]
                        stored_faces[sid] = vec
                finally:
                    if self._state["holds_lock"]:
                        self._state["holds_lock"] = False
                        advisory_lock.release()
                return False

            def cursor(self, cursor_factory=None):
                return SharedCursor(self._state)

        class SharedPool:
            @contextmanager
            def connection(self):
                yield SharedConn()

        outcomes = []
        outcomes_lock = threading.Lock()

        def worker(student_id: int):
            barrier.wait()
            try:
                res = asyncio.run(
                    main.register_face(
                        student_id=student_id,
                        file=_make_upload(self.jpeg),
                    )
                )
                with outcomes_lock:
                    outcomes.append(("OK", res["student_id"]))
            except HTTPException as exc:
                with outcomes_lock:
                    outcomes.append(("HTTP", exc.status_code, exc.detail))

        with patch.object(main, "get_single_face_embedding", return_value=self.emb), \
             patch.object(main, "db_pool", SharedPool()):
            t1 = threading.Thread(target=worker, args=(10,))
            t2 = threading.Thread(target=worker, args=(20,))
            t1.start()
            t2.start()
            t1.join(timeout=5)
            t2.join(timeout=5)

        self.assertEqual(len(stored_faces), 1)
        ok_results = [o for o in outcomes if o[0] == "OK"]
        conflict_results = [o for o in outcomes if o[0] == "HTTP" and o[1] == 409]
        self.assertEqual(len(ok_results), 1)
        self.assertEqual(len(conflict_results), 1)
        self.assertEqual(conflict_results[0][2], main.DUPLICATE_FACE_MESSAGE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
