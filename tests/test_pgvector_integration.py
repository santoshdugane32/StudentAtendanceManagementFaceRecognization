"""Isolated PostgreSQL + pgvector integration tests for FaceRecognitionService.

Opt-in via PG_TEST_ENABLED=true so normal unit tests remain offline.
Uses synthetic 512-dim vectors ONLY and refuses to connect to attendance_db or port 5432.
Calls the real FastAPI route functions directly (no extra test HTTP package needed).
"""

from __future__ import annotations

import asyncio
import io
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import psycopg2
from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from config import Settings  # noqa: E402
from db import DatabasePool  # noqa: E402
import main as face_main  # noqa: E402

EXPECTED_TEST_HOST = "127.0.0.1"
EXPECTED_TEST_PORT = 55432
EXPECTED_TEST_DB = "attendease_pgvector_test"
TEST_SERVICE_KEY = "pgvector-integration-test-key"


def _make_synthetic_jpeg() -> bytes:
    image = np.full((64, 64, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", image)
    assert ok
    return buf.tobytes()


def _make_upload(data: bytes, content_type: str = "image/jpeg") -> UploadFile:
    return UploadFile(
        file=io.BytesIO(data),
        filename="face.jpg",
        headers=Headers({"content-type": content_type}),
    )


def _unit_basis(index: int, dim: int = 512) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _vector_with_cosine(base: np.ndarray, ortho: np.ndarray, cosine: float) -> np.ndarray:
    """Return a unit vector whose cosine similarity with `base` is exactly `cosine`."""
    sin_val = float(np.sqrt(max(0.0, 1.0 - cosine * cosine)))
    vec = (cosine * base + sin_val * ortho).astype(np.float32)
    return vec / np.linalg.norm(vec)


def validate_pg_test_target(
    host: str | None,
    raw_port: str | None,
    dbname: str | None,
) -> tuple[str, int, str]:
    """Fail closed unless host, port, and database match the exact isolated target.

    Never echoes arbitrary input values, credentials, or connection strings.
    """
    if host != EXPECTED_TEST_HOST:
        raise RuntimeError("Refusing pgvector test: host must be exactly 127.0.0.1")
    if raw_port is None or not raw_port:
        raise RuntimeError("Refusing pgvector test: port must be a valid integer")
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise RuntimeError("Refusing pgvector test: port must be a valid integer") from exc
    if raw_port != str(EXPECTED_TEST_PORT) or port == 5432 or port != EXPECTED_TEST_PORT:
        raise RuntimeError("Refusing pgvector test: port must be exactly 55432")
    if dbname != EXPECTED_TEST_DB:
        raise RuntimeError(
            "Refusing pgvector test: database must be exactly attendease_pgvector_test"
        )
    return host, port, dbname


def _test_settings() -> Settings:
    host, port, dbname = validate_pg_test_target(
        os.getenv("PG_TEST_HOST", EXPECTED_TEST_HOST),
        os.getenv("PG_TEST_PORT", str(EXPECTED_TEST_PORT)),
        os.getenv("PG_TEST_DB", EXPECTED_TEST_DB),
    )
    user = os.getenv("PG_TEST_USER", "attendease_test")
    password = os.getenv("PG_TEST_PASSWORD", "")

    return Settings(
        db_host=host,
        db_port=port,
        db_name=dbname,
        db_user=user,
        db_password=password,
        db_pool_min=1,
        db_pool_max=4,
        db_connect_timeout=5,
        db_statement_timeout_ms=5000,
        embedding_dim=512,
        similarity_threshold=0.50,
        duplicate_threshold=0.55,
        max_upload_bytes=5 * 1024 * 1024,
        allowed_mime_types=("image/jpeg", "image/jpg", "image/png", "image/webp"),
        allowed_origins=(),
        max_image_dimension=4096,
        service_api_key=TEST_SERVICE_KEY,
        service_api_key_header="X-Service-Key",
    )


class PgVectorSafetyGuardTests(unittest.TestCase):
    """Offline tests for the pre-connection target guard (never skipped)."""

    def test_accepts_exact_isolated_target_only(self) -> None:
        self.assertEqual(
            validate_pg_test_target("127.0.0.1", "55432", "attendease_pgvector_test"),
            ("127.0.0.1", 55432, "attendease_pgvector_test"),
        )

    def test_rejects_unsafe_malformed_and_padded_targets_without_echoing_values(self) -> None:
        sentinel = "sentinel-never-echo"
        invalid_targets = [
            # Null, blank, and whitespace-padded
            (None, "55432", "attendease_pgvector_test"),
            ("", "55432", "attendease_pgvector_test"),
            ("   ", "55432", "attendease_pgvector_test"),
            (" 127.0.0.1", "55432", "attendease_pgvector_test"),
            ("127.0.0.1 ", "55432", "attendease_pgvector_test"),
            ("127.0.0.1", None, "attendease_pgvector_test"),
            ("127.0.0.1", "", "attendease_pgvector_test"),
            ("127.0.0.1", "   ", "attendease_pgvector_test"),
            ("127.0.0.1", " 55432", "attendease_pgvector_test"),
            ("127.0.0.1", "55432 ", "attendease_pgvector_test"),
            ("127.0.0.1", "55432", None),
            ("127.0.0.1", "55432", ""),
            ("127.0.0.1", "55432", "   "),
            ("127.0.0.1", "55432", " attendease_pgvector_test"),
            ("127.0.0.1", "55432", "attendease_pgvector_test "),
            # Non-127.0.0.1 hosts
            ("localhost", "55432", "attendease_pgvector_test"),
            ("::1", "55432", "attendease_pgvector_test"),
            ("[::1]", "55432", "attendease_pgvector_test"),
            ("10.0.0.5", "55432", "attendease_pgvector_test"),
            (f"db.{sentinel}.local", "55432", "attendease_pgvector_test"),
            # Invalid ports
            ("127.0.0.1", "5432", "attendease_pgvector_test"),
            ("127.0.0.1", "55433", "attendease_pgvector_test"),
            ("127.0.0.1", "+55432", "attendease_pgvector_test"),
            ("127.0.0.1", "055432", "attendease_pgvector_test"),
            ("127.0.0.1", f"port-{sentinel}", "attendease_pgvector_test"),
            # Non-test or manipulated database names
            ("127.0.0.1", "55432", "attendance_db"),
            ("127.0.0.1", "55432", "ATTENDANCE_DB"),
            ("127.0.0.1", "55432", f"other_db_{sentinel}"),
            ("127.0.0.1", "55432", "ATTENDEASE_PGVECTOR_TEST"),
            ("127.0.0.1", "55432", f"attendease_pgvector_test?options={sentinel}"),
        ]
        for host, raw_port, dbname in invalid_targets:
            with self.assertRaises(RuntimeError) as ctx:
                validate_pg_test_target(host, raw_port, dbname)
            self.assertNotIn(sentinel, str(ctx.exception))


@unittest.skipUnless(
    os.getenv("PG_TEST_ENABLED") == "true",
    "Set PG_TEST_ENABLED=true with an isolated PostgreSQL+pgvector test database to run.",
)
class PgVectorIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = _test_settings()
        cls.pool = DatabasePool(cls.settings)
        cls.pool.init_pool()

        # Hard safety guard before touching schema or data.
        with cls.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT current_database(), inet_server_port()")
                db_name, port = cur.fetchone()
                if (
                    db_name != EXPECTED_TEST_DB
                    or db_name == "attendance_db"
                    or port == 5432
                    or port != EXPECTED_TEST_PORT
                ):
                    raise RuntimeError("Unsafe test target rejected")

                # Create minimal students parent table matching Spring Boot schema.
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS public.students (
                        id BIGINT PRIMARY KEY,
                        roll_number VARCHAR(255) NOT NULL UNIQUE,
                        full_name VARCHAR(255) NOT NULL
                    )
                    """
                )

                init_sql = (
                    SERVICE_DIR / "sql" / "001_init_pgvector_and_student_faces.sql"
                ).read_text(encoding="utf-8")
                # Execute twice to verify idempotency.
                cur.execute(init_sql)
                cur.execute(init_sql)

                cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
                cls.pgvector_version = cur.fetchone()[0]
            conn.commit()

        cls.jpeg_bytes = _make_synthetic_jpeg()

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "pool"):
            cls.pool.close()

    def setUp(self) -> None:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE student_faces, students RESTART IDENTITY CASCADE")
                cur.executemany(
                    "INSERT INTO students (id, roll_number, full_name) VALUES (%s, %s, %s)",
                    [
                        (1, "SYN-001", "Synthetic One"),
                        (2, "SYN-002", "Synthetic Two"),
                        (3, "SYN-003", "Synthetic Three"),
                    ],
                )
            conn.commit()

        self._orig_settings = face_main.settings
        self._orig_pool = face_main.db_pool
        face_main.settings = self.settings
        face_main.db_pool = self.pool

    def tearDown(self) -> None:
        face_main.settings = self._orig_settings
        face_main.db_pool = self._orig_pool

    def test_health_reports_database_and_pgvector_up(self) -> None:
        result = face_main.health()
        self.assertEqual(result, {"status": "UP", "database": "UP", "pgvector": "UP"})
        self.assertTrue(self.pgvector_version.startswith("0.8"))

    def test_vector_column_enforces_512_dimensions_and_rolls_back(self) -> None:
        wrong_dim = _unit_basis(0, dim=128)
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                with self.assertRaises(psycopg2.Error):
                    cur.execute(
                        """
                        INSERT INTO student_faces
                            (student_id, face_embedding, face_image, image_content_type)
                        VALUES (%s, %s, %s, %s)
                        """,
                        (1, wrong_dim, psycopg2.Binary(self.jpeg_bytes), "image/jpeg"),
                    )
            conn.rollback()

        # Verify pool remains healthy and table is empty after rollback.
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM student_faces")
                self.assertEqual(cur.fetchone()[0], 0)

    def test_duplicate_threshold_055_and_recognition_threshold_050(self) -> None:
        base = _unit_basis(0)
        ortho = _unit_basis(1)
        dup_above = _vector_with_cosine(base, ortho, 0.56)
        dup_below = _vector_with_cosine(base, ortho, 0.54)
        rec_above = _vector_with_cosine(base, ortho, 0.51)
        rec_below = _vector_with_cosine(base, ortho, 0.49)

        # Empty DB returns no student faces registered.
        with patch.object(face_main, "get_single_face_embedding", return_value=base):
            empty_rec = asyncio.run(face_main.recognize_face(_make_upload(self.jpeg_bytes)))
            self.assertFalse(empty_rec["recognized"])
            self.assertEqual(empty_rec["message"], "No student faces registered")

        # Register base vector for student 1.
        with patch.object(face_main, "get_single_face_embedding", return_value=base):
            reg1 = asyncio.run(face_main.register_face(1, _make_upload(self.jpeg_bytes)))
            self.assertTrue(reg1["success"])
            self.assertEqual(reg1["embedding_dimensions"], 512)

        # Verify stored BYTEA image and exact vector round-trip similarity == 1.0.
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT 1 - (face_embedding <=> %s), octet_length(face_image), image_content_type
                    FROM student_faces WHERE student_id = 1
                    """,
                    (base,),
                )
                similarity, byte_len, mime = cur.fetchone()
                self.assertAlmostEqual(float(similarity), 1.0, places=5)
                self.assertEqual(byte_len, len(self.jpeg_bytes))
                self.assertEqual(mime, "image/jpeg")

        # Duplicate check: 0.56 (>= 0.55) rejected with 409 and no PII.
        with patch.object(face_main, "get_single_face_embedding", return_value=dup_above):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(face_main.register_face(2, _make_upload(self.jpeg_bytes)))
            self.assertEqual(ctx.exception.status_code, 409)
            self.assertEqual(ctx.exception.detail, face_main.DUPLICATE_FACE_MESSAGE)
            self.assertNotIn("Synthetic One", str(ctx.exception.detail))
            self.assertNotIn("SYN-001", str(ctx.exception.detail))

        # Duplicate check: 0.54 (< 0.55) allowed for student 2.
        with patch.object(face_main, "get_single_face_embedding", return_value=dup_below):
            reg2 = asyncio.run(face_main.register_face(2, _make_upload(self.jpeg_bytes)))
            self.assertTrue(reg2["success"])

        # Keep only student 1 so recognition boundary tests compare strictly against base.
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM student_faces WHERE student_id = 2")
            conn.commit()

        # Recognition: 0.51 (>= 0.50) recognized as student 1.
        with patch.object(face_main, "get_single_face_embedding", return_value=rec_above):
            ok_rec = asyncio.run(face_main.recognize_face(_make_upload(self.jpeg_bytes)))
            self.assertTrue(ok_rec["recognized"])
            self.assertEqual(ok_rec["student_id"], 1)
            self.assertGreaterEqual(ok_rec["similarity"], 0.50)

        # Recognition: 0.49 (< 0.50) rejected as not matching.
        with patch.object(face_main, "get_single_face_embedding", return_value=rec_below):
            miss_rec = asyncio.run(face_main.recognize_face(_make_upload(self.jpeg_bytes)))
            self.assertFalse(miss_rec["recognized"])
            self.assertEqual(miss_rec["message"], "No matching student found")
            self.assertLess(miss_rec["similarity"], 0.50)

    def test_concurrent_duplicate_registration_is_serialized_by_advisory_lock(self) -> None:
        vec = _unit_basis(7)
        barrier = threading.Barrier(2)
        statuses: list[int] = []
        lock = threading.Lock()

        def register_for(student_id: int) -> None:
            barrier.wait(timeout=5)
            try:
                res = asyncio.run(face_main.register_face(student_id, _make_upload(self.jpeg_bytes)))
                status = 200 if res.get("success") else 500
            except HTTPException as exc:
                status = exc.status_code
            with lock:
                statuses.append(status)

        with patch.object(face_main, "get_single_face_embedding", return_value=vec):
            t1 = threading.Thread(target=register_for, args=(1,))
            t2 = threading.Thread(target=register_for, args=(2,))
            t1.start()
            t2.start()
            t1.join(timeout=15)
            t2.join(timeout=15)

        self.assertEqual(sorted(statuses), [200, 409])
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM student_faces")
                self.assertEqual(cur.fetchone()[0], 1)

    def test_missing_student_404_and_duplicate_student_409(self) -> None:
        vec = _unit_basis(10)
        with patch.object(face_main, "get_single_face_embedding", return_value=vec):
            with self.assertRaises(HTTPException) as missing_ctx:
                asyncio.run(face_main.register_face(999, _make_upload(self.jpeg_bytes)))
            self.assertEqual(missing_ctx.exception.status_code, 404)

            first = asyncio.run(face_main.register_face(1, _make_upload(self.jpeg_bytes)))
            self.assertTrue(first["success"])

            with self.assertRaises(HTTPException) as dup_ctx:
                asyncio.run(face_main.register_face(1, _make_upload(self.jpeg_bytes)))
            self.assertEqual(dup_ctx.exception.status_code, 409)
