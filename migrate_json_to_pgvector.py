"""Safe, dry-run-by-default migration utility from face_storage.json to PostgreSQL/pgvector.

NEVER prints raw embeddings, face images, or database credentials.
NEVER deletes or overwrites face_storage.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector

from config import SERVICE_DIR, load_settings
from validation import validate_embedding


@dataclass
class MigrationReport:
    total: int = 0
    valid_candidates: int = 0
    imported: int = 0
    skipped_existing: int = 0
    skipped_missing_student: int = 0
    skipped_duplicate_embedding: int = 0
    invalid: int = 0
    failed: int = 0
    notes: list[str] = field(default_factory=list)


def hash_embedding(embedding: np.ndarray) -> str:
    """Compute a SHA-256 fingerprint of a float32 embedding without exposing values."""
    return hashlib.sha256(np.asarray(embedding, dtype=np.float32).tobytes()).hexdigest()


def analyze_json_records(
    raw_data: Any,
    expected_dim: int = 512,
    existing_student_ids: set[int] | None = None,
    registered_student_ids: set[int] | None = None,
) -> tuple[list[tuple[int, np.ndarray]], MigrationReport]:
    """Validate records and detect invalid entries, missing students, and duplicates."""
    report = MigrationReport()
    candidates: list[tuple[int, np.ndarray]] = []

    if not isinstance(raw_data, dict):
        report.invalid = 1
        report.notes.append("Top-level JSON structure must be an object mapping student_id to record")
        return candidates, report

    seen_hashes: set[str] = set()
    report.total = len(raw_data)

    for index, (raw_key, record) in enumerate(raw_data.items(), start=1):
        label = f"Record#{index}"

        if not isinstance(raw_key, str) or not raw_key.isdigit() or int(raw_key) <= 0:
            report.invalid += 1
            report.notes.append(f"{label}: invalid student ID key format")
            continue

        student_id = int(raw_key)

        if not isinstance(record, dict) or "embedding" not in record:
            report.invalid += 1
            report.notes.append(f"{label}: missing 'embedding' field")
            continue

        try:
            embedding = validate_embedding(record["embedding"], expected_dim=expected_dim)
        except ValueError as exc:
            report.invalid += 1
            report.notes.append(f"{label}: {exc}")
            continue

        digest = hash_embedding(embedding)
        if digest in seen_hashes:
            report.skipped_duplicate_embedding += 1
            report.notes.append(f"{label}: skipped duplicate embedding already seen in JSON")
            continue
        seen_hashes.add(digest)

        if existing_student_ids is not None and student_id not in existing_student_ids:
            report.skipped_missing_student += 1
            report.notes.append(f"{label}: student ID not found in students table")
            continue

        if registered_student_ids is not None and student_id in registered_student_ids:
            report.skipped_existing += 1
            report.notes.append(f"{label}: face already registered in student_faces")
            continue

        report.valid_candidates += 1
        candidates.append((student_id, embedding))

    return candidates, report


def _create_backup(source: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = source.with_name(f"{source.stem}.backup.{timestamp}{source.suffix}")
    shutil.copy2(source, backup_path)
    return backup_path


def run_migration(json_path: Path, apply_changes: bool = False) -> MigrationReport:
    if not json_path.exists():
        raise FileNotFoundError(f"JSON storage file not found: {json_path.name}")

    with json_path.open("r", encoding="utf-8") as handle:
        raw_data = json.load(handle)

    settings = load_settings()
    conn = psycopg2.connect(
        host=settings.db_host,
        port=settings.db_port,
        dbname=settings.db_name,
        user=settings.db_user,
        password=settings.db_password,
        connect_timeout=settings.db_connect_timeout,
        options=f"-c statement_timeout={settings.db_statement_timeout_ms}",
    )

    try:
        register_vector(conn)
        with conn.cursor() as cursor:
            cursor.execute("SELECT id FROM public.students")
            existing_student_ids = {int(row[0]) for row in cursor.fetchall()}

            cursor.execute("SELECT student_id FROM public.student_faces")
            registered_student_ids = {int(row[0]) for row in cursor.fetchall()}

            cursor.execute(
                """
                SELECT is_nullable
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name = 'student_faces'
                  AND column_name = 'face_image'
                """
            )
            col_row = cursor.fetchone()
            face_image_nullable = bool(col_row and col_row[0] == "YES")

        candidates, report = analyze_json_records(
            raw_data,
            expected_dim=settings.embedding_dim,
            existing_student_ids=existing_student_ids,
            registered_student_ids=registered_student_ids,
        )

        if not apply_changes:
            report.notes.append("Dry-run mode: no database writes performed.")
            if not face_image_nullable:
                report.notes.append(
                    "Note: student_faces.face_image is NOT NULL; legacy JSON records "
                    "without images cannot be inserted with --apply unless schema is updated."
                )
            return report

        if not face_image_nullable:
            report.notes.append(
                "Aborted: student_faces.face_image is NOT NULL and JSON contains no images."
            )
            report.failed = len(candidates)
            return report

        if report.skipped_duplicate_embedding > 0:
            report.notes.append(
                "Warning: duplicate embeddings were detected and skipped automatically."
            )

        backup_path = _create_backup(json_path)
        report.notes.append(f"Created backup file: {backup_path.name}")

        with conn:
            with conn.cursor() as cursor:
                for student_id, embedding in candidates:
                    try:
                        cursor.execute(
                            """
                            INSERT INTO public.student_faces
                                (student_id, face_embedding, face_image, image_content_type)
                            VALUES (%s, %s, NULL, NULL)
                            ON CONFLICT (student_id) DO NOTHING
                            """,
                            (student_id, embedding),
                        )
                        if cursor.rowcount == 1:
                            report.imported += 1
                        else:
                            report.skipped_existing += 1
                    except psycopg2.Error:
                        report.failed += 1
                        raise

        return report
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safely inspect/migrate face_storage.json embeddings to PostgreSQL/pgvector."
    )
    parser.add_argument(
        "--file",
        default=str(SERVICE_DIR / "face_storage.json"),
        help="Path to the legacy JSON embedding file.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report without writing to PostgreSQL (default).",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Apply valid non-duplicate records to PostgreSQL after creating a backup.",
    )

    args = parser.parse_args(argv)
    apply_changes = bool(args.apply)

    try:
        report = run_migration(Path(args.file), apply_changes=apply_changes)
    except Exception as exc:
        print(f"Migration aborted: {type(exc).__name__}")
        return 1

    print(f"Mode: {'APPLY' if apply_changes else 'DRY-RUN'}")
    print(f"Total JSON records: {report.total}")
    print(f"Valid new candidates: {report.valid_candidates}")
    print(f"Imported: {report.imported}")
    print(f"Skipped (already registered): {report.skipped_existing}")
    print(f"Skipped (missing student): {report.skipped_missing_student}")
    print(f"Skipped (duplicate embedding): {report.skipped_duplicate_embedding}")
    print(f"Invalid: {report.invalid}")
    print(f"Failed: {report.failed}")
    for note in report.notes:
        print(f" - {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
