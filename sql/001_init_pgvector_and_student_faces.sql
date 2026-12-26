-- AttendEase: pgvector extension and student_faces schema initialization.
-- Safe and idempotent: matches the existing live schema in attendance_db.
-- NOTE: Do NOT run destructive statements against an existing populated database.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS public.student_faces (
    id                 BIGSERIAL PRIMARY KEY,
    student_id         BIGINT NOT NULL UNIQUE
                       REFERENCES public.students(id) ON DELETE CASCADE,
    face_embedding     vector(512) NOT NULL,
    face_image         BYTEA NOT NULL,
    image_content_type VARCHAR NOT NULL,
    created_at         TIMESTAMP WITHOUT TIME ZONE NOT NULL DEFAULT NOW()
);

-- Least-privilege application role template (run as DB admin; replace placeholder password).
-- Do NOT use the postgres superuser in production.
--
-- CREATE ROLE attendease_face_svc WITH LOGIN PASSWORD 'replace_with_strong_password';
-- GRANT CONNECT ON DATABASE attendance_db TO attendease_face_svc;
-- GRANT USAGE ON SCHEMA public TO attendease_face_svc;
-- GRANT SELECT (id) ON TABLE public.students TO attendease_face_svc;
-- GRANT SELECT, INSERT ON TABLE public.student_faces TO attendease_face_svc;
-- GRANT USAGE, SELECT ON SEQUENCE public.student_faces_id_seq TO attendease_face_svc;
