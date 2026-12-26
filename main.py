"""AttendEase Student Face Recognition Service (FastAPI + InsightFace + PostgreSQL/pgvector)."""

from __future__ import annotations

import hmac
import logging
import threading
from contextlib import asynccontextmanager

import cv2
import psycopg2
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from insightface.app import FaceAnalysis
from psycopg2 import IntegrityError
from psycopg2.extras import RealDictCursor

from config import load_settings, validate_production_settings
from db import DatabasePool, DatabaseUnavailableError
from validation import decode_image, read_validated_upload, validate_embedding

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("face_service")

# Deterministic 64-bit PostgreSQL transaction-scoped advisory lock key used to
# serialize concurrent face registrations so duplicate checks cannot race.
FACE_REGISTRATION_LOCK_KEY = 4_819_203_745_102_938_111
DUPLICATE_FACE_MESSAGE = (
    "This face is already registered. Please use the existing student record."
)

settings = load_settings()
db_pool = DatabasePool(settings)

_model_lock = threading.Lock()
_face_analyzer = None
_face_detector = None


def get_face_analyzer():
    """Lazily initialize InsightFace buffalo_l on CPU."""
    global _face_analyzer
    if _face_analyzer is None:
        with _model_lock:
            if _face_analyzer is None:
                logger.info("Loading InsightFace model (buffalo_l, CPU)")
                analyzer = FaceAnalysis(
                    name="buffalo_l",
                    providers=["CPUExecutionProvider"],
                )
                analyzer.prepare(ctx_id=-1, det_size=(640, 640))
                _face_analyzer = analyzer
    return _face_analyzer


def get_face_detector():
    """Lazily initialize OpenCV Haar cascade face detector."""
    global _face_detector
    if _face_detector is None:
        with _model_lock:
            if _face_detector is None:
                detector = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
                if detector.empty():
                    raise RuntimeError("Failed to load OpenCV face detector")
                _face_detector = detector
    return _face_detector


def get_single_face_embedding(image):
    """Detect exactly one face and return a validated 512-dim float32 embedding."""
    faces = get_face_analyzer().get(image)

    if len(faces) == 0:
        raise HTTPException(
            status_code=400,
            detail="No face detected. Upload a clear face image.",
        )

    if len(faces) > 1:
        raise HTTPException(
            status_code=400,
            detail="Multiple faces detected. Upload an image with one face.",
        )

    try:
        embedding = validate_embedding(
            faces[0].embedding,
            expected_dim=settings.embedding_dim,
        )
    except ValueError as exc:
        logger.warning("Invalid face embedding generated: %s", exc)
        raise HTTPException(
            status_code=400,
            detail="Unable to generate a valid face embedding",
        ) from exc

    return embedding


@asynccontextmanager
async def lifespan(_app: FastAPI):
    validate_production_settings(settings)
    try:
        db_pool.init_pool()
    except DatabaseUnavailableError:
        logger.warning("Starting without active DB pool; /health will report DEGRADED")
    try:
        get_face_detector()
        get_face_analyzer()
    except Exception as exc:
        logger.error("Model warm-up failed: %s", type(exc).__name__)
        raise
    try:
        yield
    finally:
        db_pool.close()


app = FastAPI(
    title="Student Face Recognition Service",
    lifespan=lifespan,
    docs_url="/docs" if settings.docs_enabled else None,
    redoc_url="/redoc" if settings.docs_enabled else None,
    openapi_url="/openapi.json" if settings.docs_enabled else None,
)
if settings.allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["POST", "GET"],
        allow_headers=["Content-Type", settings.service_api_key_header],
    )


def verify_service_key(request: Request) -> None:
    """Require a valid shared service secret on all functional endpoints.

    Fails closed when FACE_SERVICE_API_KEY is unset or does not match.
    Never logs or echoes provided or expected secrets.
    """
    expected = settings.service_api_key
    if not expected:
        logger.error("Service authentication is not configured (FACE_SERVICE_API_KEY missing)")
        raise HTTPException(
            status_code=503,
            detail="Service authentication is not configured",
        )

    provided = request.headers.get(settings.service_api_key_header)
    if not provided or not hmac.compare_digest(
        provided.encode("utf-8"),
        expected.encode("utf-8"),
    ):
        logger.warning("Rejected request with missing or invalid service credentials")
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing service credentials",
        )


@app.get("/")
def home():
    return {"message": "Student Face Recognition Service is running"}


@app.get("/health")
def health():
    db_status = db_pool.check_health()
    is_healthy = (
        db_status.get("database") == "UP"
        and db_status.get("pgvector") == "UP"
    )
    payload = {
        "status": "UP" if is_healthy else "DEGRADED",
        **db_status,
    }
    if is_healthy:
        return payload
    return JSONResponse(status_code=503, content=payload)


@app.post("/detect-face", dependencies=[Depends(verify_service_key)])
async def detect_face(file: UploadFile = File(...)):
    image_bytes, _ = await read_validated_upload(file, settings)
    image = decode_image(image_bytes, max_dimension=settings.max_image_dimension)
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = get_face_detector().detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )

    return {
        "face_detected": len(faces) > 0,
        "number_of_faces": len(faces),
        "message": (
            "Face detected successfully"
            if len(faces) > 0
            else "No face detected"
        ),
    }


@app.post("/analyze-face", dependencies=[Depends(verify_service_key)])
async def analyze_face(file: UploadFile = File(...)):
    image_bytes, _ = await read_validated_upload(file, settings)
    image = decode_image(image_bytes, max_dimension=settings.max_image_dimension)
    faces = get_face_analyzer().get(image)

    if len(faces) == 0:
        return {
            "face_detected": False,
            "number_of_faces": 0,
            "message": "No face detected",
        }

    return {
        "face_detected": True,
        "number_of_faces": len(faces),
        "embedding_dimensions": len(faces[0].embedding),
        "message": "Face analysis completed successfully",
    }


@app.post("/register-face", dependencies=[Depends(verify_service_key)])
async def register_face(
    student_id: int = Form(...),
    file: UploadFile = File(...),
):
    if student_id <= 0:
        raise HTTPException(
            status_code=400,
            detail="Student ID must be a positive integer",
        )

    image_bytes, content_type = await read_validated_upload(file, settings)
    image = decode_image(image_bytes, max_dimension=settings.max_image_dimension)
    embedding = get_single_face_embedding(image)

    try:
        with db_pool.connection() as conn:
            with conn:
                with conn.cursor() as cursor:
                    # Serialize concurrent registrations so two simultaneous
                    # requests cannot both pass the duplicate-face check.
                    # Released automatically on commit, rollback, or disconnect.
                    cursor.execute(
                        "SELECT pg_advisory_xact_lock(%s)",
                        (FACE_REGISTRATION_LOCK_KEY,),
                    )

                    # Confirm the student exists in the Spring Boot students table.
                    cursor.execute(
                        "SELECT id FROM students WHERE id = %s",
                        (student_id,),
                    )

                    if cursor.fetchone() is None:
                        raise HTTPException(
                            status_code=404,
                            detail="Student ID does not exist",
                        )

                    # Do not silently overwrite an existing registration.
                    cursor.execute(
                        "SELECT id FROM student_faces WHERE student_id = %s",
                        (student_id,),
                    )
                    if cursor.fetchone() is not None:
                        raise HTTPException(
                            status_code=409,
                            detail="A face is already registered for this student",
                        )

                    # Exact cosine similarity check across all stored embeddings.
                    # Intentionally selects similarity only (never another student's
                    # ID, name, email, or embedding).
                    cursor.execute(
                        """
                        SELECT 1 - (face_embedding <=> %s) AS similarity
                        FROM student_faces
                        ORDER BY face_embedding <=> %s
                        LIMIT 1
                        """,
                        (embedding, embedding),
                    )
                    closest_match = cursor.fetchone()
                    if closest_match is not None and closest_match[0] is not None:
                        best_similarity = float(closest_match[0])
                        if best_similarity >= settings.duplicate_threshold:
                            logger.warning("Rejected duplicate face registration")
                            raise HTTPException(
                                status_code=409,
                                detail=DUPLICATE_FACE_MESSAGE,
                            )

                    # Save embedding and image in PostgreSQL (preserves existing schema).
                    cursor.execute(
                        """
                        INSERT INTO student_faces
                            (student_id, face_embedding, face_image,
                             image_content_type)
                        VALUES (%s, %s, %s, %s)
                        """,
                        (
                            student_id,
                            embedding,
                            psycopg2.Binary(image_bytes),
                            content_type,
                        ),
                    )

        logger.info("Registered face embedding for student_id=%s", student_id)
        return {
            "success": True,
            "student_id": student_id,
            "embedding_dimensions": len(embedding),
            "message": "Face registered successfully in PostgreSQL",
        }

    except HTTPException:
        raise

    except IntegrityError as exc:
        logger.warning("Face registration conflict: %s", type(exc).__name__)
        raise HTTPException(
            status_code=409,
            detail=(
                "A face is already registered for this student, "
                "or the student ID violates a database constraint"
            ),
        ) from exc

    except DatabaseUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="Could not connect to the face database. Please try again later.",
        ) from exc

    except psycopg2.Error as exc:
        logger.error("Face registration database error: %s", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to save face data in PostgreSQL",
        ) from exc


@app.post("/recognize-face", dependencies=[Depends(verify_service_key)])
async def recognize_face(file: UploadFile = File(...)):
    image_bytes, _ = await read_validated_upload(file, settings)
    image = decode_image(image_bytes, max_dimension=settings.max_image_dimension)
    query_embedding = get_single_face_embedding(image)

    try:
        with db_pool.connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                # Find the closest face using cosine distance (<=>).
                cursor.execute(
                    """
                    SELECT
                        student_id,
                        1 - (face_embedding <=> %s) AS similarity
                    FROM student_faces
                    ORDER BY face_embedding <=> %s
                    LIMIT 1
                    """,
                    (query_embedding, query_embedding),
                )

                result = cursor.fetchone()

    except DatabaseUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="Could not connect to the face database. Please try again later.",
        ) from exc

    except psycopg2.Error as exc:
        logger.error("Face recognition database error: %s", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to search face data in PostgreSQL",
        ) from exc

    if result is None:
        return {
            "recognized": False,
            "message": "No student faces registered",
        }

    best_similarity = float(result["similarity"])
    best_student_id = result["student_id"]

    if best_similarity < settings.similarity_threshold:
        return {
            "recognized": False,
            "similarity": round(best_similarity, 4),
            "message": "No matching student found",
        }

    return {
        "recognized": True,
        "student_id": best_student_id,
        "similarity": round(best_similarity, 4),
        "message": "Student face matched",
    }
