
import os

import cv2
import numpy as np
import psycopg2

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from insightface.app import FaceAnalysis
from pgvector.psycopg2 import register_vector
from psycopg2 import IntegrityError
from psycopg2.extras import RealDictCursor
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

app = FastAPI(title="Student Face Recognition Service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# PostgreSQL configuration
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME", "attendance_db"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", ""),
}


def get_db_connection():
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        register_vector(conn)
        return conn
    except psycopg2.Error as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not connect to the face database. Check database settings."
        ) from exc


# Initialize InsightFace
face_analyzer = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)
face_analyzer.prepare(ctx_id=-1, det_size=(640, 640))

# Initialize OpenCV face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Failed to load OpenCV face detector")


def decode_image(image_bytes: bytes):
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    return image


def get_single_face_embedding(image):
    faces = face_analyzer.get(image)

    if len(faces) == 0:
        raise HTTPException(
            status_code=400,
            detail="No face detected. Upload a clear face image."
        )

    if len(faces) > 1:
        raise HTTPException(
            status_code=400,
            detail="Multiple faces detected. Upload an image with one face."
        )

    embedding = np.asarray(faces[0].embedding, dtype=np.float32)

    if embedding.shape != (512,):
        raise HTTPException(
            status_code=500,
            detail="Unexpected face embedding dimensions"
        )

    if not np.all(np.isfinite(embedding)) or np.linalg.norm(embedding) == 0:
        raise HTTPException(
            status_code=400,
            detail="Unable to generate a valid face embedding"
        )

    return embedding


@app.get("/")
def home():
    return {
        "message": "Student Face Recognition Service is running"
    }


@app.get("/health")
def health():
    return {"status": "UP"}


@app.post("/detect-face")
async def detect_face(file: UploadFile = File(...)):
    image = decode_image(await file.read())
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    return {
        "face_detected": len(faces) > 0,
        "number_of_faces": len(faces),
        "message": (
            "Face detected successfully"
            if len(faces) > 0
            else "No face detected"
        )
    }


@app.post("/analyze-face")
async def analyze_face(file: UploadFile = File(...)):
    image = decode_image(await file.read())
    faces = face_analyzer.get(image)

    if len(faces) == 0:
        return {
            "face_detected": False,
            "number_of_faces": 0,
            "message": "No face detected"
        }

    return {
        "face_detected": True,
        "number_of_faces": len(faces),
        "embedding_dimensions": len(faces[0].embedding),
        "message": "Face analysis completed successfully"
    }


@app.post("/register-face")
async def register_face(
    student_id: int = Form(...),
    file: UploadFile = File(...)
):
    if student_id <= 0:
        raise HTTPException(
            status_code=400,
            detail="Student ID must be a positive integer"
        )

    image_bytes = await file.read()
    image = decode_image(image_bytes)
    embedding = get_single_face_embedding(image)

    conn = get_db_connection()

    try:
        with conn:
            with conn.cursor() as cursor:
                # Confirm the student exists
                cursor.execute(
                    "SELECT id FROM students WHERE id = %s",
                    (student_id,)
                )

                if cursor.fetchone() is None:
                    raise HTTPException(
                        status_code=404,
                        detail="Student ID does not exist"
                    )

                # Save embedding and original image in PostgreSQL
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
                        file.content_type or "application/octet-stream"
                    )
                )

        return {
            "success": True,
            "student_id": student_id,
            "embedding_dimensions": len(embedding),
            "message": "Face registered successfully in PostgreSQL"
        }

    except IntegrityError as exc:
        raise HTTPException(
            status_code=409,
            detail="A face is already registered for this student, "
                   "or the student ID violates a database constraint"
        ) from exc

    except psycopg2.Error as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to save face data in PostgreSQL"
        ) from exc

    finally:
        conn.close()


@app.post("/recognize-face")
async def recognize_face(file: UploadFile = File(...)):
    image = decode_image(await file.read())
    query_embedding = get_single_face_embedding(image)

    conn = get_db_connection()

    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            # Find the closest face using cosine distance.
            cursor.execute(
                """
                SELECT
                    student_id,
                    1 - (face_embedding <=> %s) AS similarity
                FROM student_faces
                ORDER BY face_embedding <=> %s
                LIMIT 1
                """,
                (query_embedding, query_embedding)
            )

            result = cursor.fetchone()

    except psycopg2.Error as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to search face data in PostgreSQL"
        ) from exc

    finally:
        conn.close()

    if result is None:
        return {
            "recognized": False,
            "message": "No student faces registered"
        }

    best_similarity = float(result["similarity"])
    best_student_id = result["student_id"]

    # Initial testing threshold only. Validate it with real test data.
    similarity_threshold = 0.50

    if best_similarity < similarity_threshold:
        return {
            "recognized": False,
            "similarity": round(best_similarity, 4),
            "message": "No matching student found"
        }

    return {
        "recognized": True,
        "student_id": best_student_id,
        "similarity": round(best_similarity, 4),
        "message": "Student face matched"
    }
