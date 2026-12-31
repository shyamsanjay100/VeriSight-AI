from flask import (
    Flask, render_template, request,
    redirect, url_for, jsonify
)
from werkzeug.utils import secure_filename
from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)
from urllib.parse import urlparse, parse_qs
from flask_login import (
    LoginManager,
    UserMixin,
    login_user,
    login_required,
    logout_user,
    current_user
)
from flask_wtf.csrf import CSRFProtect, CSRFError
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

import os
import sqlite3
import uuid
import re
import cv2
import yt_dlp
import numpy as np
import tensorflow as tf


app = Flask(__name__)


# ==================================================
# 1. SECURITY CONFIGURATION
# ==================================================

app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY")

if not app.config["SECRET_KEY"]:
    raise RuntimeError(
        "FLASK_SECRET_KEY environment variable is missing."
    )

csrf = CSRFProtect(app)

limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://"
)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message = "Please log in to continue."
login_manager.login_message_category = "warning"


@login_manager.unauthorized_handler
def unauthorized():

    if request.path == "/upload":
        return jsonify({
            "success": False,
            "message": "Your session has expired. Please log in again."
        }), 401

    return redirect(url_for("login"))


# ==================================================
# 2. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
FRAMES_FOLDER = os.path.join(BASE_DIR, "extracted_frames")
DATABASE = os.path.join(BASE_DIR, "deepfake.db")

# EfficientNet-B0 candidate model
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "verisight_efficientnetb0_candidate.keras"
)

YUNET_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "face_detection_yunet_2023mar.onnx"
)

MODEL_NAME = "EfficientNet-B0 Face-Crop Deepfake Detector"

IMG_SIZE = 224
SEQUENCE_LENGTH = 10
MAX_VIDEO_SIZE = 100 * 1024 * 1024

FACE_MARGIN = 0.20
FACE_SCORE_THRESHOLD = 0.6

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FRAMES_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_VIDEO_SIZE

ALLOWED_EXTENSIONS = {
    "mp4", "avi", "mov", "mkv", "webm"
}

ALLOWED_SOURCES = {
    "Upload", "YouTube", "Instagram"
}


# ==================================================
# 3. LOAD EFFICIENTNET-B0 MODEL AND YUNET DETECTOR
# ==================================================

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"EfficientNet-B0 model not found: {MODEL_PATH}"
    )

if not os.path.isfile(YUNET_MODEL_PATH):
    raise FileNotFoundError(
        f"YuNet model not found: {YUNET_MODEL_PATH}"
    )

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# Verify model input and output dimensions.
if model.input_shape[-3:] != (IMG_SIZE, IMG_SIZE, 3):
    raise ValueError(
        f"Unexpected model input shape: {model.input_shape}. "
        f"Expected (None, {IMG_SIZE}, {IMG_SIZE}, 3)."
    )

if model.output_shape[-1] != 1:
    raise ValueError(
        f"Unexpected model output shape: {model.output_shape}. "
        "Expected a single sigmoid output."
    )

face_detector = cv2.FaceDetectorYN.create(
    YUNET_MODEL_PATH,
    "",
    (320, 320),
    FACE_SCORE_THRESHOLD,
    0.3,
    5000
)

app.logger.info(
    "EfficientNet-B0 face-crop model and YuNet detector loaded successfully."
)


# ==================================================
# 4. DATABASE CONNECTION
# ==================================================

def get_db_connection():

    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row

    return connection


# ==================================================
# 5. USER MODEL
# ==================================================

class User(UserMixin):

    def __init__(
        self,
        user_id,
        username,
        email,
        role="user",
        is_active=True
    ):

        self.id = str(user_id)
        self.username = username
        self.email = email
        self.role = role
        self._is_active = bool(is_active)

    @property
    def is_active(self):
        return self._is_active


# ==================================================
# 6. FLASK-LOGIN USER LOADER
# ==================================================

@login_manager.user_loader
def load_user(user_id):

    connection = get_db_connection()

    try:

        user_record = connection.execute(
            """
            SELECT *
            FROM users
            WHERE id = ?
            """,
            (user_id,)
        ).fetchone()

    finally:
        connection.close()

    if user_record is None:
        return None

    return User(
        user_record["id"],
        user_record["username"],
        user_record["email"],
        user_record["role"],
        user_record["is_active"]
    )


# ==================================================
# 7. INITIALIZE DATABASE
# ==================================================

def initialize_database():

    connection = get_db_connection()

    try:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                status TEXT NOT NULL DEFAULT 'Uploaded',
                prediction TEXT,
                confidence REAL,
                source_type TEXT DEFAULT 'Upload',
                source_url TEXT
            )
        """)

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(videos)"
            ).fetchall()
        }

        if "source_type" not in columns:

            connection.execute("""
                ALTER TABLE videos
                ADD COLUMN source_type TEXT DEFAULT 'Upload'
            """)

        if "source_url" not in columns:

            connection.execute("""
                ALTER TABLE videos
                ADD COLUMN source_url TEXT
            """)

        if "user_id" not in columns:

            connection.execute("""
                ALTER TABLE videos
                ADD COLUMN user_id INTEGER
                REFERENCES users(id)
            """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_videos_user_id
            ON videos(user_id)
        """)

        connection.commit()

    finally:
        connection.close()


# ==================================================
# 8. REGISTRATION
# ==================================================

@app.route("/register", methods=["GET", "POST"])
@limiter.limit("5 per minute")
def register():

    if current_user.is_authenticated:
        return redirect(url_for("home"))

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        confirm_password = request.form.get(
            "confirm_password", ""
        )

        if not username or not email or not password:
            return render_template(
                "register.html",
                error="All fields are required."
            ), 400

        if len(username) < 3 or len(username) > 30:
            return render_template(
                "register.html",
                error="Username must contain 3 to 30 characters."
            ), 400

        if not re.fullmatch(
            r"[A-Za-z0-9_]+",
            username
        ):
            return render_template(
                "register.html",
                error="Username can contain letters, numbers and underscores only."
            ), 400

        if len(email) > 254 or not re.fullmatch(
            r"[^@\s]+@[^@\s]+\.[^@\s]+",
            email
        ):
            return render_template(
                "register.html",
                error="Please enter a valid email address."
            ), 400

        if len(password) < 8:
            return render_template(
                "register.html",
                error="Password must contain at least 8 characters."
            ), 400

        if password != confirm_password:
            return render_template(
                "register.html",
                error="Passwords do not match."
            ), 400

        password_hash = generate_password_hash(password)

        connection = get_db_connection()

        try:

            connection.execute(
                """
                INSERT INTO users (
                    username,
                    email,
                    password_hash,
                    role,
                    is_active
                )
                VALUES (?, ?, ?, 'user', 1)
                """,
                (
                    username,
                    email,
                    password_hash
                )
            )

            connection.commit()

            return redirect(url_for("login"))

        except sqlite3.IntegrityError:

            return render_template(
                "register.html",
                error="Username or email already exists."
            ), 409

        finally:
            connection.close()

    return render_template("register.html")


# ==================================================
# 9. LOGIN
# ==================================================

@app.route("/login", methods=["GET", "POST"])
@limiter.limit("5 per minute")
def login():

    if current_user.is_authenticated:
        return redirect(url_for("home"))

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        if not email or not password:

            return render_template(
                "login.html",
                error="Enter your email and password."
            ), 400

        connection = get_db_connection()

        try:

            user_record = connection.execute(
                """
                SELECT *
                FROM users
                WHERE email = ?
                """,
                (email,)
            ).fetchone()

        finally:
            connection.close()

        if (
            user_record is None
            or not check_password_hash(
                user_record["password_hash"],
                password
            )
        ):

            return render_template(
                "login.html",
                error="Invalid email or password."
            ), 401

        if not user_record["is_active"]:

            return render_template(
                "login.html",
                error="Your account is currently inactive."
            ), 403

        user = User(
            user_record["id"],
            user_record["username"],
            user_record["email"],
            user_record["role"],
            user_record["is_active"]
        )

        login_user(user, fresh=True)

        return redirect(url_for("home"))

    return render_template("login.html")


# ==================================================
# 10. LOGOUT
# ==================================================

@app.route("/logout", methods=["POST"])
@login_required
def logout():

    logout_user()

    return redirect(url_for("login"))


# ==================================================
# 11. VALIDATE VIDEO EXTENSION
# ==================================================

def allowed_file(filename):

    return (
        bool(filename)
        and "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ==================================================
# 12. VALIDATE SOCIAL MEDIA URL
# ==================================================

def validate_source_url(source_type, source_url):

    if not source_url:
        raise ValueError(
            f"Please enter the {source_type} URL."
        )

    try:

        parsed = urlparse(source_url)
        hostname = parsed.hostname
        port = parsed.port

    except ValueError as error:

        raise ValueError(
            "Please enter a valid URL."
        ) from error

    if parsed.scheme not in {"http", "https"}:
        raise ValueError("The URL must use HTTP or HTTPS.")

    if not hostname:
        raise ValueError("The URL is invalid.")

    if parsed.username or parsed.password:
        raise ValueError(
            "URLs containing login credentials are not supported."
        )

    if port is not None and port not in {80, 443}:
        raise ValueError("Custom URL ports are not supported.")

    hostname = hostname.lower().rstrip(".")
    path = parsed.path.rstrip("/")

    if source_type == "Instagram":

        allowed_hosts = {
            "instagram.com",
            "www.instagram.com"
        }

        if hostname not in allowed_hosts:
            raise ValueError(
                "Please enter a valid Instagram URL."
            )

        valid_paths = (
            "/reel/",
            "/reels/",
            "/p/",
            "/tv/"
        )

        if not any(
            path.startswith(prefix)
            for prefix in valid_paths
        ):
            raise ValueError(
                "Enter an Instagram Reel or post URL."
            )

        return source_url

    if source_type == "YouTube":

        allowed_hosts = {
            "youtube.com",
            "www.youtube.com",
            "m.youtube.com",
            "youtu.be",
            "www.youtube-nocookie.com"
        }

        if hostname not in allowed_hosts:
            raise ValueError(
                "Please enter a valid YouTube URL."
            )

        if hostname == "youtu.be":

            if not path.strip("/"):
                raise ValueError(
                    "The YouTube video ID is missing."
                )

        else:

            valid_paths = (
                path == "/watch",
                path.startswith("/shorts/"),
                path.startswith("/embed/"),
                path.startswith("/live/")
            )

            if not any(valid_paths):
                raise ValueError(
                    "Enter a YouTube video, Shorts, or live URL."
                )

            if path == "/watch":

                query = parse_qs(parsed.query)

                if not query.get("v"):
                    raise ValueError(
                        "The YouTube video ID is missing."
                    )

        return source_url

    raise ValueError("Unsupported video source.")


# ==================================================
# 13. DOWNLOAD SOCIAL MEDIA VIDEO
# ==================================================

def download_social_video(source_url, source_type):

    unique_id = uuid.uuid4().hex

    output_template = os.path.join(
        UPLOAD_FOLDER,
        f"{unique_id}.%(ext)s"
    )

    options = {
        "outtmpl": output_template,
        "format": "best[ext=mp4]/best",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "restrictfilenames": True,
        "socket_timeout": 20,
        "retries": 1,
        "fragment_retries": 1,
        "max_filesize": MAX_VIDEO_SIZE,
        "overwrites": False
    }

    try:

        with yt_dlp.YoutubeDL(options) as downloader:

            info = downloader.extract_info(
                source_url,
                download=True
            )

            if not info:
                raise ValueError(
                    "No video information was returned."
                )

            if info.get("_type") == "playlist":
                raise ValueError(
                    "Playlists are not supported."
                )

        matching_files = [
            os.path.join(UPLOAD_FOLDER, name)
            for name in os.listdir(UPLOAD_FOLDER)
            if name.startswith(unique_id + ".")
            and os.path.isfile(
                os.path.join(UPLOAD_FOLDER, name)
            )
        ]

        if not matching_files:
            raise ValueError(
                "The video download did not produce a file."
            )

        filepath = matching_files[0]
        filename = os.path.basename(filepath)

        if not allowed_file(filename):

            try:
                os.remove(filepath)
            except OSError:
                pass

            raise ValueError(
                "The retrieved video has an unsupported format."
            )

        video = cv2.VideoCapture(filepath)

        try:

            if not video.isOpened():
                raise ValueError(
                    "The retrieved video cannot be opened."
                )

            if int(
                video.get(cv2.CAP_PROP_FRAME_COUNT)
            ) <= 0:
                raise ValueError(
                    "The retrieved video has no readable frames."
                )

        finally:
            video.release()

        return filepath, filename

    except ValueError:
        raise

    except Exception as error:

        app.logger.warning(
            "%s video retrieval failed: %s",
            source_type,
            error
        )

        raise ValueError(
            f"Could not retrieve this {source_type} video. "
            "Try an accessible public video or upload directly."
        ) from error


# ==================================================
# 14. EXTRACT FRAMES
# ==================================================

def extract_frames(video_path, output_folder, max_frames=10):

    os.makedirs(output_folder, exist_ok=True)

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        video.release()
        raise ValueError("Could not open the video file.")

    try:

        total_frames = int(
            video.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            raise ValueError(
                "The video contains no readable frames."
            )

        number_to_extract = min(
            max_frames,
            total_frames
        )

        if number_to_extract == 1:
            positions = [0]

        else:

            positions = [
                round(
                    i * (total_frames - 1)
                    / (number_to_extract - 1)
                )
                for i in range(number_to_extract)
            ]

        saved_frames = []

        for index, position in enumerate(positions):

            video.set(
                cv2.CAP_PROP_POS_FRAMES,
                position
            )

            success, frame = video.read()

            if not success or frame is None:
                continue

            frame_path = os.path.join(
                output_folder,
                f"frame_{index + 1:03d}.jpg"
            )

            if cv2.imwrite(frame_path, frame):
                saved_frames.append(frame_path)

        if not saved_frames:
            raise ValueError(
                "No frames could be extracted."
            )

        return saved_frames

    finally:
        video.release()


# ==================================================
# 15. PREDICT VIDEO USING EFFICIENTNET-B0
# ==================================================

def predict_video(video_path):

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        video.release()
        raise ValueError(
            "Cannot open video for prediction."
        )

    try:

        total_frames = int(
            video.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            raise ValueError(
                "Video contains no readable frames."
            )

        # Read the same middle frame used during training.
        middle_position = total_frames // 2

        video.set(
            cv2.CAP_PROP_POS_FRAMES,
            middle_position
        )

        success, frame_bgr = video.read()

        if not success or frame_bgr is None:
            raise ValueError(
                "Could not read the middle frame."
            )

        # YuNet face detection.
        height, width = frame_bgr.shape[:2]

        face_detector.setInputSize((width, height))

        _, faces = face_detector.detect(frame_bgr)

        # Select the largest face and expand it by 20%.
        if faces is not None and len(faces) > 0:

            areas = faces[:, 2] * faces[:, 3]

            x, y, face_width, face_height = (
                faces[int(np.argmax(areas)), :4]
            )

            margin_x = int(
                round(float(face_width) * FACE_MARGIN)
            )

            margin_y = int(
                round(float(face_height) * FACE_MARGIN)
            )

            x0 = max(0, int(x) - margin_x)
            y0 = max(0, int(y) - margin_y)

            x1 = min(
                width,
                int(x) + int(face_width) + margin_x
            )

            y1 = min(
                height,
                int(y) + int(face_height) + margin_y
            )

            if x1 > x0 and y1 > y0:
                selected_frame = frame_bgr[y0:y1, x0:x1]
            else:
                selected_frame = frame_bgr

        else:

            # Same full-frame fallback used during training.
            selected_frame = frame_bgr

        if selected_frame.size == 0:
            selected_frame = frame_bgr

        # EfficientNet-B0 preprocessing.
        # BGR -> RGB -> 224x224 -> float32.
        frame = cv2.cvtColor(
            selected_frame,
            cv2.COLOR_BGR2RGB
        )

        frame = cv2.resize(
            frame,
            (IMG_SIZE, IMG_SIZE)
        )

        frame = frame.astype(np.float32)

        # IMPORTANT:
        # Do NOT use MobileNetV2 preprocess_input here.
        # EfficientNet-B0 contains its own internal rescaling layer.
        # Keep input pixel values in the 0-255 range.

        batch = np.expand_dims(frame, axis=0)

        prediction_output = model.predict(
            batch,
            verbose=0
        )

        if prediction_output.size != 1:
            raise ValueError(
                "Unexpected model output shape."
            )

        fake_probability = float(
            prediction_output.reshape(-1)[0]
        )

        if not np.isfinite(fake_probability):
            raise ValueError(
                "The model returned an invalid prediction."
            )

        fake_probability = float(
            np.clip(fake_probability, 0.0, 1.0)
        )

        prediction = (
            "FAKE"
            if fake_probability >= 0.5
            else "REAL"
        )

        confidence = (
            fake_probability
            if prediction == "FAKE"
            else 1.0 - fake_probability
        ) * 100.0

        return prediction, round(confidence, 2)

    finally:
        video.release()


# ==================================================
# 16. PROCESS VIDEO
# ==================================================

def process_video(
    filepath,
    filename,
    source_type,
    user_id=None,
    source_url=None
):

    connection = get_db_connection()
    video_id = None

    try:

        cursor = connection.execute(
            """
            INSERT INTO videos (
                filename,
                status,
                source_type,
                source_url,
                user_id
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                filename,
                "Processing",
                source_type,
                source_url,
                user_id
            )
        )

        video_id = cursor.lastrowid
        connection.commit()

        output_folder = os.path.join(
            FRAMES_FOLDER,
            f"video_{video_id}"
        )

        frames = extract_frames(
            filepath,
            output_folder,
            max_frames=SEQUENCE_LENGTH
        )

        prediction, confidence = predict_video(filepath)

        connection.execute(
            """
            UPDATE videos
            SET status = ?,
                prediction = ?,
                confidence = ?
            WHERE id = ?
            """,
            (
                "Analysis Complete",
                prediction,
                confidence,
                video_id
            )
        )

        connection.commit()

        return {
            "success": True,
            "message": f"{source_type} video processing completed.",
            "video_id": video_id,
            "filename": filename,
            "source_type": source_type,
            "source_url": source_url,
            "model_name": MODEL_NAME,
            "frames_extracted": len(frames),
            "frames_scored": 1,
            "status": "Analysis Complete",
            "prediction": prediction,
            "confidence": confidence,
            "note": (
                "Experimental EfficientNet-B0 face-crop model output. "
                "Validation accuracy was 84.57% and validation ROC-AUC "
                "was 92.90% on the HiDF validation split. "
                "These results do not guarantee accuracy "
                "on real-world videos."
            )
        }

    except Exception:

        app.logger.exception("Video processing failed.")

        if video_id is not None:

            connection.execute(
                """
                UPDATE videos
                SET status = ?
                WHERE id = ?
                """,
                ("Processing Failed", video_id)
            )

            connection.commit()

        raise

    finally:
        connection.close()


# ==================================================
# 17. HOME PAGE
# ==================================================

@app.route("/")
def home():

    return render_template("index.html")

@app.route("/health", methods=["GET", "OPTIONS"])
@limiter.exempt
def health_check():
    response = jsonify({
        "status": "ready",
        "service": "VeriSight AI",
        "model": MODEL_NAME
    })
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Cache-Control"] = "no-store"
    return response, 200



# ==================================================
# 18. USER VIDEO HISTORY
# ==================================================

@app.route("/history")
@login_required
def video_history():

    connection = get_db_connection()

    try:

        videos = connection.execute(
            """
            SELECT
                id,
                filename,
                upload_time,
                status,
                prediction,
                confidence,
                source_type,
                source_url
            FROM videos
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (int(current_user.id),)
        ).fetchall()

    finally:
        connection.close()

    return render_template(
        "history.html",
        videos=videos
    )


# ==================================================
# 19. UPLOAD OR RETRIEVE VIDEO
# ==================================================

@app.route("/upload", methods=["POST"])
@limiter.limit("5 per minute")
def upload_video():

    filepath = None
    downloaded_from_url = False

    try:

        source_type = request.form.get(
            "source_type",
            "Upload"
        ).strip()

        if source_type not in ALLOWED_SOURCES:
            return jsonify({
                "success": False,
                "message": (
                    "Choose Upload, YouTube, or Instagram."
                )
            }), 400

        source_url = request.form.get(
            "source_url",
            ""
        ).strip()

        if source_type in {"YouTube", "Instagram"}:

            source_url = validate_source_url(
                source_type,
                source_url
            )

            filepath, filename = download_social_video(
                source_url,
                source_type
            )

            downloaded_from_url = True

        else:

            if source_url:
                return jsonify({
                    "success": False,
                    "message": (
                        "A source URL is only accepted "
                        "for YouTube or Instagram."
                    )
                }), 400

            if "video" not in request.files:
                return jsonify({
                    "success": False,
                    "message": "Please select a video file."
                }), 400

            uploaded_video = request.files["video"]

            if not uploaded_video.filename:
                return jsonify({
                    "success": False,
                    "message": "Please select a video file."
                }), 400

            if not allowed_file(uploaded_video.filename):
                return jsonify({
                    "success": False,
                    "message": (
                        "Unsupported format. "
                        "Use MP4, AVI, MOV, MKV, or WebM."
                    )
                }), 400

            original_name = secure_filename(
                uploaded_video.filename
            )

            if not original_name:
                return jsonify({
                    "success": False,
                    "message": "Invalid video filename."
                }), 400

            filename = (
                f"{uuid.uuid4().hex}_{original_name}"
            )

            filepath = os.path.join(
                UPLOAD_FOLDER,
                filename
            )

            uploaded_video.save(filepath)

        if not os.path.isfile(filepath):
            raise ValueError(
                "The video file could not be found."
            )

        if os.path.getsize(filepath) > MAX_VIDEO_SIZE:
            raise ValueError(
                "The video exceeds the 100 MB size limit."
            )

        user_id = (
            int(current_user.id)
            if current_user.is_authenticated
            else None
        )

        result = process_video(
            filepath,
            filename,
            source_type,
            user_id=user_id,
            source_url=source_url or None
        )

        return jsonify(result), 200

    except ValueError as error:

        if downloaded_from_url and filepath:

            try:
                if os.path.isfile(filepath):
                    os.remove(filepath)

            except OSError:
                app.logger.warning(
                    "Could not remove invalid downloaded video."
                )

        return jsonify({
            "success": False,
            "message": str(error)
        }), 400

    except Exception:

        app.logger.exception(
            "Video upload or retrieval failed."
        )

        return jsonify({
            "success": False,
            "message": (
                "Video processing failed. "
                "Check the VS Code terminal for details."
            )
        }), 500


# ==================================================
# 20. ERROR HANDLERS
# ==================================================

@app.errorhandler(CSRFError)
def handle_csrf_error(error):

    if request.path == "/upload":
        return jsonify({
            "success": False,
            "message": (
                "Security token expired or invalid. "
                "Refresh the page and try again."
            )
        }), 400

    return (
        "Security validation failed. Please refresh the page and try again.",
        400
    )


@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "message": (
            "The video exceeds the 100 MB upload limit."
        )
    }), 413


@app.errorhandler(429)
def rate_limit_exceeded(error):

    return jsonify({
        "success": False,
        "message": (
            "Too many requests. "
            "Please wait one minute and try again."
        )
    }), 429


# ==================================================
# 21. INITIALIZE APPLICATION
# ==================================================

initialize_database()


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
