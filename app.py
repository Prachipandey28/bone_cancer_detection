"""
Bone Cancer Detection — Flask Backend
Uses YOLOv8 classification model (best.pt) to classify X-ray images
as 'cancer' or 'normal'.

Directory layout expected:
  bone_cancer_app/
  ├── app.py
  ├── templates/
  │   ├── index.html
  │   └── login.html
  └── weights/
      └── best.pt          ← your trained YOLOv8 weights

Run:
  pip install flask ultralytics pillow
  python app.py
"""

import io
import os
import re
import json
import time
import uuid
import shutil
import base64
import hashlib
import secrets
import tempfile
import threading
import datetime
import traceback

from dotenv import load_dotenv
load_dotenv()

# Detect Vercel serverless environment (read-only app directory; /tmp is writable)
IS_VERCEL = bool(os.environ.get("VERCEL"))
if IS_VERCEL:
    os.environ.setdefault("HOME", "/tmp")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
    os.environ.setdefault("TORCH_HOME", "/tmp/torch")
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    os.environ.setdefault("ULTRALYTICS_SETTINGS", "/tmp/Ultralytics/settings.json")

# Prevent Intel OpenMP duplicate library initialization crash on macOS Anaconda environments
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

from flask import Flask, request, jsonify, render_template, session, redirect, url_for, send_from_directory
from werkzeug.security import generate_password_hash, check_password_hash
from PIL import Image, UnidentifiedImageError

try:
    import requests
except ImportError:
    requests = None

try:
    import numpy as np
except Exception as _np_err:
    print(f"[WARN] Could not import numpy: {_np_err}")
    np = None

try:
    import cv2
except Exception as _cv2_err:
    print(f"[WARN] Could not import cv2 (will use PIL/NumPy fallback for Grad-CAM): {_cv2_err}")
    cv2 = None

torch = None
YOLO = None
classify_transforms = None
_ml_import_error = None
try:
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import classify_transforms
except Exception as _ml_err:
    _ml_import_error = str(_ml_err)
    print(f"[WARN] Could not import ML stack at startup: {_ml_err}")

# ── configuration ────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "weights", "best.pt")

_env_model_path = os.environ.get("MODEL_PATH", "").strip()
if _env_model_path:
    MODEL_PATH = _env_model_path if os.path.isabs(_env_model_path) else os.path.join(BASE_DIR, _env_model_path)
else:
    MODEL_PATH = DEFAULT_MODEL_PATH

# Fallback to default weights if MODEL_PATH points to a directory or missing path
if not MODEL_PATH or os.path.isdir(MODEL_PATH) or not os.path.exists(MODEL_PATH):
    MODEL_PATH = DEFAULT_MODEL_PATH

if IS_VERCEL:
    UPLOAD_FOLDER = "/tmp/ostscan_uploads"
    UPLOAD_URL_PREFIX = "/uploads"
    SEED_USERS_FILE = os.path.join(BASE_DIR, "users.json")
    USERS_FILE = "/tmp/users.json"
    if not os.path.exists(USERS_FILE) and os.path.exists(SEED_USERS_FILE):
        try:
            shutil.copyfile(SEED_USERS_FILE, USERS_FILE)
        except OSError as e:
            print(f"[WARN] Could not seed /tmp/users.json: {e}")
else:
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
    UPLOAD_URL_PREFIX = "/static/uploads"
    USERS_FILE = os.path.join(BASE_DIR, "users.json")

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB

# Thread locks for concurrent requests under Gunicorn threads
model_lock = threading.Lock()
users_lock = threading.Lock()

# ── app setup ─────────────────────────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("SESSION_COOKIE_SECURE", "false").lower() == "true"

_secret_key = os.environ.get("SECRET_KEY", "").strip()
if not _secret_key:
    if IS_VERCEL:
        # Derive a stable key across all Vercel serverless instances when SECRET_KEY isn't configured
        _seed = "|".join([
            os.environ.get("VERCEL_GIT_REPO_ID", ""),
            os.environ.get("VERCEL_PROJECT_ID", ""),
            os.environ.get("VERCEL_PROJECT_PRODUCTION_URL", ""),
            os.environ.get("VERCEL_ENV", "production"),
            "osteoscan-vercel-session-v1",
        ])
        _secret_key = hashlib.sha256(_seed.encode("utf-8")).hexdigest()
        print("[WARN] SECRET_KEY env var not set; derived stable Vercel session key.")
    else:
        _secret_key = secrets.token_hex(32)
        print("[WARN] SECRET_KEY env var not set; using ephemeral key (sessions reset on restart).")
app.secret_key = _secret_key

try:
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
except OSError as e:
    print(f"[WARN] Could not create upload directory {UPLOAD_FOLDER}: {e}")

# ── load model (eager locally, lazy on Vercel for fast cold starts) ───────────
model = None
_model_error = _ml_import_error


def get_model():
    global model, _model_error
    if model is not None:
        return model
    if YOLO is None:
        _model_error = _ml_import_error or "Ultralytics YOLO is not installed."
        return None
    if not os.path.exists(MODEL_PATH):
        _model_error = f"Model weights not found at {MODEL_PATH}"
        return None
    try:
        print(f"[INFO] Loading model from: {MODEL_PATH}")
        model = YOLO(MODEL_PATH, task="classify")
        _model_error = None
        print("[INFO] Model loaded ✅")
    except Exception as e:
        _model_error = str(e)
        print(f"[WARN] Could not load model: {e}")
        model = None
    return model


if not IS_VERCEL:
    get_model()


def apply_jet_colormap(heatmap_01):
    """Pure NumPy Jet colormap fallback when OpenCV (cv2) is unavailable."""
    v = np.clip(heatmap_01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


# ── thread-safe Grad-CAM generator ────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        
        self.forward_handle = self.target_layer.register_forward_hook(self.save_activation)
        self.backward_handle = self.target_layer.register_full_backward_hook(self.save_gradient)
        
    def save_activation(self, module, input, output):
        self.activations = output.detach()
        
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
        
    def __call__(self, x, target_class=0):
        self.model.zero_grad()
        outputs = self.model(x)
        
        if isinstance(outputs, tuple):
            logits = outputs[1]
        else:
            logits = outputs
            
        score = logits[0, target_class]
        score.backward()
        
        if self.activations is None or self.gradients is None:
            return None
            
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        weighted_activations = self.activations * pooled_gradients.view(1, self.activations.shape[1], 1, 1)
        heatmap = torch.mean(weighted_activations, dim=1).squeeze()
        heatmap = torch.clamp(heatmap, min=0)
        
        max_val = torch.max(heatmap)
        if max_val > 0:
            heatmap /= max_val
            
        return heatmap.cpu().numpy()
        
    def release(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


# ── helpers ──────────────────────────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def image_to_base64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def is_password_hashed(stored: str) -> bool:
    return isinstance(stored, str) and (
        stored.startswith("scrypt:") or stored.startswith("pbkdf2:")
    )


def verify_and_upgrade_password(users: dict, email: str, candidate: str) -> bool:
    user = users.get(email)
    if not user:
        return False
    stored = user.get("password", "")
    if not stored:
        return False
    if is_password_hashed(stored):
        return check_password_hash(stored, candidate)
    # Legacy plaintext password compatibility: verify and transparently upgrade to hash
    if stored == candidate:
        user["password"] = generate_password_hash(candidate)
        save_users(users)
        return True
    return False


def safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_users() -> dict:
    with users_lock:
        if not os.path.exists(USERS_FILE):
            save_users_unlocked({})
            return {}
        try:
            with open(USERS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception as e:
            print(f"[WARN] Could not read user database: {e}")
            return {}


def save_users_unlocked(users: dict):
    dir_name = os.path.dirname(USERS_FILE) or "."
    fd, tmp_path = tempfile.mkstemp(prefix="users_", suffix=".tmp", dir=dir_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(users, f, indent=4, ensure_ascii=False)
        os.replace(tmp_path, USERS_FILE)
    except Exception as e:
        print(f"[WARN] Could not write user database: {e}")
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass


def save_users(users: dict):
    with users_lock:
        save_users_unlocked(users)


def is_valid_email(email: str) -> bool:
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email))


def cleanup_upload_file(url_path: str):
    if not url_path:
        return
    if not (url_path.startswith("/static/uploads/") or url_path.startswith("/uploads/")):
        return
    filename = os.path.basename(url_path)
    full_path = os.path.join(UPLOAD_FOLDER, filename)
    try:
        if os.path.isfile(full_path):
            os.remove(full_path)
    except OSError as e:
        print(f"[WARN] Could not remove file {full_path}: {e}")


# ── error handlers ────────────────────────────────────────────────────────────
@app.errorhandler(413)
def handle_file_too_large(_error):
    return jsonify({"error": "File is too large. Maximum allowed size is 16 MB."}), 413


@app.errorhandler(500)
def handle_internal_error(_error):
    if request.path.startswith(("/predict", "/history", "/gemini_analysis", "/chat", "/health")):
        return jsonify({"error": "Internal server error. Please try again."}), 500
    return "Internal server error.", 500


# ── routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    return render_template("index.html")


@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    if not session.get("logged_in"):
        return jsonify({"error": "Unauthorized"}), 401
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("logged_in"):
        return redirect(url_for("index"))
        
    error = None
    if request.method == "POST":
        # Support both form data and JSON requests
        if request.is_json:
            data = request.get_json(silent=True) or {}
            username = str(data.get("username", "")) # can be email or name
            password = str(data.get("password", ""))
        else:
            username = request.form.get("username", "")
            password = request.form.get("password", "")
            
        username_query = username.lower().strip()
        password_query = password.strip()
        
        users = load_users()
        user_found = None
        user_email = None
        
        # Check by email key
        if username_query in users:
            user_found = users[username_query]
            user_email = username_query
        else:
            # Check by Name field (case insensitive match)
            for email_key, user_data in users.items():
                if user_data.get("name", "").lower().strip() == username_query:
                    user_found = user_data
                    user_email = email_key
                    break
                    
        if user_found and user_email and verify_and_upgrade_password(users, user_email, password_query):
            session["logged_in"] = True
            session["username"] = user_found.get("name")
            session["email"] = user_email
            if request.is_json:
                return jsonify({"status": "success", "message": "Authenticated"})
            return redirect(url_for("index"))
        else:
            error = "Invalid email/name or passcode."
            if request.is_json:
                return jsonify({"status": "error", "message": error}), 401
                
    return render_template("login.html", error=error)


@app.route("/register", methods=["GET", "POST"])
def register():
    if session.get("logged_in"):
        return redirect(url_for("index"))
        
    register_error = None
    if request.method == "POST":
        # Support both form data and JSON requests
        if request.is_json:
            data = request.get_json(silent=True) or {}
            name = str(data.get("name", ""))
            email = str(data.get("email", ""))
            password = str(data.get("password", ""))
        else:
            name = request.form.get("name", "")
            email = request.form.get("email", "")
            password = request.form.get("password", "")
            
        name = name.strip()
        email = email.lower().strip()
        password = password.strip()
        
        if not name or not email or not password:
            register_error = "All fields (Name, Email, Passcode) are required."
            if request.is_json:
                return jsonify({"status": "error", "message": register_error}), 400
            return render_template("login.html", register_error=register_error, active_tab="register")

        if not is_valid_email(email):
            register_error = "Please enter a valid email address."
            if request.is_json:
                return jsonify({"status": "error", "message": register_error}), 400
            return render_template("login.html", register_error=register_error, active_tab="register")

        if len(password) < 4:
            register_error = "Passcode must be at least 4 characters long."
            if request.is_json:
                return jsonify({"status": "error", "message": register_error}), 400
            return render_template("login.html", register_error=register_error, active_tab="register")
            
        users = load_users()
        if email in users:
            register_error = "This email address is already registered."
            if request.is_json:
                return jsonify({"status": "error", "message": register_error}), 400
            return render_template("login.html", register_error=register_error, active_tab="register")
            
        # Register the user with a securely hashed passcode
        users[email] = {
            "name": name,
            "password": generate_password_hash(password),
            "history": []
        }
        save_users(users)
        
        # Log in the user automatically
        session["logged_in"] = True
        session["username"] = name
        session["email"] = email
        
        if request.is_json:
            return jsonify({"status": "success", "message": "Account registered successfully."})
        return redirect(url_for("index"))
        
    return render_template("login.html", active_tab="register")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/history", methods=["GET"])
def history():
    if not session.get("logged_in"):
        return jsonify({"error": "Unauthorized session. Please login."}), 401
        
    email = session.get("email")
    users = load_users()
    if email in users:
        records = users[email].get("history", [])
        # Return sorted by newest first (reverse chronological)
        return jsonify(records[::-1])
    return jsonify([])


@app.route("/history/notes", methods=["POST"])
def history_notes():
    if not session.get("logged_in"):
        return jsonify({"error": "Unauthorized session. Please login."}), 401
        
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Missing payload"}), 400
        
    case_id = data.get("case_id")
    notes = str(data.get("notes", "")).strip()
    record_fallback = data.get("record")
    
    if not case_id:
        return jsonify({"error": "Case ID is required"}), 400
        
    email = session.get("email")
    users = load_users()
    
    if email:
        if email not in users:
            users[email] = {
                "name": session.get("username", email),
                "password": "",
                "history": []
            }
        history_list = users[email].setdefault("history", [])
        for record in history_list:
            if record.get("case_id") == case_id:
                record["notes"] = notes
                save_users(users)
                return jsonify({"status": "success", "message": "Notes saved to case history."})
        # On ephemeral serverless containers (e.g. Vercel /tmp), restore the case record if client provides it
        if isinstance(record_fallback, dict) and record_fallback.get("case_id") == case_id:
            restored = {
                "case_id": case_id,
                "timestamp": record_fallback.get("timestamp", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                "patient_name": record_fallback.get("patient_name", "PAT-TEMP"),
                "patient_age": record_fallback.get("patient_age", "—"),
                "anatomical_site": record_fallback.get("anatomical_site", "Other / General"),
                "prediction": record_fallback.get("prediction", ""),
                "confidence": safe_float(record_fallback.get("confidence"), 0.0),
                "class_probabilities": record_fallback.get("class_probabilities", {}),
                "image_url": record_fallback.get("image_url", ""),
                "heatmap_url": record_fallback.get("heatmap_url"),
                "notes": notes,
            }
            history_list.append(restored)
            save_users(users)
            return jsonify({"status": "success", "message": "Notes saved to case history."})
                
    return jsonify({"error": "Case record not found."}), 404


@app.route("/history/delete", methods=["POST"])
def history_delete():
    if not session.get("logged_in"):
        return jsonify({"error": "Unauthorized session. Please login."}), 401
        
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Missing payload"}), 400
        
    case_id = data.get("case_id")
    if not case_id:
        return jsonify({"error": "Case ID is required"}), 400
        
    email = session.get("email")
    users = load_users()
    
    if email in users and "history" in users[email]:
        history_list = users[email]["history"]
        removed_records = [record for record in history_list if record["case_id"] == case_id]
        updated_history = [record for record in history_list if record["case_id"] != case_id]
        
        if len(updated_history) < len(history_list):
            users[email]["history"] = updated_history
            save_users(users)
            for rec in removed_records:
                cleanup_upload_file(rec.get("image_url", ""))
                cleanup_upload_file(rec.get("heatmap_url", ""))
            return jsonify({"status": "success", "message": f"Case record {case_id} deleted successfully."})
            
    return jsonify({"error": "Case record not found."}), 404

@app.route("/case/<case_id>/insights")
def case_insights(case_id):
    if not session.get("logged_in"):
        return redirect(url_for("login"))
        
    email = session.get("email")
    users = load_users()
    record = None
    if email in users and "history" in users[email]:
        for rec in users[email]["history"]:
            if rec["case_id"] == case_id:
                record = rec
                break
                
    if not record:
        return "Case record not found.", 404
        
    return render_template("insights.html", record=record)


@app.route("/predict", methods=["POST"])
def predict():
    if not session.get("logged_in"):
        return jsonify({"error": "Unauthorized session. Please login."}), 401

    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use JPG, JPEG, PNG, BMP, or WEBP."}), 400
    active_model = get_model()
    if active_model is None:
        detail = f" ({_model_error})" if _model_error else ""
        return jsonify({"error": f"Model not loaded{detail}. Place best.pt in ./weights/"}), 503

    # Patient metadata values
    patient_name = request.form.get("patientName", "PAT-TEMP").strip() or "PAT-TEMP"
    patient_age = request.form.get("patientAge", "—").strip() or "—"
    anatomical_site = request.form.get("anatomicalSite", "Other / General").strip() or "Other / General"

    try:
        # Read and validate image
        img_bytes = file.read()
        try:
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError):
            return jsonify({"error": "Invalid or corrupted image file. Please upload a valid X-ray image."}), 400

        # Ensure upload folder exists (important on ephemeral cloud hosts)
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)

        # Save visual file as PNG with matching .png extension and unique ID
        timestamp_sec = int(time.time())
        unique_suffix = uuid.uuid4().hex[:6]
        safe_email = re.sub(r"[^a-zA-Z0-9_]", "_", session.get("email", "anonymous"))
        filename = f"scan_{safe_email}_{timestamp_sec}_{unique_suffix}.png"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        pil_img.save(filepath, "PNG")
        image_url = f"{UPLOAD_URL_PREFIX}/{filename}"

        # Run inference and Grad-CAM under a lock so hooks & model state stay thread-safe
        heatmap_url = None
        heatmap_b64 = None
        with model_lock:
            results = active_model(pil_img, verbose=False)
            r = results[0]

            # Extract predictions
            probs = r.probs
            top1_idx = int(probs.top1)
            top1_label = r.names[top1_idx]
            top1_conf = float(probs.top1conf)

            # Build full class probability table
            class_probs = {
                r.names[i]: round(float(probs.data[i]), 4)
                for i in range(len(r.names))
            }

            # Generate Grad-CAM Heatmap for the predicted class
            try:
                if torch is not None and np is not None and classify_transforms is not None and hasattr(active_model, "model"):
                    py_model = active_model.model
                    if hasattr(py_model, "model") and len(py_model.model) > 9 and hasattr(py_model.model[9], "conv"):
                        py_model.eval()
                        target_layer = py_model.model[9].conv

                        transform = classify_transforms(224)
                        img_tensor = transform(pil_img).unsqueeze(0)
                        device = next(py_model.parameters()).device
                        img_tensor = img_tensor.to(device)
                        img_tensor.requires_grad = True

                        cam_generator = GradCAM(py_model, target_layer)
                        try:
                            with torch.enable_grad():
                                heatmap = cam_generator(img_tensor, target_class=top1_idx)
                        finally:
                            cam_generator.release()

                        if heatmap is not None:
                            heatmap_filename = f"gradcam_{safe_email}_{timestamp_sec}_{unique_suffix}.png"
                            heatmap_filepath = os.path.join(UPLOAD_FOLDER, heatmap_filename)
                            if cv2 is not None:
                                img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                                h, w, _ = img_cv.shape
                                heatmap_resized = cv2.resize(heatmap, (w, h))
                                heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
                                superimposed = cv2.addWeighted(img_cv, 0.65, heatmap_color, 0.35, 0)
                                cv2.imwrite(heatmap_filepath, superimposed)
                                hm_rgb_arr = cv2.cvtColor(superimposed, cv2.COLOR_BGR2RGB)
                                hm_thumb = Image.fromarray(hm_rgb_arr)
                            else:
                                img_rgb = np.array(pil_img, dtype=np.float32)
                                h, w, _ = img_rgb.shape
                                hm_pil = Image.fromarray(np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)).resize((w, h), Image.BILINEAR)
                                hm_01 = np.array(hm_pil, dtype=np.float32) / 255.0
                                hm_rgb = apply_jet_colormap(hm_01).astype(np.float32)
                                blended = np.clip(img_rgb * 0.65 + hm_rgb * 0.35, 0, 255).astype(np.uint8)
                                hm_thumb = Image.fromarray(blended)
                                hm_thumb.save(heatmap_filepath, "PNG")
                            hm_thumb.thumbnail((512, 512))
                            heatmap_b64 = image_to_base64(hm_thumb)
                            heatmap_url = f"{UPLOAD_URL_PREFIX}/{heatmap_filename}"
                            print(f"[INFO] Grad-CAM heatmap generated: {heatmap_url}")
            except Exception as cam_err:
                print(f"[WARN] Failed to generate Grad-CAM: {cam_err}")
                traceback.print_exc()

        # Encode image for response (thumbnail)
        thumb = pil_img.copy()
        thumb.thumbnail((512, 512))
        img_b64 = image_to_base64(thumb)

        # Construct and log case history
        case_id = f"SCAN-{unique_suffix.upper()}"
        formatted_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        history_record = {
            "case_id": case_id,
            "timestamp": formatted_time,
            "patient_name": patient_name,
            "patient_age": patient_age,
            "anatomical_site": anatomical_site,
            "prediction": top1_label,
            "confidence": round(top1_conf * 100, 2),
            "class_probabilities": class_probs,
            "image_url": image_url,
            "heatmap_url": heatmap_url,
            "notes": ""
        }

        email = session.get("email")
        users = load_users()
        if email:
            if email not in users:
                users[email] = {
                    "name": session.get("username", email),
                    "password": "",
                    "history": []
                }
            users[email].setdefault("history", []).append(history_record)
            save_users(users)

        return jsonify({
            "prediction": top1_label,
            "confidence": round(top1_conf * 100, 2),
            "class_probabilities": class_probs,
            "image_b64": img_b64,
            "heatmap_b64": heatmap_b64,
            "image_url": image_url,
            "heatmap_url": heatmap_url,
            "case_id": case_id,
            "timestamp": formatted_time,
            "status": "success",
        })

    except Exception:
        traceback.print_exc()
        return jsonify({"error": "Inference failed. Check server logs."}), 500

def generate_simulated_insights(prediction, confidence, patient_name, patient_age, anatomical_site):
    is_malignant = str(prediction).lower() == "cancer"
    confidence = safe_float(confidence, 0.0)
    
    # English Simulated Data
    if is_malignant:
        en_observations = (
            f"The deep neural diagnostic pipeline detected a localized malignant bone pattern at the {anatomical_site} "
            f"with {confidence:.1f}% confidence. The scan indicates cortical thinning and potentially osteolytic signatures "
            f"characteristic of high-grade bone lesions. Given the patient's demographic ({patient_age}), "
            f"immediate clinical and radiological correlation is indicated."
        )
        en_precautions = [
            "Pathological Fracture Risk: Enforce strict non-weight-bearing or protective support protocols on the affected limb.",
            "Avoid physical manipulation or deep tissue massage of the local area to minimize micro-fracture risks.",
            "Monitor patient closely for systemic symptoms including low-grade fever, unexplained weight loss, or persistent nocturnal bone pain.",
            "Restrict strenuous physical exercises or impact activities until clinical staging is finalized."
        ]
        en_recommendations = [
            f"Order an urgent High-Resolution Contrast-Enhanced MRI or CT scan of the {anatomical_site} for detailed soft-tissue staging.",
            "Secure a referral to a certified Orthopedic Oncologist for multidisciplinary tumor board (MDT) staging.",
            "Schedule a clinical core needle biopsy of the identified lesion under image-guided navigation.",
            "Conduct comprehensive blood workups, including Serum Alkaline Phosphatase (ALP) and Lactate Dehydrogenase (LDH)."
        ]
    else:
        en_observations = (
            f"Neural telemetry shows uniform cortical density and smooth joint boundaries at the {anatomical_site} "
            f"with {confidence:.1f}% confidence. No active osteolytic bone destruction or classic malignant osteosarcoma "
            f"signatures are identified. Cortical borders appear intact with normal skeletal alignment."
        )
        en_precautions = [
            "Maintain standard musculoskeletal support; avoid unnecessary strain if pain persists.",
            "Advise the patient to monitor for any developing swelling, redness, or localized heat over the joint.",
            "Follow general joint protection guidelines and avoid sudden high-impact loading if recovering from soft-tissue trauma.",
            "Report immediately if there is any sudden increase in localized pain, especially at rest or during the night."
        ]
        en_recommendations = [
            "Recommend clinical evaluation by an orthopedic specialist or physical therapist if mechanical pain persists.",
            "Utilize conservative management protocols (e.g., R.I.C.E.) for suspected joint sprain or ligamentous strain.",
            "Schedule a standard follow-up radiograph in 4-6 weeks if symptoms fail to resolve with conservative therapy.",
            "Consider soft-tissue imaging (Ultrasound or MRI) if there is clinical suspicion of a ligament, tendon, or meniscus tear."
        ]
        
    # Hindi Simulated Data
    if is_malignant:
        hi_observations = (
            f"डीप न्यूरल डायग्नोस्टिक पाइपलाइन ने {anatomical_site} पर {confidence:.1f}% विश्वास के साथ एक स्थानीय घातक हड्डी के स्वरूप (कैंसर के लक्षण) का पता लगाया है। स्कैन कॉर्टिकल क्षति और ऑस्टियोलाइटिक विशेषताओं को दर्शाता है जो उच्च-श्रेणी के हड्डी के घावों की विशेषता हैं। रोगी के जनसांख्यिकीय ({patient_age}) को देखते हुए, तत्काल नैदानिक और रेडियोलॉजिकल संबंध स्थापित करना संकेतित है।"
        )
        hi_precautions = [
            "हड्डी टूटने का खतरा (Pathological Fracture Risk): प्रभावित अंग पर वजन न डालें और चलने-फिरने के लिए आवश्यक सुरक्षा उपकरण का उपयोग करें।",
            "प्रभावित क्षेत्र की मालिश (Deep Tissue Massage) या किसी भी प्रकार के शारीरिक खिंचाव से बचें, ताकि सूक्ष्म-फ्रैक्चर के जोखिम को कम किया जा सके।",
            "मरीज की कड़ी निगरानी करें: बुखार, वजन में अचानक कमी, या रात में होने वाले तेज हड्डी के दर्द जैसे लक्षणों पर ध्यान दें।",
            "नैदानिक जाँच पूरी होने तक किसी भी प्रकार की भारी शारीरिक कसरत या उच्च-प्रभाव वाली गतिविधियों को पूरी तरह से प्रतिबंधित करें।"
        ]
        hi_recommendations = [
            f"विस्तृत नरम ऊतक जाँच के लिए {anatomical_site} का तत्काल हाई-रिज़ॉल्यूशन कंट्रास्ट-एन्हांस्ड एमआरआई (MRI) या सीटी स्कैन करवाएं।",
            "बहु-विषयक ट्यूमर बोर्ड (MDT) द्वारा जाँच के लिए एक प्रमाणित ऑर्थोपेडिक ऑन्कोलॉजिस्ट (हड्डी कैंसर विशेषज्ञ) के पास तुरंत रेफर करें।",
            "इमेज-निर्देशित नेविगेशन के तहत प्रभावित घाव की क्लीनिकल कोर नीडल बायोप्सी (Biopsy) निर्धारित करें।",
            "सीरम एल्कलाइन फॉस्फेट (ALP) और लैक्टेट डिहाइड्रोजनेज (LDH) सहित व्यापक रक्त जाँच करवाएं।"
        ]
    else:
        hi_observations = (
            f"न्यूरल टेलीमेट्री {anatomical_site} पर {confidence:.1f}% विश्वास के साथ समान कॉर्टिकल घनत्व और सुचारू जोड़ सीमाओं को दर्शाती है। कोई सक्रिय ऑस्टियोलाइटिक हड्डी विनाश या क्लासिक ऑस्टियोसारकोमा संकेत नहीं पाए गए हैं। स्केलेटल संरेखण सामान्य है।"
        )
        hi_precautions = [
            "सामान्य मस्कुलोस्केलेटल सहायता बनाए रखें; दर्द बने रहने पर अनावश्यक खिंचाव से बचें।",
            "रोगी को सलाह दें कि वे प्रभावित जोड़ पर सूजन, लाली या गर्मी विकसित होने की निगरानी करें।",
            "जोड़ सुरक्षा दिशानिर्देशों का पालन करें और अचानक से बहुत भारी वजन उठाने से बचें।",
            "यदि रात में या आराम करते समय दर्द में अचानक वृद्धि होती है, तो तुरंत रिपोर्ट करें।"
        ]
        hi_recommendations = [
            "यांत्रिक दर्द बने रहने पर ऑर्थोपेडिक विशेषज्ञ या फिजियोथेरेपिस्ट द्वारा मूल्यांकन की सिफारिश करें।",
            "जोड़ मोच या लिगामेंट खिंचाव के लिए सामान्य रूढ़िवादी प्रबंधन (R.I.C.E.) प्रोटोकॉल का उपयोग करें।",
            "यदि रूढ़िवादी चिकित्सा से लक्षण ठीक नहीं होते हैं, तो 4-6 सप्ताह में एक सामान्य अनुवर्ती एक्स-रे निर्धारित करें।",
            "लिगामेंट, कण्डरा या मेनिस्कस फटने की क्लीनिकल आशंका होने पर नरम-ऊतक इमेजिंग (अल्ट्रासाउंड या एमआरआई) पर विचार करें।"
        ]
        
    return {
        "en": {
            "observations": en_observations,
            "precautions": en_precautions,
            "recommendations": en_recommendations
        },
        "hi": {
            "observations": hi_observations,
            "precautions": hi_precautions,
            "recommendations": hi_recommendations
        },
        "simulated": True
    }


@app.route("/gemini_analysis", methods=["POST"])
def gemini_analysis():
    if not session.get("logged_in"):
        return jsonify({"error": "Unauthorized session. Please login."}), 401
        
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Missing payload"}), 400
        
    case_id = data.get("case_id")
    prediction = data.get("prediction")
    confidence = safe_float(data.get("confidence"), 0.0)
    class_probabilities = data.get("class_probabilities", {})
    patient_name = data.get("patient_name", "PAT-TEMP")
    patient_age = data.get("patient_age", "—")
    anatomical_site = data.get("anatomical_site", "Other / General")
    
    if not case_id or not prediction:
        return jsonify({"error": "Missing required fields"}), 400
        
    # Get API key from environment
    api_key = os.environ.get("GEMINI_API_KEY")  
    
    insights = None
    is_simulated = False
    
    if not api_key:
        print("[INFO] GEMINI_API_KEY env variable not set. Generating simulated clinical insights.")
        insights = generate_simulated_insights(prediction, confidence, patient_name, patient_age, anatomical_site)
        is_simulated = True
    else:
        try:
            import urllib.request
            
            prompt = f"""
You are an expert orthopedic oncologist and senior radiologist clinical assistant.
Analyze the following deep learning computer vision scan telemetry and patient intake metadata:

[SCAN TELEMETRY]
- Neural Classification Verdict: {prediction.upper()}
- Model Staging Confidence: {confidence:.2f}%
- Neural Probabilities: {json.dumps(class_probabilities)}

[PATIENT METADATA]
- Patient Name/Ref: {patient_name}
- Patient Age/Gender: {patient_age}
- Anatomical Joint/Site: {anatomical_site}

Provide a JSON object containing both English ('en') and Hindi ('hi') clinical insights.
For 'en' (English) and 'hi' (Hindi), generate:
1. 'observations': A highly professional, context-specific summary of radiological observations (2-3 sentences). Discuss potential implications of the neural findings for this specific joint/anatomical site ({anatomical_site}) and patient age ({patient_age}). Mention any standard features or anomalies associated with {prediction} scans. Write the 'hi' version in clear, professional medical Hindi.
2. 'precautions': A list of 3-4 highly relevant precautions. For MALIGNANT, include strict instructions like non-weight-bearing protocols if pathological fracture risk exists, avoiding vigorous manipulation, and immediate oncological isolation. For NORMAL, include general safety, monitoring for developing symptoms, and proper ergonomics. Write the 'hi' version in clear, professional medical Hindi.
3. 'recommendations': A list of 3-4 advanced diagnostic next-steps or clinical routings. For MALIGNANT, recommend contrast MRI, core needle biopsy, orthopedic oncology referral, blood workups (ALP, LDH). For NORMAL, recommend clinical follow-up if symptoms persist, physical therapy if mechanical, or routine surveillance. Write the 'hi' version in clear, professional medical Hindi.

Maintain a strict, objective, professional medical tone. Do NOT include generic disclaimers in the generated fields, as a global system disclaimer is already rendered on the report.
"""
            
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
            headers = {
                "Content-Type": "application/json"
            }
            payload = {
                "contents": [
                    {
                        "parts": [
                            {
                                "text": prompt
                            }
                        ]
                    }
                ],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseSchema": {
                        "type": "OBJECT",
                        "properties": {
                            "en": {
                                "type": "OBJECT",
                                "properties": {
                                    "observations": {
                                        "type": "STRING",
                                        "description": "Professional clinical observations in English."
                                    },
                                    "precautions": {
                                        "type": "ARRAY",
                                        "items": { "type": "STRING" },
                                        "description": "List of key precautions in English."
                                    },
                                    "recommendations": {
                                        "type": "ARRAY",
                                        "items": { "type": "STRING" },
                                        "description": "List of clinical recommendations in English."
                                    }
                                },
                                "required": ["observations", "precautions", "recommendations"]
                            },
                            "hi": {
                                "type": "OBJECT",
                                "properties": {
                                    "observations": {
                                        "type": "STRING",
                                        "description": "Professional clinical observations translated or written directly in clear, formal Hindi."
                                    },
                                    "precautions": {
                                        "type": "ARRAY",
                                        "items": { "type": "STRING" },
                                        "description": "List of key precautions in formal Hindi."
                                    },
                                    "recommendations": {
                                        "type": "ARRAY",
                                        "items": { "type": "STRING" },
                                        "description": "List of clinical recommendations in formal Hindi."
                                    }
                                },
                                "required": ["observations", "precautions", "recommendations"]
                            }
                        },
                        "required": ["en", "hi"]
                    }
                }
            }
            
            req_data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=req_data, headers=headers, method="POST")
            
            with urllib.request.urlopen(req, timeout=15) as response:
                res_data = response.read().decode("utf-8")
                res_json = json.loads(res_data)
                
                # Extract structured text response
                text_content = res_json["candidates"][0]["content"]["parts"][0]["text"]
                insights = json.loads(text_content)
                insights["simulated"] = False
                
        except Exception as e:
            print(f"[WARN] Gemini API call failed: {e}. Falling back to simulated insights.")
            traceback.print_exc()
            insights = generate_simulated_insights(prediction, confidence, patient_name, patient_age, anatomical_site)
            is_simulated = True
            
    # Save the insights to the user's history in users.json
    email = session.get("email")
    users = load_users()
    if email in users and "history" in users[email]:
        for record in users[email]["history"]:
            if record["case_id"] == case_id:
                record["gemini_analysis"] = insights
                save_users(users)
                break
                
    return jsonify({
        "status": "success",
        "insights": insights,
        "is_simulated": is_simulated
    })


@app.route("/health")
def health():
    active = model if IS_VERCEL else (model or get_model())
    weights_exists = os.path.exists(MODEL_PATH)
    return jsonify({
        "status": "ok",
        "model_loaded": active is not None or (IS_VERCEL and weights_exists and YOLO is not None),
        "model_initialized": active is not None,
        "weights_present": weights_exists,
        "cv2_available": cv2 is not None,
        "numpy_available": np is not None,
        "torch_available": torch is not None,
        "ultralytics_available": YOLO is not None,
        "model_error": _model_error,
        "model_path": MODEL_PATH,
    })


def generate_simulated_chat_response(query, current_scan, current_insights, language):
    query_lower = query.lower()
    
    # Context Staging
    is_malignant = False
    if current_scan and current_scan.get('prediction', '').lower() == 'cancer':
        is_malignant = True
        
    patient_ref = current_scan.get('patient_name', 'PAT-TEMP') if current_scan else 'PAT-TEMP'
    anatomical = current_scan.get('anatomical_site', 'affected limb') if current_scan else 'affected area'
    
    is_hi = language == 'hi' or any(c in query for c in ['कैंसर', 'इलाज', 'दवा', 'क्या', 'हड्डी', 'जांच', 'सावधानी', 'नमस्ते', 'बचाव', 'दर्द', 'बीमारी'])

    if is_hi:
        if any(w in query_lower for w in ["नमस्ते", "हेलो", "प्रणाम", "hey", "hello", "hi"]):
            return f"नमस्ते! मैं आपका ऑस्टियोस्कैन एआई क्लीनिकल को-पायलट हूँ। {patient_ref} के संदर्भ में, मैं आपकी सहायता के लिए तैयार हूँ। आप मुझसे इस केस की जांच, स्टेजिंग, या आवश्यक सावधानियों के बारे में पूछ सकते हैं।"
        elif any(w in query_lower for w in ["कैंसर", "घातक", "बीमारी", "कैसा", "क्या है", "दिक्कत", "समस्या", "रोग", "malignant", "issue", "problem"]):
            if is_malignant:
                return f"ऑस्टियोस्कैन न्यूरल कोर ने {patient_ref} के {anatomical} पर एक घातक ट्यूमर पैटर्न (Malignant bone cancer pattern) की पहचान की है। स्कैन कॉर्टिकल थिनिंग और ऑस्टियोलाइटिक सीमाओं को दर्शाता है, जो तत्काल रेफरल और बायोप्सी की मांग करता है।"
            else:
                return f"रोगी {patient_ref} का स्कैन सामान्य दिखाई दे रहा है। {anatomical} पर हड्डी की घनत्व और जोड़ की सीमाएं सुचारू हैं, और कैंसर/ऑस्टियोसारकोमा के कोई सक्रिय संकेत नहीं हैं।"
        elif any(w in query_lower for w in ["सावधानी", "बचाव", "परहेज", "रोक", "precaution"]):
            if is_malignant:
                return "घातक पैटर्न के लिए अत्यंत महत्वपूर्ण नैदानिक सावधानियां:\n1. पैथोलॉजिकल फ्रैक्चर के जोखिम के कारण प्रभावित अंग पर भारी वजन बिल्कुल न डालें।\n2. प्रभावित क्षेत्र की मालिश, भारी खिंचाव या अनावश्यक शारीरिक हेरफेर से बचें।\n3. रात के दर्द या लगातार बुखार जैसे लक्षणों की कड़ी निगरानी करें।"
            else:
                return "सामान्य स्कैन के लिए सावधानियां:\n1. अचानक भारी भार उठाने या अनावश्यक मस्कुलोस्केलेटल तनाव से बचें।\n2. प्रभावित जोड़ पर असामान्य गर्मी या सूजन की निगरानी करें।"
        elif any(w in query_lower for w in ["बायोप्सी", "biopsy", "mri", "जांच", "एक्सरे", "xray", "टेस्ट", "scan"]):
            return f"निदान की अंतिम पुष्टि के लिए इमेज-निर्देशित क्लीनिकल कोर नीडल बायोप्सी (Biopsy) स्वर्ण मानक है। आस-पास के कोमल ऊतकों में फैलाव की जांच के लिए {anatomical} का तत्काल कंट्रास्ट-एन्हांस्ड एमआरआई (MRI) कराना आवश्यक है।"
        elif any(w in query_lower for w in ["इलाज", "ट्रीटमेंट", "treatment", "डॉक्टर", "ऑन्कोलॉजिस्ट"]):
            return f"संदीग्ध घातक निष्कर्षों को देखते हुए, रोगी {patient_ref} को तुरंत एक प्रमाणित ऑर्थोपेडिक ऑन्कोलॉजिस्ट और मल्टी-डिसिप्लिनरी ट्यूमर बोर्ड (MDT) के पास रेफर किया जाना चाहिए। साथ ही रक्त जांच (Serum ALP, LDH) भी कराई जानी चाहिए।"
        else:
            status_text = "घातक पैटर्न" if is_malignant else "सामान्य हड्डी संरचना"
            return f"नमस्ते! {patient_ref} के संदर्भ में ({status_text} - {anatomical}): मैं आपकी किस प्रकार सहायता कर सकता हूँ? आप मुझसे Staging (बायोप्सी/एमआरआई) या आवश्यक Precautions (सावधानियां) के बारे में पूछ सकते हैं।"
    else:
        # English replies
        if any(w in query_lower for w in ["hello", "hi", "hey", "greetings"]):
            return f"Hello! I am your OsteoScan AI Co-Pilot. I am statefully aware of patient {patient_ref}'s active telemetry. How can I assist you with clinical correlations, guidelines, or diagnostic next steps today?"
        elif any(w in query_lower for w in ["cancer", "malignant", "issue", "problem", "disease", "diagnosis", "verdict", "what", "find", "happen", "report", "image", "scan", "xray", "x-ray"]):
            if is_malignant:
                return f"The active diagnostics for {patient_ref} show a MALIGNANT bone pattern at the {anatomical} with {safe_float(current_scan.get('confidence'), 0.0):.1f}% confidence. Key features indicate active osteolytic bone destruction and cortical thinning, requiring urgent isolation and clinical staging."
            else:
                return f"The active skeletal borders for {patient_ref} appear intact. Smooth joint boundaries and uniform cortical density at the {anatomical} indicate a uniform normal skeletal structure with no signs of active osteosarcoma."
        elif any(w in query_lower for w in ["precaution", "fracture", "safety", "careful", "avoid", "protect"]):
            if is_malignant:
                return "Critical clinical precautions for active malignant findings:\n1. Strict non-weight-bearing support or protective immobilization on the affected limb to prevent pathological fracture.\n2. Strictly avoid heavy physical manipulation, deep tissue mobilization, or heat therapies.\n3. Closely monitor for oncology red-flags (constant rest pain, spikes in fever)."
            else:
                return "Standard clinical precautions for normal bone radiographs:\n1. Maintain progressive recovery; avoid heavy impact loading if mechanical pain persists.\n2. Advise the patient to monitor for local warmth or erythema."
        elif any(w in query_lower for w in ["biopsy", "mri", "ct", "ultrasound", "imaging", "test", "next step", "guideline"]):
            return f"For suspected high-grade bone lesions at the {anatomical}, the standard clinical pathway is a High-Resolution Contrast-Enhanced MRI to stage local margins, followed by an image-guided core needle biopsy for pathological confirmation."
        elif any(w in query_lower for w in ["treatment", "care", "therapy", "doctor", "oncologist", "referral", "cure", "do"]):
            return f"For suspicious oncological scans, establish immediate referral to a certified Orthopedic Oncologist and coordinate a multidisciplinary tumor board (MDT). Staging baseline blood markers (ALP, LDH) should also be checked."
        else:
            status_text = "malignant bone pattern" if is_malignant else "uniform normal bone structure"
            return f"Regarding patient {patient_ref} ({status_text} observed at the {anatomical}): I can provide details on Staging Guidelines (Biopsy/MRI), critical Precautions, or Oncology Referral pathways. What specific details would you like to review?"


@app.route("/chat", methods=["POST"])
def chat():
    if not session.get("logged_in"):
        return jsonify({"error": "Unauthorized session. Please login."}), 401
        
    data = request.get_json(silent=True)
    if not data or not data.get("message"):
        return jsonify({"error": "Missing message content."}), 400
        
    user_message = str(data.get("message"))
    chat_history = data.get("history", [])
    current_scan = data.get("current_scan")
    current_insights = data.get("current_insights")
    active_language = data.get("language", "en")
    
    api_key = os.environ.get("GEMINI_API_KEY")
    
    # System Context
    system_context = """
You are "OsteoScan AI Co-Pilot", an orthopedic oncology clinical decision-support assistant.
Your goal is to support the radiologist or clinician in analyzing bone scans, answering their clinical, diagnostic, and pathological questions, and providing medical suggestions.

Maintain a professional, helpful, objective, and empathetic clinical medical tone. 
Always make it clear that your answers are AI decision-support insights and the final diagnosis lies with a licensed medical practitioner.
"""

    if current_scan:
        system_context += f"""
Current Active Case Context:
- Patient Name/Ref: {current_scan.get('patient_name', 'PAT-TEMP')}
- Age/Gender: {current_scan.get('patient_age', '—')}
- Anatomical Joint/Site: {current_scan.get('anatomical_site', 'General')}
- YOLOv8 Classification Prediction: {str(current_scan.get('prediction', '—')).upper()}
- Staging Model Confidence: {safe_float(current_scan.get('confidence'), 0.0):.2f}%
"""
    if current_insights:
        active_block = current_insights
        if isinstance(current_insights, dict) and current_insights.get("en") and current_insights.get("hi"):
            active_block = current_insights["hi"] if active_language == "hi" else current_insights["en"]
        system_context += f"""
Gemini Clinical Assistant Insights:
- Observations: {active_block.get('observations', '—')}
- Critical Precautions: {", ".join(active_block.get('precautions', []))}
- Clinical Recommendations: {", ".join(active_block.get('recommendations', []))}
"""

    system_context += f"""
Respond in the active selected language if possible ({'Hindi' if active_language == 'hi' else 'English'}), or match the language used by the clinician in their query. Keep your explanations clear, structured, and clinically precise.
"""

    if api_key:
        try:
            contents = []

            # Append history in Gemini API contents format (exclude the latest user message if duplicated)
            for turn in chat_history[:-1] if chat_history and chat_history[-1].get("role") == "user" and chat_history[-1].get("text") == user_message else chat_history:
                role = "user" if turn.get("role") == "user" else "model"
                contents.append({
                    "role": role,
                    "parts": [{"text": str(turn.get("text", ""))}]
                })

            contents.append({
                "role": "user",
                "parts": [{"text": user_message}]
            })

            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"

            payload = {
                "contents": contents,
                "systemInstruction": {
                    "parts": [{"text": system_context}]
                },
                "generationConfig": {
                    "temperature": 0.2,
                    "maxOutputTokens": 800
                }
            }

            if requests is not None:
                response = requests.post(url, json=payload, timeout=15)
                if response.status_code != 200:
                    raise Exception(f"Gemini returned {response.status_code}")
                res_json = response.json()
            else:
                import urllib.request
                req_data = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(
                    url,
                    data=req_data,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    res_json = json.loads(resp.read().decode("utf-8"))

            ai_text = res_json["candidates"][0]["content"]["parts"][0]["text"]

            return jsonify({
                "status": "success",
                "reply": ai_text,
                "is_simulated": False
            })

        except Exception as e:
            print(f"[ERROR] Chat Gemini API failed: {e}")

    # Fallback to simulated response
    reply = generate_simulated_chat_response(user_message, current_scan, current_insights, active_language)
    return jsonify({
        "status": "success",
        "reply": reply,
        "is_simulated": True
    })

# ── entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode, host="0.0.0.0", port=port)