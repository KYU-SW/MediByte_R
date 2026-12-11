import os
import json
import math
import uuid
import sqlite3
import hashlib
from datetime import datetime

import cv2
import numpy as np
import pydicom
from flask import Flask, render_template, request, jsonify, url_for
from ultralytics import YOLO


# =========================================================
# 1. Flask 및 기본 설정
# =========================================================

app = Flask(__name__)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_5.pt")   # YOLO26s (2026.12 모델 비교 후 교체, UC-07)
STATIC_FOLDER = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(STATIC_FOLDER, "uploads")
ORIGINAL_FOLDER = os.path.join(STATIC_FOLDER, "originals")
RESULT_FOLDER = os.path.join(STATIC_FOLDER, "results")
DATABASE_PATH = os.path.join(BASE_DIR, "history.db")

for folder in [UPLOAD_FOLDER, ORIGINAL_FOLDER, RESULT_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# 파일 1개 최대 100MB
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

model = YOLO(MODEL_PATH)


# =========================================================
# 2. 모델 및 측정 기준
# =========================================================

DETECTION_THRESHOLD = 0.05      # 후보 수집 기준
MEASUREMENT_THRESHOLD = 0.50    # 승인 기준
AMBIGUITY_MARGIN = 0.10         # 중복 후보 1위와 2위의 최소 차이
IOU_THRESHOLD = 0.50
IMAGE_SIZE = 640

REQUIRED_CLASSES = ["AF", "PF", "SP"]
IMAGE_EXTENSIONS = {"jpg", "jpeg", "png"}
DICOM_EXTENSIONS = {"dcm", "dicom"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | DICOM_EXTENSIONS

MAX_BATCH_FILES = 3
MAX_HISTORY_COUNT = 50


# =========================================================
# 3. SQLite 분석 기록 (기존 DB 자동 마이그레이션 포함)
# =========================================================

def get_db_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_database():
    connection = get_db_connection()

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            patient_id TEXT DEFAULT '미등록',
            patient_name TEXT DEFAULT '미등록환자',
            original_filename TEXT NOT NULL,
            file_hash TEXT,
            input_type TEXT NOT NULL,

            upload_filename TEXT,
            original_image_filename TEXT,
            result_image_filename TEXT,

            measurement_allowed INTEGER NOT NULL,
            hold_reason TEXT,

            distance_px REAL,
            distance_mm REAL,

            row_spacing REAL,
            column_spacing REAL,

            af_confidence REAL,
            pf_confidence REAL,
            sp_confidence REAL,

            af_count INTEGER,
            pf_count INTEGER,
            sp_count INTEGER,

            landmarks_json TEXT,

            model_name TEXT NOT NULL,
            measurement_threshold REAL NOT NULL
        )
        """
    )

    # 기존 history.db 파일이 있을 경우 누락된 컬럼 자동 추가
    existing_cols = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(analyses)").fetchall()
    }
    if "patient_id" not in existing_cols:
        connection.execute("ALTER TABLE analyses ADD COLUMN patient_id TEXT DEFAULT '미등록'")
    if "patient_name" not in existing_cols:
        connection.execute("ALTER TABLE analyses ADD COLUMN patient_name TEXT DEFAULT '미등록환자'")
    if "landmarks_json" not in existing_cols:
        connection.execute("ALTER TABLE analyses ADD COLUMN landmarks_json TEXT")

    connection.commit()
    connection.close()


def save_history_record(data):
    connection = get_db_connection()

    cursor = connection.execute(
        """
        INSERT INTO analyses (
            created_at, patient_id, patient_name,
            original_filename, file_hash, input_type,
            upload_filename, original_image_filename, result_image_filename,
            measurement_allowed, hold_reason,
            distance_px, distance_mm,
            row_spacing, column_spacing,
            af_confidence, pf_confidence, sp_confidence,
            af_count, pf_count, sp_count,
            landmarks_json,
            model_name, measurement_threshold
        )
        VALUES (
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?,
            ?, ?,
            ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?,
            ?, ?
        )
        """,
        (
            data["created_at"],
            data["patient_id"],
            data["patient_name"],
            data["original_filename"],
            data["file_hash"],
            data["input_type"],
            data["upload_filename"],
            data["original_image_filename"],
            data["result_image_filename"],
            int(data["measurement_allowed"]),
            data["hold_reason"],
            data["distance_px"],
            data["distance_mm"],
            data["row_spacing"],
            data["column_spacing"],
            data["af_confidence"],
            data["pf_confidence"],
            data["sp_confidence"],
            data["af_count"],
            data["pf_count"],
            data["sp_count"],
            json.dumps(data.get("landmarks", {}), ensure_ascii=False),
            os.path.basename(MODEL_PATH),
            MEASUREMENT_THRESHOLD,
        ),
    )

    record_id = cursor.lastrowid
    connection.commit()
    connection.close()

    remove_old_history()
    return record_id


def remove_old_history():
    connection = get_db_connection()
    old_records = connection.execute(
        """
        SELECT * FROM analyses
        ORDER BY id DESC
        LIMIT -1 OFFSET ?
        """,
        (MAX_HISTORY_COUNT,),
    ).fetchall()

    for record in old_records:
        delete_record_files(record)
        connection.execute("DELETE FROM analyses WHERE id = ?", (record["id"],))

    connection.commit()
    connection.close()


def delete_record_files(record):
    file_pairs = [
        (UPLOAD_FOLDER, record["upload_filename"]),
        (ORIGINAL_FOLDER, record["original_image_filename"]),
        (RESULT_FOLDER, record["result_image_filename"]),
    ]
    for folder, filename in file_pairs:
        if not filename:
            continue
        filepath = os.path.join(folder, filename)
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except OSError:
                pass


# =========================================================
# 4. 파일 유틸리티 (확장자 없는 TCIA DICOM 지원)
# =========================================================

def get_extension(filename):
    if "." not in filename:
        return ""
    return filename.rsplit(".", 1)[1].lower()


def check_is_dicom_file(filepath, original_filename):
    ext = get_extension(original_filename)
    if ext in DICOM_EXTENSIONS:
        return True
    if ext in IMAGE_EXTENSIONS:
        return False

    # 확장자가 없는 TCIA DICOM 파일 판별
    try:
        with open(filepath, "rb") as f:
            header = f.read(132)
            if len(header) >= 132 and header[128:132] == b"DICM":
                return True
        ds = pydicom.dcmread(filepath, stop_before_pixels=True, force=True)
        return hasattr(ds, "SOPClassUID") or hasattr(ds, "Rows")
    except Exception:
        return False


def calculate_file_hash(filepath):
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as file:
        while True:
            chunk = file.read(1024 * 1024)
            if not chunk:
                break
            sha256.update(chunk)
    return sha256.hexdigest()


# =========================================================
# 5. DICOM 영상 변환
# =========================================================

def load_dicom_image(filepath):
    ds = pydicom.dcmread(filepath, force=True)

    modality = str(getattr(ds, "Modality", "")).upper().strip()
    if modality == "US":
        raise ValueError(
            "초음파(US) DICOM 파일은 정중선 분석이 불가합니다. 뇌 MRI(MR) 축상면(Axial) 파일을 업로드하세요."
        )

    if not hasattr(ds, "PixelData"):
        raise ValueError("DICOM 파일에 영상 픽셀(PixelData)이 없습니다.")

    pixel_array = ds.pixel_array.astype(np.float32)

    if pixel_array.ndim == 3:
        pixel_array = pixel_array[0]

    if pixel_array.ndim != 2:
        raise ValueError("현재는 단일 흑백 DICOM 단면만 지원합니다.")

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    pixel_array = pixel_array * slope + intercept

    photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    if photometric == "MONOCHROME1":
        pixel_array = pixel_array.max() - pixel_array

    finite_values = pixel_array[np.isfinite(pixel_array)]
    if finite_values.size == 0:
        raise ValueError("유효한 DICOM 픽셀값이 없습니다.")

    lower = float(np.percentile(finite_values, 1))
    upper = float(np.percentile(finite_values, 99.5))

    if upper <= lower:
        lower = float(finite_values.min())
        upper = float(finite_values.max())

    clipped = np.clip(pixel_array, lower, upper)
    if upper > lower:
        normalized = (clipped - lower) / (upper - lower) * 255.0
    else:
        normalized = np.zeros_like(clipped)

    image_8bit = normalized.astype(np.uint8)
    image_bgr = cv2.cvtColor(image_8bit, cv2.COLOR_GRAY2BGR)

    pixel_spacing = getattr(ds, "PixelSpacing", None)
    row_spacing = None
    column_spacing = None

    if pixel_spacing is not None and len(pixel_spacing) >= 2:
        row_spacing = float(pixel_spacing[0])
        column_spacing = float(pixel_spacing[1])
        if row_spacing <= 0 or column_spacing <= 0:
            row_spacing = None
            column_spacing = None

    return image_bgr, row_spacing, column_spacing


# =========================================================
# 6. 거리 계산
# =========================================================

def pixel_point_to_mm(point, row_spacing, column_spacing):
    x_pixel, y_pixel = point
    return (float(x_pixel) * float(column_spacing), float(y_pixel) * float(row_spacing))


def calculate_distance(af, pf, sp):
    x1, y1 = af
    x2, y2 = pf
    x0, y0 = sp

    numerator = abs((x2 - x1) * (y1 - y0) - (x1 - x0) * (y2 - y1))
    denominator = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    if denominator == 0:
        return None
    return round(numerator / denominator, 2)


def get_perpendicular_pt(af, pf, sp):
    x1, y1 = af
    x2, y2 = pf
    x0, y0 = sp

    dx = x2 - x1
    dy = y2 - y1
    denominator = dx ** 2 + dy ** 2
    if denominator == 0:
        return None

    t = ((x0 - x1) * dx + (y0 - y1) * dy) / denominator
    return (int(round(x1 + t * dx)), int(round(y1 + t * dy)))


# =========================================================
# 7. YOLO 결과 처리
# =========================================================

def collect_detections(result):
    detections = {"AF": [], "PF": [], "SP": []}
    boxes = result.boxes
    if boxes is None:
        return detections

    for box in boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = str(model.names[class_id]).upper().strip()

        if class_name not in REQUIRED_CLASSES:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        center = (int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2)))

        detections[class_name].append(
            {
                "confidence": confidence,
                "box": (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
                "center": center,
            }
        )

    for class_name in REQUIRED_CLASSES:
        detections[class_name].sort(key=lambda item: item["confidence"], reverse=True)

    return detections


def select_best_detections(detections):
    selected = {}
    for class_name in REQUIRED_CLASSES:
        candidates = detections.get(class_name, [])
        if candidates:
            selected[class_name] = candidates[0]
    return selected


def evaluate_measurement(detections, selected):
    reasons = []

    missing = [name for name in REQUIRED_CLASSES if name not in selected]
    if missing:
        reasons.append("미검출 랜드마크: " + ", ".join(missing))

    low_confidence = []
    for name in REQUIRED_CLASSES:
        if name not in selected:
            continue
        confidence = selected[name]["confidence"]
        if confidence < MEASUREMENT_THRESHOLD:
            low_confidence.append(f"{name} {confidence * 100:.1f}%")

    if low_confidence:
        reasons.append(
            f"승인 기준 {MEASUREMENT_THRESHOLD * 100:.0f}% 미달: " + ", ".join(low_confidence)
        )

    ambiguous = []
    for name in REQUIRED_CLASSES:
        candidates = detections.get(name, [])
        if len(candidates) < 2:
            continue
        first = candidates[0]["confidence"]
        second = candidates[1]["confidence"]
        if second >= MEASUREMENT_THRESHOLD and (first - second) < AMBIGUITY_MARGIN:
            ambiguous.append(f"{name} ({first * 100:.1f}% / {second * 100:.1f}%)")

    if ambiguous:
        reasons.append("중복 후보 위치 모호함: " + ", ".join(ambiguous))

    if "AF" in selected and "PF" in selected:
        af = selected["AF"]["center"]
        pf = selected["PF"]["center"]
        if math.hypot(pf[0] - af[0], pf[1] - af[1]) < 10:
            reasons.append("AF와 PF가 지나치게 가까워 유효한 기준선을 만들 수 없습니다.")

    return len(reasons) == 0, reasons


# =========================================================
# 8. 결과 영상 시각화
# =========================================================

def draw_results(image, selected, measurement_allowed, distance_px=None, distance_mm=None):
    colors = {
        "AF": (255, 120, 0),
        "PF": (255, 200, 0),
        "SP": (180, 60, 180),
    }

    for name, detection in selected.items():
        x1, y1, x2, y2 = detection["box"]
        center = detection["center"]
        confidence = detection["confidence"]
        color = colors[name]

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.circle(image, center, 4, color, -1)
        cv2.putText(
            image,
            f"{name} {confidence:.2f}",
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    if measurement_allowed:
        af = selected["AF"]["center"]
        pf = selected["PF"]["center"]
        sp = selected["SP"]["center"]
        perpendicular = get_perpendicular_pt(af, pf, sp)

        if perpendicular is not None:
            cv2.line(image, af, pf, (0, 255, 0), 2)
            cv2.line(image, sp, perpendicular, (0, 0, 255), 2)

            if distance_mm is not None:
                label = f"{distance_mm:.2f} mm ({distance_px:.2f} px)"
            else:
                label = f"{distance_px:.2f} px"

            cv2.putText(
                image,
                label,
                (sp[0] + 8, max(sp[1] - 8, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
    else:
        cv2.putText(
            image,
            "MEASUREMENT HELD",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return image


# =========================================================
# 9. 이미지 1건 분석
# =========================================================

def analyze_uploaded_file(uploaded_file, patient_id="미등록", patient_name="미등록환자",
                          row_spacing_hint=None, column_spacing_hint=None):
    original_name = uploaded_file.filename
    if not original_name:
        raise ValueError("파일명이 없습니다.")

    ext = get_extension(original_name)
    file_uuid = uuid.uuid4().hex
    temp_filename = f"{file_uuid}.{ext}" if ext else f"{file_uuid}.tmp"
    upload_path = os.path.join(UPLOAD_FOLDER, temp_filename)
    uploaded_file.save(upload_path)

    try:
        dicom_input = check_is_dicom_file(upload_path, original_name)
        if not dicom_input and ext not in IMAGE_EXTENSIONS:
            raise ValueError("JPG, JPEG, PNG 또는 DICOM 파일만 지원합니다.")

        # 확장자 없는 DICOM인 경우 .dcm으로 정리
        if dicom_input and not ext:
            upload_filename = f"{file_uuid}.dcm"
            new_upload_path = os.path.join(UPLOAD_FOLDER, upload_filename)
            os.replace(upload_path, new_upload_path)
            upload_path = new_upload_path
        else:
            upload_filename = temp_filename

        file_hash = calculate_file_hash(upload_path)
        row_spacing = None
        column_spacing = None

        if dicom_input:
            analysis_image, row_spacing, column_spacing = load_dicom_image(upload_path)
            input_type = "DICOM"
        else:
            analysis_image = cv2.imread(upload_path)
            if analysis_image is None:
                raise ValueError("이미지 파일을 읽을 수 없습니다.")
            input_type = ext.upper()

            # 재측정: 원본 DICOM의 픽셀 간격이 함께 전달되면 mm 계산에 사용
            if row_spacing_hint and column_spacing_hint:
                row_spacing = row_spacing_hint
                column_spacing = column_spacing_hint

        original_image_filename = f"{file_uuid}_original.jpg"
        original_image_path = os.path.join(ORIGINAL_FOLDER, original_image_filename)
        cv2.imwrite(original_image_path, analysis_image)

        results = model.predict(
            source=analysis_image,
            imgsz=IMAGE_SIZE,
            conf=DETECTION_THRESHOLD,
            iou=IOU_THRESHOLD,
            save=False,
            verbose=False,
        )

        detections = collect_detections(results[0])
        selected = select_best_detections(detections)
        measurement_allowed, hold_reasons = evaluate_measurement(detections, selected)

        distance_px = None
        distance_mm = None
        landmarks_coords = {
            name: list(selected[name]["center"]) for name in selected
        }

        if measurement_allowed:
            af = selected["AF"]["center"]
            pf = selected["PF"]["center"]
            sp = selected["SP"]["center"]
            perp = get_perpendicular_pt(af, pf, sp)
            if perp is not None:
                landmarks_coords["PERP"] = list(perp)

            distance_px = calculate_distance(af, pf, sp)
            if distance_px is None:
                measurement_allowed = False
                hold_reasons.append("유효한 AF-PF 기준선을 생성할 수 없습니다.")
            elif row_spacing is not None and column_spacing is not None:
                af_mm = pixel_point_to_mm(af, row_spacing, column_spacing)
                pf_mm = pixel_point_to_mm(pf, row_spacing, column_spacing)
                sp_mm = pixel_point_to_mm(sp, row_spacing, column_spacing)
                distance_mm = calculate_distance(af_mm, pf_mm, sp_mm)

        result_image = draw_results(
            image=analysis_image.copy(),
            selected=selected,
            measurement_allowed=measurement_allowed,
            distance_px=distance_px,
            distance_mm=distance_mm,
        )

        result_image_filename = f"{file_uuid}_result.jpg"
        result_image_path = os.path.join(RESULT_FOLDER, result_image_filename)
        cv2.imwrite(result_image_path, result_image)

        confidence_values = {}
        candidate_counts = {}
        for name in REQUIRED_CLASSES:
            if name in selected:
                confidence_values[name] = round(selected[name]["confidence"] * 100, 2)
            else:
                confidence_values[name] = None
            candidate_counts[name] = len(detections.get(name, []))

        hold_reason = " / ".join(hold_reasons) if hold_reasons else None

        history_data = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "patient_id": patient_id or "미등록",
            "patient_name": patient_name or "미등록환자",
            "original_filename": original_name,
            "file_hash": file_hash,
            "input_type": input_type,
            "upload_filename": upload_filename,
            "original_image_filename": original_image_filename,
            "result_image_filename": result_image_filename,
            "measurement_allowed": measurement_allowed,
            "hold_reason": hold_reason,
            "distance_px": distance_px,
            "distance_mm": distance_mm,
            "row_spacing": row_spacing,
            "column_spacing": column_spacing,
            "af_confidence": confidence_values["AF"],
            "pf_confidence": confidence_values["PF"],
            "sp_confidence": confidence_values["SP"],
            "af_count": candidate_counts["AF"],
            "pf_count": candidate_counts["PF"],
            "sp_count": candidate_counts["SP"],
            "landmarks": landmarks_coords,
        }

        record_id = save_history_record(history_data)

        return {
            "id": record_id,
            "created_at": history_data["created_at"],
            "patient_id": history_data["patient_id"],
            "patient_name": history_data["patient_name"],
            "original_filename": original_name,
            "input_type": input_type,
            "original_image_url": url_for("static", filename="originals/" + original_image_filename),
            "result_image_url": url_for("static", filename="results/" + result_image_filename),
            "measurement_allowed": measurement_allowed,
            "status": "자동 측정 완료" if measurement_allowed else "자동 측정 보류",
            "hold_reason": hold_reason,
            "distance_px": distance_px,
            "distance_mm": distance_mm,
            "row_spacing": row_spacing,
            "column_spacing": column_spacing,
            "dicom_input": dicom_input,
            "dicom_metadata_available": row_spacing is not None and column_spacing is not None,
            "confidences": confidence_values,
            "candidate_counts": candidate_counts,
            "landmarks": landmarks_coords,
            "measurement_threshold": MEASUREMENT_THRESHOLD * 100,
            "duplicate_file": existing_hash_count(file_hash) > 1,
        }
    except Exception:
        if os.path.exists(upload_path):
            try:
                os.remove(upload_path)
            except OSError:
                pass
        raise


def existing_hash_count(file_hash):
    connection = get_db_connection()
    result = connection.execute(
        "SELECT COUNT(*) AS count FROM analyses WHERE file_hash = ?",
        (file_hash,),
    ).fetchone()
    connection.close()
    return int(result["count"])


# =========================================================
# 10. 기록 JSON 변환
# =========================================================

def record_to_json(record):
    try:
        landmarks = json.loads(record["landmarks_json"]) if record["landmarks_json"] else {}
    except Exception:
        landmarks = {}

    dist_mm = record["distance_mm"]

    return {
        "id": record["id"],
        "created_at": record["created_at"],
        "patient_id": record["patient_id"] or "미등록",
        "patient_name": record["patient_name"] or "미등록환자",
        "original_filename": record["original_filename"],
        "input_type": record["input_type"],
        "original_image_url": url_for("static", filename="originals/" + record["original_image_filename"]),
        "result_image_url": url_for("static", filename="results/" + record["result_image_filename"]),
        "measurement_allowed": bool(record["measurement_allowed"]),
        "status": "자동 측정 완료" if record["measurement_allowed"] else "자동 측정 보류",
        "hold_reason": record["hold_reason"],
        "distance_px": record["distance_px"],
        "distance_mm": dist_mm,
        "row_spacing": record["row_spacing"],
        "column_spacing": record["column_spacing"],
        "dicom_input": record["input_type"] == "DICOM",
        "dicom_metadata_available": record["row_spacing"] is not None and record["column_spacing"] is not None,
        "confidences": {
            "AF": record["af_confidence"],
            "PF": record["pf_confidence"],
            "SP": record["sp_confidence"],
        },
        "candidate_counts": {
            "AF": record["af_count"],
            "PF": record["pf_count"],
            "SP": record["sp_count"],
        },
        "landmarks": landmarks,
        "measurement_threshold": record["measurement_threshold"] * 100,
    }


# =========================================================
# 11. 웹 라우트
# =========================================================

@app.route("/")
def index():
    return render_template("index.html", model_name=os.path.basename(MODEL_PATH))   # 화면 모델 표시 (DF-05)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    uploaded_file = request.files.get("file")
    if not uploaded_file:
        return jsonify({"success": False, "error": "업로드된 파일이 없습니다."}), 400

    patient_id = request.form.get("patient_id", "미등록").strip() or "미등록"
    patient_name = request.form.get("patient_name", "미등록환자").strip() or "미등록환자"

    # 재측정 요청일 때만 전달되는 이전 픽셀 간격 (0 이하이거나 숫자가 아니면 무시)
    try:
        row_hint = float(request.form.get("row_spacing") or 0)
        column_hint = float(request.form.get("column_spacing") or 0)
    except ValueError:
        row_hint = column_hint = 0.0
    if row_hint <= 0 or column_hint <= 0:
        row_hint = column_hint = None

    try:
        result = analyze_uploaded_file(
            uploaded_file,
            patient_id=patient_id,
            patient_name=patient_name,
            row_spacing_hint=row_hint,
            column_spacing_hint=column_hint,
        )
        return jsonify({"success": True, "result": result})
    except Exception as error:
        return jsonify({"success": False, "error": str(error)}), 400


@app.route("/api/history", methods=["GET"])
def api_history():
    connection = get_db_connection()
    records = connection.execute(
        "SELECT * FROM analyses ORDER BY id DESC LIMIT ?",
        (MAX_HISTORY_COUNT,),
    ).fetchall()
    connection.close()

    return jsonify(
        {
            "success": True,
            "records": [record_to_json(record) for record in records],
        }
    )


@app.route("/api/history/<int:record_id>", methods=["GET"])
def api_history_detail(record_id):
    connection = get_db_connection()
    record = connection.execute("SELECT * FROM analyses WHERE id = ?", (record_id,)).fetchone()
    connection.close()

    if record is None:
        return jsonify({"success": False, "error": "기록을 찾을 수 없습니다."}), 404

    return jsonify({"success": True, "result": record_to_json(record)})


@app.route("/api/history/<int:record_id>/update", methods=["POST"])
def api_update_history(record_id):
    data = request.get_json(silent=True) or {}
    new_name = str(data.get("patient_name", "")).strip()
    if not new_name:
        return jsonify({"success": False, "error": "환자 이름을 입력해주세요."}), 400

    connection = get_db_connection()
    cursor = connection.execute(
        "UPDATE analyses SET patient_name = ? WHERE id = ?",
        (new_name, record_id),
    )
    connection.commit()
    connection.close()

    # 없는 기록 번호면 수정된 행이 없으므로 404로 알린다 (DF-01)
    if cursor.rowcount == 0:
        return jsonify({"success": False, "error": "기록을 찾을 수 없습니다."}), 404
    return jsonify({"success": True})


@app.route("/api/history/<int:record_id>/delete", methods=["POST"])
def api_delete_history(record_id):
    connection = get_db_connection()
    record = connection.execute("SELECT * FROM analyses WHERE id = ?", (record_id,)).fetchone()

    if record is None:
        connection.close()
        return jsonify({"success": False, "error": "기록을 찾을 수 없습니다."}), 404

    delete_record_files(record)
    connection.execute("DELETE FROM analyses WHERE id = ?", (record_id,))
    connection.commit()
    connection.close()

    return jsonify({"success": True})


@app.route("/api/history/clear", methods=["POST"])
def api_clear_history():
    connection = get_db_connection()
    records = connection.execute("SELECT * FROM analyses").fetchall()
    for record in records:
        delete_record_files(record)

    connection.execute("DELETE FROM analyses")
    connection.commit()
    connection.close()

    return jsonify({"success": True})


# =========================================================
# 12. 실행
# =========================================================

init_database()

if __name__ == "__main__":
    print("=" * 60)
    print("MediByte MRI 분석 시스템")
    print("모델:", MODEL_PATH)
    print("측정 승인 기준:", MEASUREMENT_THRESHOLD)
    print("최대 동시 선택:", MAX_BATCH_FILES)
    print("=" * 60)

    app.run(debug=False, host="127.0.0.1", port=5000)