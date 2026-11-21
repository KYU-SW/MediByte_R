from ultralytics import YOLO

from pathlib import Path
from collections import defaultdict

import cv2
import yaml
import math
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import font_manager

# Windows 기본 한글 폰트
matplotlib.rcParams["font.family"] = "Malgun Gothic"

# 음수 기호 깨짐 방지
matplotlib.rcParams["axes.unicode_minus"] = False


# =========================================================
# 1. 사용자 설정
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

# 비교할 모델
MODEL_PATHS = {
    "best": BASE_DIR / "best.pt",
    "best_2": BASE_DIR / "best_2.pt",
}

# YOLO 객체검출 데이터셋 경로
DATASET_DIR = BASE_DIR / "dataset"

# 검증 이미지와 라벨 경로
VAL_IMAGE_DIR = DATASET_DIR / "images" / "val"
VAL_LABEL_DIR = DATASET_DIR / "labels" / "val"

# 결과 저장 폴더
OUTPUT_DIR = BASE_DIR / "validation_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# YOLO가 후보를 반환할 최소 confidence
# 측정 승인 기준과는 별개의 값
DETECTION_THRESHOLD = 0.05

# 비교할 자동 측정 승인 임계값
MEASUREMENT_THRESHOLDS = [
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
]

# 같은 클래스 1위와 2위 후보의 confidence 차이가
# 이 값보다 작고 2위도 측정 기준 이상이면 모호하다고 판단
AMBIGUITY_MARGIN = 0.10

# YOLO 추론 이미지 크기
IMAGE_SIZE = 640

# YOLO NMS IoU 기준
IOU_THRESHOLD = 0.50

# 클래스 정의
CLASS_NAMES = {
    0: "AF",
    1: "PF",
    2: "SP",
}

REQUIRED_CLASSES = ["AF", "PF", "SP"]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# =========================================================
# 2. 경로와 입력 데이터 검사
# =========================================================

def validate_paths():
    errors = []

    for model_name, model_path in MODEL_PATHS.items():
        if not model_path.exists():
            errors.append(
                f"{model_name} 모델 파일이 없습니다: {model_path}"
            )

    if not VAL_IMAGE_DIR.exists():
        errors.append(
            f"Valid 이미지 폴더가 없습니다: {VAL_IMAGE_DIR}"
        )

    if not VAL_LABEL_DIR.exists():
        errors.append(
            f"Valid 라벨 폴더가 없습니다: {VAL_LABEL_DIR}"
        )

    if errors:
        print("\n[경로 오류]")
        for error in errors:
            print("-", error)

        raise FileNotFoundError(
            "위 경로를 수정한 뒤 다시 실행하세요."
        )


def get_image_paths():
    image_paths = sorted(
        path
        for path in VAL_IMAGE_DIR.rglob("*")
        if path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise FileNotFoundError(
            f"Valid 이미지가 없습니다: {VAL_IMAGE_DIR}"
        )

    return image_paths


# =========================================================
# 3. 기하학 계산
# =========================================================

def point_distance(point_a, point_b):
    return math.hypot(
        point_a[0] - point_b[0],
        point_a[1] - point_b[1],
    )


def calculate_midline_distance(af, pf, sp):
    """
    AF-PF 직선과 SP 사이의 최단 수직거리 계산.
    입력과 출력 단위는 pixel.
    """

    x1, y1 = af
    x2, y2 = pf
    x0, y0 = sp

    numerator = abs(
        (x2 - x1) * (y1 - y0)
        - (x1 - x0) * (y2 - y1)
    )

    denominator = math.sqrt(
        (x2 - x1) ** 2
        + (y2 - y1) ** 2
    )

    if denominator == 0:
        return None

    return numerator / denominator


# =========================================================
# 4. YOLO 정답 라벨 읽기
# =========================================================

def load_ground_truth(label_path, image_width, image_height):
    """
    YOLO 객체검출 TXT 형식:
    class_id x_center y_center width height

    반환:
    {
        "AF": {"center": (x, y), "box": (...)},
        "PF": ...,
        "SP": ...
    }
    """

    ground_truth = {}

    if not label_path.exists():
        return ground_truth

    with open(label_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    for line in lines:
        values = line.strip().split()

        if len(values) < 5:
            continue

        class_id = int(float(values[0]))

        if class_id not in CLASS_NAMES:
            continue

        class_name = CLASS_NAMES[class_id]

        x_center_norm = float(values[1])
        y_center_norm = float(values[2])
        width_norm = float(values[3])
        height_norm = float(values[4])

        x_center = x_center_norm * image_width
        y_center = y_center_norm * image_height
        box_width = width_norm * image_width
        box_height = height_norm * image_height

        x1 = x_center - box_width / 2
        y1 = y_center - box_height / 2
        x2 = x_center + box_width / 2
        y2 = y_center + box_height / 2

        ground_truth[class_name] = {
            "center": (x_center, y_center),
            "box": (x1, y1, x2, y2),
        }

    return ground_truth


# =========================================================
# 5. YOLO 예측 후보 수집
# =========================================================

def collect_predictions(result, model_names):
    """
    클래스별 모든 검출 결과를 confidence 내림차순으로 저장.
    """

    predictions = {
        "AF": [],
        "PF": [],
        "SP": [],
    }

    boxes = result.boxes

    if boxes is None:
        return predictions

    for box in boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = model_names[class_id]

        if class_name not in REQUIRED_CLASSES:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        predictions[class_name].append({
            "confidence": confidence,
            "center": (center_x, center_y),
            "box": (x1, y1, x2, y2),
        })

    for class_name in REQUIRED_CLASSES:
        predictions[class_name].sort(
            key=lambda item: item["confidence"],
            reverse=True,
        )

    return predictions


def select_best_predictions(predictions):
    """
    클래스별 confidence 최고 후보 한 개 선택.
    """

    selected = {}

    for class_name in REQUIRED_CLASSES:
        candidates = predictions.get(class_name, [])

        if candidates:
            selected[class_name] = candidates[0]

    return selected


# =========================================================
# 6. 임계값별 측정 승인 판단
# =========================================================

def evaluate_measurement(
    predictions,
    selected,
    measurement_threshold,
):
    reasons = []

    # 필수 랜드마크 미검출
    missing_classes = [
        class_name
        for class_name in REQUIRED_CLASSES
        if class_name not in selected
    ]

    if missing_classes:
        reasons.append(
            "missing:"
            + ",".join(missing_classes)
        )

    # 측정 승인 신뢰도 미달
    low_confidence_classes = []

    for class_name in REQUIRED_CLASSES:
        if class_name not in selected:
            continue

        confidence = selected[class_name]["confidence"]

        if confidence < measurement_threshold:
            low_confidence_classes.append(
                f"{class_name}:{confidence:.4f}"
            )

    if low_confidence_classes:
        reasons.append(
            "low_conf:"
            + ",".join(low_confidence_classes)
        )

    # 동일 클래스 후보 모호성 검사
    ambiguous_classes = []

    for class_name in REQUIRED_CLASSES:
        candidates = predictions.get(class_name, [])

        if len(candidates) < 2:
            continue

        first_confidence = candidates[0]["confidence"]
        second_confidence = candidates[1]["confidence"]

        # 2위 후보도 측정 승인 기준 이상일 때만
        # 실제 모호한 후보로 처리
        if second_confidence >= measurement_threshold:
            margin = (
                first_confidence
                - second_confidence
            )

            if margin < AMBIGUITY_MARGIN:
                ambiguous_classes.append(
                    f"{class_name}:"
                    f"{first_confidence:.4f}/"
                    f"{second_confidence:.4f}"
                )

    if ambiguous_classes:
        reasons.append(
            "ambiguous:"
            + ",".join(ambiguous_classes)
        )

    # AF와 PF가 너무 가까워 기준선이 퇴화한 경우
    if "AF" in selected and "PF" in selected:
        af = selected["AF"]["center"]
        pf = selected["PF"]["center"]

        af_pf_distance = point_distance(af, pf)

        if af_pf_distance < 10:
            reasons.append(
                f"invalid_af_pf:{af_pf_distance:.4f}"
            )

    allowed = len(reasons) == 0

    return allowed, reasons


# =========================================================
# 7. 한 모델 전체 추론
# =========================================================

def run_model_inference(
    model_name,
    model_path,
    image_paths,
):
    print()
    print("=" * 70)
    print(f"[모델 평가 시작] {model_name}")
    print(f"모델 경로: {model_path}")
    print(f"Valid 이미지 수: {len(image_paths)}")
    print("=" * 70)

    model = YOLO(str(model_path))

    raw_records = []

    start_time = time.time()

    for index, image_path in enumerate(
        image_paths,
        start=1,
    ):
        image = cv2.imread(str(image_path))

        if image is None:
            print(
                f"[경고] 이미지를 읽을 수 없음: "
                f"{image_path}"
            )
            continue

        image_height, image_width = image.shape[:2]

        label_path = (
            VAL_LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        ground_truth = load_ground_truth(
            label_path=label_path,
            image_width=image_width,
            image_height=image_height,
        )

        # 정답 세 점이 모두 있는지 확인
        gt_complete = all(
            class_name in ground_truth
            for class_name in REQUIRED_CLASSES
        )

        gt_distance = None

        if gt_complete:
            gt_distance = calculate_midline_distance(
                ground_truth["AF"]["center"],
                ground_truth["PF"]["center"],
                ground_truth["SP"]["center"],
            )

        prediction_start = time.time()

        results = model.predict(
            source=str(image_path),
            conf=DETECTION_THRESHOLD,
            iou=IOU_THRESHOLD,
            imgsz=IMAGE_SIZE,
            save=False,
            verbose=False,
        )

        inference_time_ms = (
            time.time() - prediction_start
        ) * 1000

        result = results[0]

        predictions = collect_predictions(
            result=result,
            model_names=model.names,
        )

        selected = select_best_predictions(
            predictions
        )

        predicted_distance = None

        if all(
            class_name in selected
            for class_name in REQUIRED_CLASSES
        ):
            predicted_distance = (
                calculate_midline_distance(
                    selected["AF"]["center"],
                    selected["PF"]["center"],
                    selected["SP"]["center"],
                )
            )

        record = {
            "model": model_name,
            "filename": image_path.name,
            "image_width": image_width,
            "image_height": image_height,

            "gt_complete": gt_complete,
            "gt_distance_px": gt_distance,

            "pred_distance_px": predicted_distance,

            "af_count": len(predictions["AF"]),
            "pf_count": len(predictions["PF"]),
            "sp_count": len(predictions["SP"]),

            "af_confidence": (
                selected["AF"]["confidence"]
                if "AF" in selected
                else np.nan
            ),

            "pf_confidence": (
                selected["PF"]["confidence"]
                if "PF" in selected
                else np.nan
            ),

            "sp_confidence": (
                selected["SP"]["confidence"]
                if "SP" in selected
                else np.nan
            ),

            "inference_time_ms": inference_time_ms,

            # 다음 단계에서 임계값별 평가에 사용
            "_predictions": predictions,
            "_selected": selected,
            "_ground_truth": ground_truth,
        }

        # 랜드마크 좌표 기록
        for class_name in REQUIRED_CLASSES:
            lower_name = class_name.lower()

            if class_name in ground_truth:
                gt_center = (
                    ground_truth[class_name]["center"]
                )

                record[f"gt_{lower_name}_x"] = (
                    gt_center[0]
                )

                record[f"gt_{lower_name}_y"] = (
                    gt_center[1]
                )

            else:
                record[f"gt_{lower_name}_x"] = np.nan
                record[f"gt_{lower_name}_y"] = np.nan

            if class_name in selected:
                pred_center = (
                    selected[class_name]["center"]
                )

                record[f"pred_{lower_name}_x"] = (
                    pred_center[0]
                )

                record[f"pred_{lower_name}_y"] = (
                    pred_center[1]
                )

            else:
                record[f"pred_{lower_name}_x"] = np.nan
                record[f"pred_{lower_name}_y"] = np.nan

        # 좌표 오차
        for class_name in REQUIRED_CLASSES:
            lower_name = class_name.lower()

            if (
                class_name in ground_truth
                and class_name in selected
            ):
                coordinate_error = point_distance(
                    ground_truth[class_name]["center"],
                    selected[class_name]["center"],
                )

                record[
                    f"{lower_name}_coordinate_error_px"
                ] = coordinate_error

            else:
                record[
                    f"{lower_name}_coordinate_error_px"
                ] = np.nan

        if (
            gt_distance is not None
            and predicted_distance is not None
        ):
            record["absolute_distance_error_px"] = abs(
                gt_distance
                - predicted_distance
            )

        else:
            record["absolute_distance_error_px"] = (
                np.nan
            )

        raw_records.append(record)

        if index % 10 == 0 or index == len(image_paths):
            print(
                f"[{index}/{len(image_paths)}] "
                f"{image_path.name}"
            )

    elapsed_seconds = time.time() - start_time

    print(
        f"[완료] {model_name}: "
        f"{elapsed_seconds:.1f}초"
    )

    return raw_records


# =========================================================
# 8. 임계값별 성능 계산
# =========================================================

def analyze_thresholds(
    model_name,
    raw_records,
):
    threshold_rows = []
    per_image_rows = []

    total_images = len(raw_records)

    for threshold in MEASUREMENT_THRESHOLDS:
        allowed_errors = []
        completed_count = 0
        held_count = 0
        large_error_2px_count = 0
        large_error_5px_count = 0

        for record in raw_records:
            predictions = record["_predictions"]
            selected = record["_selected"]

            allowed, reasons = evaluate_measurement(
                predictions=predictions,
                selected=selected,
                measurement_threshold=threshold,
            )

            gt_distance = record["gt_distance_px"]
            pred_distance = record["pred_distance_px"]

            absolute_error = np.nan

            if (
                allowed
                and gt_distance is not None
                and pred_distance is not None
            ):
                absolute_error = abs(
                    gt_distance
                    - pred_distance
                )

                allowed_errors.append(absolute_error)
                completed_count += 1

                if absolute_error > 2:
                    large_error_2px_count += 1

                if absolute_error > 5:
                    large_error_5px_count += 1

            else:
                allowed = False
                held_count += 1

            per_image_rows.append({
                "model": model_name,
                "threshold": threshold,
                "filename": record["filename"],

                "af_confidence": (
                    record["af_confidence"]
                ),

                "pf_confidence": (
                    record["pf_confidence"]
                ),

                "sp_confidence": (
                    record["sp_confidence"]
                ),

                "af_count": record["af_count"],
                "pf_count": record["pf_count"],
                "sp_count": record["sp_count"],

                "gt_distance_px": gt_distance,
                "pred_distance_px": pred_distance,

                "absolute_error_px": absolute_error,

                "measurement_allowed": allowed,
                "hold_reason": " / ".join(reasons),
            })

        coverage = (
            completed_count / total_images
            if total_images
            else 0
        )

        hold_rate = (
            held_count / total_images
            if total_images
            else 0
        )

        if allowed_errors:
            mae = float(
                np.mean(allowed_errors)
            )

            rmse = float(
                np.sqrt(
                    np.mean(
                        np.square(allowed_errors)
                    )
                )
            )

            large_error_2px_rate = (
                large_error_2px_count
                / completed_count
            )

            large_error_5px_rate = (
                large_error_5px_count
                / completed_count
            )

        else:
            mae = np.nan
            rmse = np.nan
            large_error_2px_rate = np.nan
            large_error_5px_rate = np.nan

        threshold_rows.append({
            "model": model_name,
            "threshold": threshold,
            "total_images": total_images,
            "completed_count": completed_count,
            "held_count": held_count,
            "coverage": coverage,
            "hold_rate": hold_rate,
            "distance_mae_px": mae,
            "distance_rmse_px": rmse,

            "large_error_over_2px_rate":
                large_error_2px_rate,

            "large_error_over_5px_rate":
                large_error_5px_rate,
        })

    return threshold_rows, per_image_rows


# =========================================================
# 9. 모델 기본 성능 요약
# =========================================================

def summarize_model(model_name, raw_records):
    dataframe = pd.DataFrame([
        {
            key: value
            for key, value in record.items()
            if not key.startswith("_")
        }
        for record in raw_records
    ])

    total_images = len(dataframe)

    summary = {
        "model": model_name,
        "total_images": total_images,

        "af_detection_rate": (
            (dataframe["af_count"] > 0).mean()
        ),

        "pf_detection_rate": (
            (dataframe["pf_count"] > 0).mean()
        ),

        "sp_detection_rate": (
            (dataframe["sp_count"] > 0).mean()
        ),

        "all_landmarks_detected_rate": (
            (
                (dataframe["af_count"] > 0)
                & (dataframe["pf_count"] > 0)
                & (dataframe["sp_count"] > 0)
            ).mean()
        ),

        "af_duplicate_rate": (
            (dataframe["af_count"] > 1).mean()
        ),

        "pf_duplicate_rate": (
            (dataframe["pf_count"] > 1).mean()
        ),

        "sp_duplicate_rate": (
            (dataframe["sp_count"] > 1).mean()
        ),

        "af_mean_coordinate_error_px": (
            dataframe[
                "af_coordinate_error_px"
            ].mean()
        ),

        "pf_mean_coordinate_error_px": (
            dataframe[
                "pf_coordinate_error_px"
            ].mean()
        ),

        "sp_mean_coordinate_error_px": (
            dataframe[
                "sp_coordinate_error_px"
            ].mean()
        ),

        "raw_distance_mae_px": (
            dataframe[
                "absolute_distance_error_px"
            ].mean()
        ),

        "average_inference_time_ms": (
            dataframe["inference_time_ms"].mean()
        ),
    }

    return dataframe, summary


# =========================================================
# 10. 보류율-오차 그래프
# =========================================================

def create_plots(threshold_dataframe):
    for model_name in threshold_dataframe["model"].unique():
        model_data = threshold_dataframe[
            threshold_dataframe["model"]
            == model_name
        ].sort_values("threshold")

        # 보류율-오차 그래프
        plt.figure(figsize=(8, 6))

        plt.plot(
            model_data["hold_rate"] * 100,
            model_data["distance_mae_px"],
            marker="o",
        )

        for _, row in model_data.iterrows():
            plt.annotate(
                f"{row['threshold']:.1f}",
                (
                    row["hold_rate"] * 100,
                    row["distance_mae_px"],
                ),
                xytext=(5, 5),
                textcoords="offset points",
            )

        plt.xlabel("자동 측정 보류율 (%)")
        plt.ylabel("승인 사례 거리 MAE (pixel)")
        plt.title(
            f"{model_name} 보류율-오차 곡선"
        )
        plt.grid(True)

        output_path = (
            OUTPUT_DIR
            / f"{model_name}_hold_rate_error_curve.png"
        )

        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()

        # Coverage-Risk 그래프
        plt.figure(figsize=(8, 6))

        plt.plot(
            model_data["coverage"] * 100,
            model_data["distance_mae_px"],
            marker="o",
        )

        for _, row in model_data.iterrows():
            plt.annotate(
                f"{row['threshold']:.1f}",
                (
                    row["coverage"] * 100,
                    row["distance_mae_px"],
                ),
                xytext=(5, 5),
                textcoords="offset points",
            )

        plt.xlabel("자동 측정률, Coverage (%)")
        plt.ylabel("승인 사례 거리 MAE (pixel)")
        plt.title(
            f"{model_name} Coverage-Error 곡선"
        )
        plt.grid(True)

        output_path = (
            OUTPUT_DIR
            / f"{model_name}_coverage_error_curve.png"
        )

        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()


# =========================================================
# 11. 권장 임계값 계산
# =========================================================

def recommend_threshold(threshold_dataframe):
    """
    자동 추천은 참고용이다.

    Coverage와 MAE를 0~1로 정규화한 뒤,
    이상점인 Coverage=100%, MAE=0에
    가장 가까운 임계값을 선택한다.
    """

    recommendations = []

    for model_name in threshold_dataframe["model"].unique():
        model_data = threshold_dataframe[
            threshold_dataframe["model"]
            == model_name
        ].dropna(
            subset=["distance_mae_px"]
        ).copy()

        if model_data.empty:
            continue

        coverage_min = model_data["coverage"].min()
        coverage_max = model_data["coverage"].max()

        mae_min = model_data["distance_mae_px"].min()
        mae_max = model_data["distance_mae_px"].max()

        if coverage_max == coverage_min:
            model_data["coverage_normalized"] = 1.0

        else:
            model_data["coverage_normalized"] = (
                model_data["coverage"]
                - coverage_min
            ) / (
                coverage_max
                - coverage_min
            )

        if mae_max == mae_min:
            model_data["mae_normalized"] = 0.0

        else:
            model_data["mae_normalized"] = (
                model_data["distance_mae_px"]
                - mae_min
            ) / (
                mae_max
                - mae_min
            )

        # 이상점:
        # coverage_normalized = 1
        # mae_normalized = 0
        model_data["ideal_distance"] = np.sqrt(
            (
                1
                - model_data["coverage_normalized"]
            ) ** 2
            + model_data["mae_normalized"] ** 2
        )

        best_row = model_data.loc[
            model_data["ideal_distance"].idxmin()
        ]

        recommendations.append({
            "model": model_name,
            "recommended_threshold": float(
                best_row["threshold"]
            ),
            "coverage": float(
                best_row["coverage"]
            ),
            "hold_rate": float(
                best_row["hold_rate"]
            ),
            "distance_mae_px": float(
                best_row["distance_mae_px"]
            ),
            "distance_rmse_px": float(
                best_row["distance_rmse_px"]
            ),
            "selection_method": (
                "Coverage와 MAE 정규화 후 "
                "이상점과 최소거리"
            ),
        })

    return recommendations


# =========================================================
# 12. 메인 실행
# =========================================================

def main():
    validate_paths()

    image_paths = get_image_paths()

    print(f"Valid 이미지 수: {len(image_paths)}")
    print(f"Valid 이미지 폴더: {VAL_IMAGE_DIR}")
    print(f"Valid 라벨 폴더: {VAL_LABEL_DIR}")
    print(f"결과 저장 폴더: {OUTPUT_DIR}")

    all_raw_dataframes = []
    all_summaries = []
    all_threshold_rows = []
    all_per_image_rows = []

    for model_name, model_path in MODEL_PATHS.items():
        raw_records = run_model_inference(
            model_name=model_name,
            model_path=model_path,
            image_paths=image_paths,
        )

        raw_dataframe, summary = summarize_model(
            model_name=model_name,
            raw_records=raw_records,
        )

        raw_dataframe.to_csv(
            OUTPUT_DIR
            / f"{model_name}_valid_raw_results.csv",
            index=False,
            encoding="utf-8-sig",
        )

        all_raw_dataframes.append(raw_dataframe)
        all_summaries.append(summary)

        threshold_rows, per_image_rows = (
            analyze_thresholds(
                model_name=model_name,
                raw_records=raw_records,
            )
        )

        all_threshold_rows.extend(threshold_rows)
        all_per_image_rows.extend(per_image_rows)

    summary_dataframe = pd.DataFrame(
        all_summaries
    )

    threshold_dataframe = pd.DataFrame(
        all_threshold_rows
    )

    per_image_dataframe = pd.DataFrame(
        all_per_image_rows
    )

    summary_dataframe.to_csv(
        OUTPUT_DIR / "model_comparison_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    threshold_dataframe.to_csv(
        OUTPUT_DIR / "threshold_analysis.csv",
        index=False,
        encoding="utf-8-sig",
    )

    per_image_dataframe.to_csv(
        OUTPUT_DIR
        / "threshold_per_image_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    create_plots(threshold_dataframe)

    recommendations = recommend_threshold(
        threshold_dataframe
    )

    with open(
        OUTPUT_DIR / "recommended_thresholds.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            recommendations,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 70)
    print("[모델 비교 요약]")
    print("=" * 70)

    print(
        summary_dataframe.to_string(index=False)
    )

    print()
    print("=" * 70)
    print("[임계값별 분석]")
    print("=" * 70)

    print(
        threshold_dataframe[
            [
                "model",
                "threshold",
                "coverage",
                "hold_rate",
                "distance_mae_px",
                "distance_rmse_px",
            ]
        ].to_string(index=False)
    )

    print()
    print("=" * 70)
    print("[참고용 권장 임계값]")
    print("=" * 70)

    for recommendation in recommendations:
        print(
            f"모델: {recommendation['model']}"
        )

        print(
            "권장 임계값:",
            recommendation[
                "recommended_threshold"
            ],
        )

        print(
            "Coverage:",
            round(
                recommendation["coverage"] * 100,
                2,
            ),
            "%",
        )

        print(
            "보류율:",
            round(
                recommendation["hold_rate"] * 100,
                2,
            ),
            "%",
        )

        print(
            "거리 MAE:",
            round(
                recommendation["distance_mae_px"],
                4,
            ),
            "px",
        )

        print("-" * 40)

    print()
    print("결과 저장 완료:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()