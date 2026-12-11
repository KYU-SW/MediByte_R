"""미드슈어(MidSure) 통합시험 성능 평가 스크립트 (PT-01 ~ PT-04, PT-06, PT-07)

서비스(app.py)와 똑같은 함수(collect_detections, select_best_detections,
evaluate_measurement, calculate_distance)를 그대로 불러 쓰므로, 화면에서 분석할 때와
같은 판정 규칙으로 성능을 잰다. 분석 기록(history.db)에는 아무것도 저장하지 않는다.

사용법 (프로젝트 폴더에서 실행)
  python evaluate_test.py manifest                     # PT-07 데이터 분할 환자 중복 검사 (NFR-08)
  python evaluate_test.py sweep --split val            # PT-02 검증 데이터로 승인 기준값 확인
  python evaluate_test.py split --split test           # PT-01, PT-03 시험 데이터 검출·보류 효과 (px)
  python evaluate_test.py dicom --dicom-dir DIR --labels labels_kim.csv [--labels-b labels_jung.csv]
                                                        # PT-04 DICOM mm 오차 (NFR-07)
  공통 옵션: --model best_4.pt  --threshold 0.50  --out performance_results
"""
import argparse
import csv
import json
import math
import os
import statistics
import time
from pathlib import Path

import cv2

import app as A

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
CLASS_NAMES = {0: "AF", 1: "PF", 2: "SP"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


# =========================================================
# 공통
# =========================================================

def set_model(model_path):
    """--model을 주면 그 가중치로 바꾼다. 기본은 app.py의 MODEL_PATH."""
    if model_path:
        from ultralytics import YOLO
        A.model = YOLO(model_path)
        return os.path.basename(model_path)
    return os.path.basename(A.MODEL_PATH)


def predict(image):
    """서비스와 같은 조건으로 추론하고 후보·선택 결과·추론 시간(ms)을 돌려준다."""
    start = time.perf_counter()
    results = A.model.predict(source=image, imgsz=A.IMAGE_SIZE, conf=A.DETECTION_THRESHOLD,
                              iou=A.IOU_THRESHOLD, save=False, verbose=False)
    elapsed = (time.perf_counter() - start) * 1000
    detections = A.collect_detections(results[0])
    return detections, A.select_best_detections(detections), elapsed


def judge(detections, selected, threshold):
    """승인 기준값을 잠시 바꾸어 서비스와 같은 판정을 한다."""
    saved = A.MEASUREMENT_THRESHOLD
    A.MEASUREMENT_THRESHOLD = threshold
    try:
        return A.evaluate_measurement(detections, selected)
    finally:
        A.MEASUREMENT_THRESHOLD = saved


def load_ground_truth(label_path, width, height):
    """YOLO 라벨(class cx cy w h, 0~1 정규화)에서 기준점 중심 좌표를 읽는다."""
    truth = {}
    if not label_path.exists():
        return truth
    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) < 5 or int(float(values[0])) not in CLASS_NAMES:
            continue
        name = CLASS_NAMES[int(float(values[0]))]
        truth.setdefault(name, (float(values[1]) * width, float(values[2]) * height))
    return truth


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else None


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False, indent=2))


# =========================================================
# 영상 한 장 평가 (px)
# =========================================================

def evaluate_image(image_path, label_path, thresholds):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"영상을 읽을 수 없습니다: {image_path}")
    height, width = image.shape[:2]
    truth = load_ground_truth(label_path, width, height)
    detections, selected, elapsed = predict(image)

    row = {"filename": image_path.name, "width": width, "height": height,
           "gt_complete": all(k in truth for k in CLASS_NAMES.values()),
           "all_detected": all(k in selected for k in CLASS_NAMES.values()),
           "inference_ms": round(elapsed, 1)}
    for name in CLASS_NAMES.values():
        row[f"{name.lower()}_count"] = len(detections.get(name, []))
        row[f"{name.lower()}_conf"] = round(selected[name]["confidence"], 4) if name in selected else None
        if name in selected and name in truth:
            px, py = selected[name]["center"]
            gx, gy = truth[name]
            row[f"{name.lower()}_coord_err_px"] = round(math.hypot(px - gx, py - gy), 3)
        else:
            row[f"{name.lower()}_coord_err_px"] = None

    gt_dist = pred_dist = abs_err = rel_err = None
    if row["gt_complete"]:
        gt_dist = A.calculate_distance(truth["AF"], truth["PF"], truth["SP"])
        baseline = math.hypot(truth["PF"][0] - truth["AF"][0], truth["PF"][1] - truth["AF"][1])
        if row["all_detected"]:
            pred_dist = A.calculate_distance(selected["AF"]["center"], selected["PF"]["center"], selected["SP"]["center"])
            if gt_dist is not None and pred_dist is not None:
                abs_err = round(abs(pred_dist - gt_dist), 3)
                rel_err = round(abs_err / baseline * 100, 4) if baseline > 0 else None   # 기준선 길이 대비 %
    row.update({"gt_distance_px": gt_dist, "pred_distance_px": pred_dist,
                "abs_error_px": abs_err, "rel_error_pct": rel_err})

    for th in thresholds:
        allowed, reasons = judge(detections, selected, th)
        row[f"allowed@{th:.2f}"] = allowed
        if th == thresholds[0]:
            row["hold_reason"] = " / ".join(reasons) if reasons else ""
    return row


def image_pairs(split):
    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split
    if not image_dir.exists():
        raise SystemExit(f"폴더가 없습니다: {image_dir}")
    for image_path in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        yield image_path, label_dir / (image_path.stem + ".txt")


def summarize(rows, threshold):
    key = f"allowed@{threshold:.2f}"
    usable = [r for r in rows if r["gt_complete"]]
    approved = [r for r in usable if r[key]]
    measured = [r for r in usable if r["abs_error_px"] is not None]
    return {
        "threshold": threshold,
        "images": len(rows),
        "all_landmarks_detected_rate": round(sum(r["all_detected"] for r in rows) / len(rows), 4) if rows else None,
        "hold_rate": round(1 - len(approved) / len(usable), 4) if usable else None,
        "mae_px_without_hold": mean([r["abs_error_px"] for r in measured]),
        "mae_px_approved": mean([r["abs_error_px"] for r in approved]),
        "rel_mae_pct_without_hold": mean([r["rel_error_pct"] for r in measured]),
        "rel_mae_pct_approved": mean([r["rel_error_pct"] for r in approved]),
        "coord_err_px": {n: mean([r[f"{n.lower()}_coord_err_px"] for r in rows]) for n in CLASS_NAMES.values()},
        "mean_inference_ms": mean([r["inference_ms"] for r in rows]),
    }


# =========================================================
# 명령별 실행
# =========================================================

def cmd_split(args, out):
    thresholds = [args.threshold] + [t for t in sweep_values() if abs(t - args.threshold) > 1e-9]
    rows = [evaluate_image(img, lbl, thresholds) for img, lbl in image_pairs(args.split)]
    write_csv(out / f"{args.model_name}_{args.split}_raw.csv", rows)
    summary = summarize(rows, args.threshold)
    curve = [summarize(rows, t) for t in sorted(thresholds)]
    summary["hold_effect"] = (summary["mae_px_approved"] is not None and summary["mae_px_without_hold"] is not None
                              and summary["mae_px_approved"] <= summary["mae_px_without_hold"])
    summary["pass_PT01_NFR06"] = summary["all_landmarks_detected_rate"] is not None and summary["all_landmarks_detected_rate"] >= 0.95
    summary["pass_PT03_hold_rate"] = summary["hold_rate"] is not None and summary["hold_rate"] <= 0.20
    write_csv(out / f"{args.model_name}_{args.split}_curve.csv",
              [{k: v for k, v in c.items() if k != "coord_err_px"} for c in curve])
    plot_curve(curve, out / f"{args.model_name}_{args.split}_hold_error_curve.png", args.threshold)
    write_json(out / f"{args.model_name}_{args.split}_summary.json", {"model": args.model_name, "split": args.split, **summary})


def sweep_values():
    return [round(0.30 + 0.05 * i, 2) for i in range(11)]          # 0.30 ~ 0.80


def cmd_sweep(args, out):
    thresholds = sorted(set(sweep_values() + [args.threshold]))
    rows = [evaluate_image(img, lbl, thresholds) for img, lbl in image_pairs(args.split)]
    curve = [summarize(rows, t) for t in thresholds]
    write_csv(out / f"{args.model_name}_{args.split}_sweep.csv",
              [{k: v for k, v in c.items() if k != "coord_err_px"} for c in curve])
    plot_curve(curve, out / f"{args.model_name}_{args.split}_sweep_curve.png", args.threshold)
    ok = [c for c in curve if c["hold_rate"] is not None and c["hold_rate"] <= 0.20 and c["rel_mae_pct_approved"] is not None]
    best = min(ok, key=lambda c: c["rel_mae_pct_approved"]) if ok else None
    current = next(c for c in curve if abs(c["threshold"] - args.threshold) < 1e-9)
    write_json(out / f"{args.model_name}_{args.split}_sweep_summary.json", {
        "model": args.model_name, "split": args.split,
        "current_threshold": current,
        "best_threshold_with_hold_rate_le_20pct": best,
        "pass_PT02": best is not None and current["hold_rate"] is not None and current["hold_rate"] <= 0.20,
        "note": "기준값을 바꾸려면 UC-07 절차(검증 결과 첨부, PM 승인)를 따른다.",
    })


def read_point_labels(path):
    labels = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            labels[r["filename"]] = {k: (float(r[f"{k.lower()}_x"]), float(r[f"{k.lower()}_y"])) for k in CLASS_NAMES.values()}
    return labels


def mm_distance(points, row_sp, col_sp):
    p = {k: A.pixel_point_to_mm(v, row_sp, col_sp) for k, v in points.items()}
    return A.calculate_distance(p["AF"], p["PF"], p["SP"])


def cmd_dicom(args, out):
    labels = read_point_labels(args.labels)
    labels_b = read_point_labels(args.labels_b) if args.labels_b else {}
    rows = []
    for name, truth in sorted(labels.items()):
        image, row_sp, col_sp = A.load_dicom_image(str(Path(args.dicom_dir) / name))
        if row_sp is None:
            print(f"[건너뜀] 픽셀 간격이 없는 DICOM: {name}")
            continue
        detections, selected, elapsed = predict(image)
        allowed, reasons = judge(detections, selected, args.threshold)
        gt_mm = mm_distance(truth, row_sp, col_sp)
        pred_mm = None
        if all(k in selected for k in CLASS_NAMES.values()):
            pred_mm = mm_distance({k: selected[k]["center"] for k in CLASS_NAMES.values()}, row_sp, col_sp)
        rater_gap = None
        if name in labels_b:
            rater_gap = round(abs(mm_distance(labels_b[name], row_sp, col_sp) - gt_mm), 3)
        rows.append({"filename": name, "row_spacing": row_sp, "column_spacing": col_sp,
                     "gt_distance_mm": gt_mm, "pred_distance_mm": pred_mm,
                     "abs_error_mm": round(abs(pred_mm - gt_mm), 3) if pred_mm is not None and gt_mm is not None else None,
                     "allowed": allowed, "hold_reason": " / ".join(reasons), "rater_gap_mm": rater_gap,
                     "inference_ms": round(elapsed, 1)})
    write_csv(out / f"{args.model_name}_dicom_raw.csv", rows)
    approved = [r for r in rows if r["allowed"]]
    hold_rate = round(1 - len(approved) / len(rows), 4) if rows else None
    mae_approved = mean([r["abs_error_mm"] for r in approved])
    write_json(out / f"{args.model_name}_dicom_summary.json", {
        "model": args.model_name, "threshold": args.threshold, "images": len(rows),
        "hold_rate": hold_rate,
        "mae_mm_without_hold": mean([r["abs_error_mm"] for r in rows]),
        "mae_mm_approved": mae_approved,
        "inter_rater_mae_mm": mean([r["rater_gap_mm"] for r in rows]),
        "pass_PT04_NFR07": hold_rate is not None and hold_rate <= 0.20 and mae_approved is not None and mae_approved <= 2.0,
    })


def cmd_manifest(args, out):
    groups = {}
    with open(DATASET_DIR / "split_manifest.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            groups.setdefault(r["new_split"], set()).add(r["group_id"])
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    overlap = {f"{a}-{b}": sorted(groups.get(a, set()) & groups.get(b, set())) for a, b in pairs}
    write_json(out / "split_overlap.json", {
        "groups_per_split": {k: len(v) for k, v in groups.items()},
        "overlap": overlap,
        "pass_PT07_NFR08": all(len(v) == 0 for v in overlap.values()),
    })


def plot_curve(curve, path, current):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        matplotlib.rcParams["font.family"] = "Malgun Gothic"
        matplotlib.rcParams["axes.unicode_minus"] = False
    except Exception:
        return
    pts = [(c["hold_rate"] * 100, c["rel_mae_pct_approved"], c["threshold"]) for c in curve
           if c["hold_rate"] is not None and c["rel_mae_pct_approved"] is not None]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-")
    for x, y, t in pts:
        ax.annotate(f"{t:.2f}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7,
                    color="red" if abs(t - current) < 1e-9 else "black")
    ax.axvline(20, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("보류율 (%)")
    ax.set_ylabel("승인 건 상대 오차 (기준선 길이 대비 %)")
    ax.set_title("보류율 - 오차 곡선 (숫자: 승인 기준값)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="미드슈어 통합시험 성능 평가")
    parser.add_argument("command", choices=["split", "sweep", "dicom", "manifest"])
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--model", default=None, help="평가할 가중치 (기본: app.py의 MODEL_PATH)")
    parser.add_argument("--threshold", type=float, default=None, help="승인 기준 (기본: app.py의 MEASUREMENT_THRESHOLD)")
    parser.add_argument("--dicom-dir", default="dicom_test")
    parser.add_argument("--labels", default=None, help="DICOM 기준점 라벨 CSV (label_dicom.py로 작성)")
    parser.add_argument("--labels-b", default=None, help="두 번째 라벨러의 CSV (관찰자 간 차이 계산)")
    parser.add_argument("--out", default="performance_results")
    args = parser.parse_args()

    out = BASE_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.threshold is None:
        args.threshold = A.MEASUREMENT_THRESHOLD
    args.threshold = round(args.threshold, 2)
    if args.command != "manifest":
        args.model_name = Path(set_model(args.model)).stem
    if args.command == "dicom" and not args.labels:
        parser.error("dicom 명령에는 --labels가 필요합니다.")
    {"split": cmd_split, "sweep": cmd_sweep, "dicom": cmd_dicom, "manifest": cmd_manifest}[args.command](args, out)


if __name__ == "__main__":
    main()
