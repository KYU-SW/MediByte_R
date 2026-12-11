"""DICOM 기준점 라벨링 도구 (통합시험 PT-04용)

서비스와 같은 변환(load_dicom_image)으로 영상을 띄우고, 마우스로 AF → PF → SP 순서로
클릭하여 원본 픽셀 좌표를 CSV에 저장한다. 두 팀원이 각자 따로 라벨링하여
관찰자 간 차이도 함께 계산한다.

사용법
  python label_dicom.py --dicom-dir dicom_test --rater kim     # → labels_kim.csv
  python label_dicom.py --dicom-dir dicom_test --rater jung    # → labels_jung.csv

키 조작
  왼쪽 클릭: 다음 기준점 표시 (AF → PF → SP)
  Enter 또는 n: 저장하고 다음 영상     r: 이 영상 다시 표시
  s: 건너뛰기 (SP가 보이지 않는 등)     q: 종료 (이미 저장한 영상은 다음 실행 때 건너뜀)
"""
import argparse
import csv
from pathlib import Path

import cv2

import app as A

ORDER = ["AF", "PF", "SP"]
COLORS = {"AF": (255, 120, 0), "PF": (255, 200, 0), "SP": (180, 60, 180)}
MAX_VIEW = 820


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dicom-dir", default="dicom_test")
    parser.add_argument("--rater", required=True, help="라벨러 이름 (파일명에 사용)")
    args = parser.parse_args()

    folder = Path(args.dicom_dir)
    out_path = Path(f"labels_{args.rater}.csv")
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8-sig") as f:
            done = {r["filename"] for r in csv.DictReader(f)}
    new_file = not out_path.exists()
    out = open(out_path, "a", newline="", encoding="utf-8-sig")
    writer = csv.writer(out)
    if new_file:
        writer.writerow(["filename", "af_x", "af_y", "pf_x", "pf_y", "sp_x", "sp_y"])

    files = sorted(p for p in folder.iterdir() if p.is_file() and p.name not in done)
    print(f"라벨링할 영상 {len(files)}장 (이미 완료 {len(done)}장)")
    for path in files:
        try:
            image, row_sp, _ = A.load_dicom_image(str(path))
        except Exception as error:
            print(f"[건너뜀] {path.name}: {error}")
            continue
        if row_sp is None:
            print(f"[건너뜀] {path.name}: 픽셀 간격 정보가 없습니다.")
            continue
        scale = MAX_VIEW / max(image.shape[:2])          # 작은 영상은 키우고 큰 영상은 줄여서 표시
        points = []

        def on_click(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 3:
                points.append((x / scale, y / scale))

        cv2.namedWindow("label", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("label", on_click)
        while True:
            view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            for name, (px, py) in zip(ORDER, points):
                center = (int(round(px * scale)), int(round(py * scale)))
                cv2.circle(view, center, 4, COLORS[name], -1)
                cv2.putText(view, name, (center[0] + 6, center[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[name], 1)
            guide = f"{path.name} | next: {ORDER[len(points)] if len(points) < 3 else 'Enter=save'} | r=reset s=skip q=quit"
            cv2.putText(view, guide, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            cv2.imshow("label", view)
            key = cv2.waitKey(30) & 0xFF
            if key in (13, ord("n")) and len(points) == 3:
                writer.writerow([path.name] + [f"{v:.2f}" for p in points for v in p])
                out.flush()
                break
            if key == ord("r"):
                points.clear()
            if key == ord("s"):
                print(f"[건너뜀] {path.name}")
                break
            if key == ord("q"):
                out.close()
                cv2.destroyAllWindows()
                return
    out.close()
    cv2.destroyAllWindows()
    print(f"저장: {out_path}")


if __name__ == "__main__":
    main()
