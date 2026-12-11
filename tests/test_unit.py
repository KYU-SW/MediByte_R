"""미드슈어(MidSure) 단위시험 (UT-01 ~ UT-40)

실행: 프로젝트 폴더에서  python -m pytest tests -v
시험 ID는 단위시험계획서 4장의 체크리스트와 같다.
"""
import hashlib
import io
import json
import math
import os
import sqlite3

import cv2
import numpy as np
import pytest
from werkzeug.datastructures import FileStorage

from conftest import A, FakeBox, FakeResult, FakeModel, make_dicom


def det(conf, center, half=10):
    """collect_detections가 만드는 후보 형식"""
    x, y = center
    return {"confidence": conf, "box": (x - half, y - half, x + half, y + half), "center": center}


GOOD = {"AF": [det(0.93, (256, 56))], "PF": [det(0.91, (256, 456))], "SP": [det(0.88, (215, 220))]}


def analyze(path, name=None, **kw):
    with A.app.test_request_context():
        with open(path, "rb") as f:
            return A.analyze_uploaded_file(FileStorage(stream=f, filename=name or os.path.basename(path)),
                                           patient_id="T-001", patient_name="시험환자", **kw)


def rows(env):
    con = sqlite3.connect(A.DATABASE_PATH)
    con.row_factory = sqlite3.Row
    out = con.execute("SELECT * FROM analyses ORDER BY id").fetchall()
    con.close()
    return out


# =========================================================== M1 파일 검증·변환
def test_ut01_get_extension():
    assert A.get_extension("scan.DCM") == "dcm"
    assert A.get_extension("a.b.png") == "png"
    assert A.get_extension("IM000123") == ""


def test_ut02_check_is_dicom_file(tmp_path):
    plain = tmp_path / "plain"
    plain.write_bytes(b"not a dicom file" * 20)
    marked = tmp_path / "marked"
    marked.write_bytes(b"\x00" * 128 + b"DICM" + b"\x00" * 16)
    assert A.check_is_dicom_file(str(plain), "x.dcm") is True
    assert A.check_is_dicom_file(str(plain), "x.jpg") is False
    assert A.check_is_dicom_file(str(marked), "IM0001") is True
    assert A.check_is_dicom_file(str(plain), "IM0002") is False


def test_ut03_calculate_file_hash(tmp_path):
    p = tmp_path / "f.bin"
    data = os.urandom(3 * 1024 * 1024 + 7)   # 1MB 단위 읽기 경계를 넘는 크기
    p.write_bytes(data)
    assert A.calculate_file_hash(str(p)) == hashlib.sha256(data).hexdigest()


def test_ut04_load_dicom_image_normal(tmp_path):
    path = make_dicom(tmp_path / "mr.dcm", spacing=(0.5, 0.6))
    img, row_sp, col_sp = A.load_dicom_image(str(path))
    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
    assert img.min() == 0 and img.max() == 255
    assert (row_sp, col_sp) == (0.5, 0.6)


def test_ut05_load_dicom_image_monochrome1(tmp_path):
    arr = np.zeros((32, 32), np.uint16)
    arr[:, 16:] = 1000                                 # 오른쪽 절반이 밝은 원본
    p2 = make_dicom(tmp_path / "m2.dcm", photometric="MONOCHROME2", pixels=arr)
    p1 = make_dicom(tmp_path / "m1.dcm", photometric="MONOCHROME1", pixels=arr)
    img2, _, _ = A.load_dicom_image(str(p2))
    img1, _, _ = A.load_dicom_image(str(p1))
    assert img2[0, 31, 0] > img2[0, 0, 0]
    assert img1[0, 31, 0] < img1[0, 0, 0]             # MONOCHROME1은 밝기가 반전됨


def test_ut06_load_dicom_image_rejects_ultrasound(tmp_path):
    path = make_dicom(tmp_path / "us.dcm", modality="US")
    with pytest.raises(ValueError, match="초음파"):
        A.load_dicom_image(str(path))


def test_ut07_load_dicom_image_without_pixels(tmp_path):
    path = make_dicom(tmp_path / "nopix.dcm", with_pixels=False)
    with pytest.raises(ValueError, match="PixelData"):
        A.load_dicom_image(str(path))


def test_ut08_load_dicom_image_invalid_spacing(tmp_path):
    path = make_dicom(tmp_path / "sp0.dcm", spacing=(0, 0.5))
    _, row_sp, col_sp = A.load_dicom_image(str(path))
    assert row_sp is None and col_sp is None


# =========================================================== M2 AI 추론
def test_ut09_collect_detections_sort_and_filter(env, monkeypatch):
    model = FakeModel()
    model.names = {0: "AF", 1: "PF", 2: "SP", 3: "TUMOR"}
    monkeypatch.setattr(A, "model", model)
    result = FakeResult([
        FakeBox(2, 0.40, (0, 0, 10, 10)), FakeBox(2, 0.90, (20, 20, 31, 31)),
        FakeBox(3, 0.99, (0, 0, 5, 5)), FakeBox(0, 0.70, (100, 100, 120, 110)),
    ])
    d = A.collect_detections(result)
    assert set(d) == {"AF", "PF", "SP"}
    assert [c["confidence"] for c in d["SP"]] == [0.90, 0.40]   # 확신도 내림차순
    assert d["AF"][0]["center"] == (110, 105)                  # 박스 중심 = 좌표
    assert d["PF"] == []                                        # 없는 기준점은 빈 목록, TUMOR는 제외


def test_ut10_collect_detections_no_boxes(env):
    assert A.collect_detections(FakeResult(None)) == {"AF": [], "PF": [], "SP": []}


# =========================================================== M3 측정·판정
def test_ut11_select_best_detections():
    d = {"AF": [det(0.9, (1, 1)), det(0.5, (2, 2))], "PF": [], "SP": [det(0.7, (3, 3))]}
    s = A.select_best_detections(d)
    assert s["AF"]["confidence"] == 0.9 and "PF" not in s and s["SP"]["center"] == (3, 3)


def test_ut12_evaluate_all_pass():
    ok, reasons = A.evaluate_measurement(GOOD, A.select_best_detections(GOOD))
    assert ok is True and reasons == []


def test_ut13_evaluate_missing_landmark():
    d = {**GOOD, "SP": []}
    ok, reasons = A.evaluate_measurement(d, A.select_best_detections(d))
    assert ok is False and any("미검출" in r and "SP" in r for r in reasons)


def test_ut14_evaluate_low_confidence():
    d = {**GOOD, "PF": [det(0.40, (256, 456))]}
    ok, reasons = A.evaluate_measurement(d, A.select_best_detections(d))
    assert ok is False and any("승인 기준 50% 미달" in r and "PF" in r for r in reasons)


def test_ut15_evaluate_ambiguous_candidates():
    amb = {**GOOD, "SP": [det(0.80, (215, 220)), det(0.75, (300, 220))]}
    ok, reasons = A.evaluate_measurement(amb, A.select_best_detections(amb))
    assert ok is False and any("모호" in r for r in reasons)
    clear = {**GOOD, "SP": [det(0.80, (215, 220)), det(0.45, (300, 220))]}   # 2순위가 기준 미만
    ok2, _ = A.evaluate_measurement(clear, A.select_best_detections(clear))
    assert ok2 is True


def test_ut16_evaluate_short_baseline():
    d = {**GOOD, "PF": [det(0.91, (256, 62))]}           # AF와 6px 거리
    ok, reasons = A.evaluate_measurement(d, A.select_best_detections(d))
    assert ok is False and any("기준선" in r for r in reasons)


def test_ut17_evaluate_reports_all_reasons():
    d = {"AF": [det(0.30, (256, 56))], "PF": [], "SP": [det(0.80, (215, 220)), det(0.78, (300, 220))]}
    ok, reasons = A.evaluate_measurement(d, A.select_best_detections(d))
    assert ok is False and len(reasons) == 3            # 미검출, 기준 미달, 위치 모호를 모두 기록


def test_ut18_calculate_distance():
    assert A.calculate_distance((0, 0), (0, 10), (3, 5)) == 3.0
    assert A.calculate_distance((0, 0), (10, 10), (10, 0)) == round(10 / math.sqrt(2), 2)
    assert A.calculate_distance((5, 5), (5, 5), (1, 1)) is None


def test_ut19_get_perpendicular_pt():
    assert A.get_perpendicular_pt((0, 0), (0, 10), (3, 5)) == (0, 5)
    assert A.get_perpendicular_pt((0, 0), (10, 10), (10, 0)) == (5, 5)
    assert A.get_perpendicular_pt((5, 5), (5, 5), (1, 1)) is None


def test_ut20_pixel_point_to_mm():
    assert A.pixel_point_to_mm((10, 20), 0.5, 0.25) == (2.5, 10.0)


# =========================================================== M4 결과 시각화 · 분석 1건 처리
def test_ut21_draw_results(jpg_path):
    base = cv2.imread(str(jpg_path))
    sel = A.select_best_detections(GOOD)
    approved = A.draw_results(base.copy(), sel, True, distance_px=41.0, distance_mm=None)
    held = A.draw_results(base.copy(), sel, False)
    assert approved.shape == base.shape and held.shape == base.shape
    assert (approved != base).any()
    green = (approved[:, :, 1] == 255) & (approved[:, :, 0] == 0) & (approved[:, :, 2] == 0)
    assert green[60:450, 256].any()                      # AF–PF 기준선(초록)
    assert not ((held[:, :, 1] == 255) & (held[:, :, 0] == 0) & (held[:, :, 2] == 0)).any()


def test_ut22_analyze_jpg(env, jpg_path):
    r = analyze(jpg_path)
    assert r["measurement_allowed"] is True and r["status"] == "자동 측정 완료"
    assert r["distance_px"] == 41.0 and r["distance_mm"] is None
    assert r["input_type"] == "JPG" and r["duplicate_file"] is False
    assert set(r["landmarks"]) == {"AF", "PF", "SP", "PERP"}
    assert "is_critical" not in r
    for folder in ["uploads", "originals", "results"]:
        assert len(os.listdir(env["dir"] / folder)) == 1
    call = env["model"].calls[0]
    assert call["conf"] == 0.05 and call["iou"] == 0.50 and call["imgsz"] == 640


def test_ut23_analyze_with_spacing_hint(env, jpg_path):
    r = analyze(jpg_path, row_spacing_hint=0.5, column_spacing_hint=0.5)
    assert r["distance_mm"] == 20.5 and r["dicom_metadata_available"] is True
    assert rows(env)[0]["distance_mm"] == 20.5            # 재측정 결과의 mm 값이 기록에 저장됨


def test_ut24_analyze_rejects_unsupported(env, tmp_path):
    p = tmp_path / "note.txt"
    p.write_text("hello")
    with pytest.raises(ValueError, match="JPG, JPEG, PNG 또는 DICOM"):
        analyze(p)
    assert os.listdir(env["dir"] / "uploads") == []      # 실패한 업로드 파일은 삭제됨
    assert rows(env) == []


def test_ut25_analyze_dicom(env, tmp_path):
    arr = (np.random.RandomState(0).rand(512, 512) * 1000).astype(np.uint16)
    path = make_dicom(tmp_path / "IM0001", spacing=(0.5, 0.5), pixels=arr)   # 확장자 없는 DICOM
    r = analyze(path)
    assert r["input_type"] == "DICOM" and r["dicom_input"] is True
    assert r["distance_mm"] == 20.5 and r["row_spacing"] == 0.5
    assert rows(env)[0]["upload_filename"].endswith(".dcm")


# =========================================================== M5 기록 관리
def test_ut26_init_database_migration(env, tmp_path, monkeypatch):
    old = tmp_path / "old.db"
    con = sqlite3.connect(old)
    con.execute("CREATE TABLE analyses (id INTEGER PRIMARY KEY, created_at TEXT, original_filename TEXT, "
                "input_type TEXT, measurement_allowed INTEGER, model_name TEXT, measurement_threshold REAL)")
    con.commit(); con.close()
    monkeypatch.setattr(A, "DATABASE_PATH", str(old))
    A.init_database()
    cols = {r[1] for r in sqlite3.connect(old).execute("PRAGMA table_info(analyses)")}
    assert {"patient_id", "patient_name", "landmarks_json"} <= cols


def test_ut27_save_history_record_model_name(env, jpg_path):
    analyze(jpg_path)
    r = rows(env)[0]
    assert r["model_name"] == os.path.basename(A.MODEL_PATH) == "best_5.pt"
    assert r["measurement_threshold"] == 0.50
    assert r["patient_id"] == "T-001" and r["patient_name"] == "시험환자"


def test_ut28_remove_old_history(env, jpg_path):
    for _ in range(A.MAX_HISTORY_COUNT + 2):
        analyze(jpg_path)
    rs = rows(env)
    assert len(rs) == A.MAX_HISTORY_COUNT and rs[0]["id"] == 3          # 가장 오래된 2건 삭제
    assert len(os.listdir(env["dir"] / "results")) == A.MAX_HISTORY_COUNT  # 관련 파일도 삭제


def test_ut29_existing_hash_count_duplicate(env, jpg_path):
    first = analyze(jpg_path)
    second = analyze(jpg_path)
    assert first["duplicate_file"] is False and second["duplicate_file"] is True
    assert A.existing_hash_count(rows(env)[0]["file_hash"]) == 2


def test_ut30_record_to_json(env, jpg_path):
    analyze(jpg_path)
    con = A.get_db_connection()
    rec = con.execute("SELECT * FROM analyses").fetchone()
    con.execute("UPDATE analyses SET landmarks_json = '{broken'")
    con.commit()
    broken = con.execute("SELECT * FROM analyses").fetchone()
    con.close()
    with A.app.test_request_context():
        j = A.record_to_json(rec)
        jb = A.record_to_json(broken)
    assert j["status"] == "자동 측정 완료" and j["measurement_threshold"] == 50.0
    assert j["landmarks"]["AF"] == [256, 56] and "is_critical" not in j
    assert j["result_image_url"].startswith("/static/results/")
    assert jb["landmarks"] == {}                         # 손상된 좌표 JSON은 빈 값으로 처리


# =========================================================== 라우트(API)
def test_ut31_index_page(client):
    res = client.get("/")
    html = res.get_data(as_text=True)
    assert res.status_code == 200
    assert "AI 정량 측정 리포트" in html and "진단에 사용할 수 없습니다" in html


def test_ut32_api_analyze(client, jpg_path):
    assert client.post("/api/analyze", data={}).status_code == 400
    bad = client.post("/api/analyze", data={"file": (io.BytesIO(b"abc"), "x.txt")}, content_type="multipart/form-data")
    assert bad.status_code == 400 and "지원" in bad.get_json()["error"]
    ok = client.post("/api/analyze", content_type="multipart/form-data", data={
        "file": (open(jpg_path, "rb"), "brain.jpg"), "patient_id": "", "patient_name": "",
        "row_spacing": "abc", "column_spacing": "-1"})
    body = ok.get_json()
    assert body["success"] is True and body["result"]["patient_id"] == "미등록"
    assert body["result"]["distance_mm"] is None          # 잘못된 픽셀 간격 값은 무시


def test_ut33_api_history(client, jpg_path):
    for _ in range(3):
        client.post("/api/analyze", data={"file": (open(jpg_path, "rb"), "b.jpg")}, content_type="multipart/form-data")
    recs = client.get("/api/history").get_json()["records"]
    assert [r["id"] for r in recs] == [3, 2, 1]          # 최신순


def test_ut34_api_history_detail(client, jpg_path):
    client.post("/api/analyze", data={"file": (open(jpg_path, "rb"), "b.jpg")}, content_type="multipart/form-data")
    assert client.get("/api/history/1").get_json()["result"]["id"] == 1
    assert client.get("/api/history/999").status_code == 404


def test_ut35_api_update_history(client, jpg_path):
    client.post("/api/analyze", data={"file": (open(jpg_path, "rb"), "b.jpg")}, content_type="multipart/form-data")
    assert client.post("/api/history/1/update", json={"patient_name": "  "}).status_code == 400
    assert client.post("/api/history/1/update", json={"patient_name": "수정환자"}).get_json()["success"] is True
    assert client.get("/api/history/1").get_json()["result"]["patient_name"] == "수정환자"
    assert client.post("/api/history/999/update", json={"patient_name": "없음"}).status_code == 404


def test_ut36_api_delete_history(client, env, jpg_path):
    client.post("/api/analyze", data={"file": (open(jpg_path, "rb"), "b.jpg")}, content_type="multipart/form-data")
    assert client.post("/api/history/1/delete").get_json()["success"] is True
    assert client.post("/api/history/1/delete").status_code == 404
    for folder in ["uploads", "originals", "results"]:
        assert os.listdir(env["dir"] / folder) == []


def test_ut37_api_clear_history(client, env, jpg_path):
    for _ in range(2):
        client.post("/api/analyze", data={"file": (open(jpg_path, "rb"), "b.jpg")}, content_type="multipart/form-data")
    assert client.post("/api/history/clear").get_json()["success"] is True
    assert client.get("/api/history").get_json()["records"] == []
    assert os.listdir(env["dir"] / "results") == []


def test_ut38_upload_size_limit(client):
    big = io.BytesIO(b"\0" * (100 * 1024 * 1024 + 1))
    res = client.post("/api/analyze", data={"file": (big, "big.jpg")}, content_type="multipart/form-data")
    assert res.status_code == 413


# =========================================================== 설정값 · 실행 조건
def test_ut39_settings():
    assert os.path.basename(A.MODEL_PATH) == "best_5.pt"
    assert (A.DETECTION_THRESHOLD, A.MEASUREMENT_THRESHOLD, A.AMBIGUITY_MARGIN) == (0.05, 0.50, 0.10)
    assert (A.IOU_THRESHOLD, A.IMAGE_SIZE) == (0.50, 640)
    assert A.REQUIRED_CLASSES == ["AF", "PF", "SP"]
    assert A.app.config["MAX_CONTENT_LENGTH"] == 100 * 1024 * 1024
    assert (A.MAX_BATCH_FILES, A.MAX_HISTORY_COUNT) == (3, 50)


def test_ut40_run_options():
    src = open(os.path.join(os.path.dirname(A.__file__), "app.py"), encoding="utf-8").read()
    assert 'app.run(debug=False, host="127.0.0.1"' in src
