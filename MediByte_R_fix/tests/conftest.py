"""미드슈어(MidSure) 단위시험 공통 설정

- 실제 history.db와 static 폴더를 건드리지 않도록 시험마다 임시 폴더로 경로를 바꾼다.
- AI 추론은 정해진 박스를 돌려주는 가짜 모델로 바꾸어, 모델 성능과 관계없이 함수 동작만 확인한다.
"""
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import app as A  # noqa: E402


# ------------------------------------------------------------------ 가짜 YOLO 결과
class _Value:
    def __init__(self, value):
        self.value = value

    def __getitem__(self, index):
        return self

    def __int__(self):
        return int(self.value)

    def __float__(self):
        return float(self.value)

    def tolist(self):
        return list(self.value)


class FakeBox:
    def __init__(self, cls_id, conf, xyxy):
        self.cls = [_Value(cls_id)]
        self.conf = [_Value(conf)]
        self.xyxy = [_Value(xyxy)]


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    """predict 호출 시 미리 정한 박스를 돌려주는 가짜 모델"""
    names = {0: "AF", 1: "PF", 2: "SP"}

    def __init__(self, boxes=None):
        # 기본값: 512×512 영상 기준 AF(256,56), PF(256,456), SP(215,220) → 수직 거리 41px
        self.boxes = boxes if boxes is not None else [
            (0, 0.93, (246, 46, 266, 66)),
            (1, 0.91, (246, 446, 266, 466)),
            (2, 0.88, (205, 210, 225, 230)),
        ]
        self.calls = []

    def predict(self, source=None, **kwargs):
        self.calls.append(kwargs)
        return [FakeResult([FakeBox(*b) for b in self.boxes])]


# ------------------------------------------------------------------ 픽스처
@pytest.fixture
def env(tmp_path, monkeypatch):
    """DB·영상 폴더를 임시 폴더로 바꾸고 가짜 모델을 연결한다."""
    for name in ["uploads", "originals", "results"]:
        (tmp_path / name).mkdir()
    monkeypatch.setattr(A, "DATABASE_PATH", str(tmp_path / "test_history.db"))
    monkeypatch.setattr(A, "UPLOAD_FOLDER", str(tmp_path / "uploads"))
    monkeypatch.setattr(A, "ORIGINAL_FOLDER", str(tmp_path / "originals"))
    monkeypatch.setattr(A, "RESULT_FOLDER", str(tmp_path / "results"))
    fake = FakeModel()
    monkeypatch.setattr(A, "model", fake)
    A.init_database()
    return {"dir": tmp_path, "model": fake, "A": A}


@pytest.fixture
def client(env):
    A.app.config["TESTING"] = True
    return A.app.test_client()


@pytest.fixture
def jpg_path(tmp_path):
    """512×512 시험용 영상"""
    img = np.zeros((512, 512, 3), np.uint8)
    cv2.ellipse(img, (256, 256), (180, 220), 0, 0, 360, (140, 140, 140), -1)
    path = tmp_path / "brain.jpg"
    cv2.imwrite(str(path), img)
    return path


def make_dicom(path, modality="MR", photometric="MONOCHROME2", spacing=(0.5, 0.6),
               pixels=None, with_pixels=True, slope=1.0, intercept=0.0):
    """시험용 DICOM 파일을 만든다 (pydicom 필요)."""
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"  # MR Image Storage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.PhotometricInterpretation = photometric
    ds.SamplesPerPixel = 1
    if spacing is not None:
        ds.PixelSpacing = [str(spacing[0]), str(spacing[1])]
    ds.RescaleSlope = str(slope)
    ds.RescaleIntercept = str(intercept)
    if with_pixels:
        arr = pixels if pixels is not None else np.tile(np.arange(64, dtype=np.uint16) * 10, (64, 1))
        ds.Rows, ds.Columns = arr.shape
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.PixelData = arr.astype(np.uint16).tobytes()
    try:
        ds.save_as(str(path), enforce_file_format=True)      # pydicom 3.x
    except TypeError:
        ds.is_little_endian, ds.is_implicit_VR = True, False  # pydicom 2.x
        ds.save_as(str(path), write_like_original=False)
    return path
