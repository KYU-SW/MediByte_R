# MediByte_R — AI 기반 뇌 MRI 정중선 이동(Midline Shift) 자동 측정

> 건양대학교 AI·SW융합대학 설계 프로젝트

뇌 MRI 축상(axial) 영상에서 YOLOv8 모델로 해부학적 랜드마크 3개를 검출하고,
정중선 이동 거리를 px / mm 단위로 자동 계산하는 Flask 웹 애플리케이션입니다.

> ⚠️ **연구·교육용 프로젝트입니다.** 의료기기 인증을 받지 않았으며 실제 진단에 사용할 수 없습니다.

---

## 측정 원리

| 클래스 | 의미 |
|---|---|
| `AF` | Anterior Falx — 대뇌겸 전방 부착점 |
| `PF` | Posterior Falx — 대뇌겸 후방 부착점 |
| `SP` | Septum Pellucidum — 투명중격 |

1. AF와 PF를 이어 **이상적인 정중선(기준선)** 을 만듭니다.
2. SP에서 기준선까지의 **수직 거리**를 정중선 이동량으로 계산합니다.
3. DICOM 파일이면 `PixelSpacing` 태그로 **mm 단위**까지 환산합니다. (일반 이미지는 px만 표시)
4. 이동량이 **5 mm 이상**이면 위험(critical)으로 표시합니다.

### 측정 보류 규칙
신뢰도가 낮은 결과를 그대로 보여주지 않도록, 아래 경우에는 측정을 **보류**하고 사유를 표시합니다.

- 3개 랜드마크 중 하나라도 검출되지 않은 경우
- 검출 신뢰도가 승인 기준(`MEASUREMENT_THRESHOLD = 0.60`) 미만인 경우
- 같은 클래스 후보 1·2위의 신뢰도 차이가 0.10 미만이라 위치가 모호한 경우
- AF와 PF가 10 px 미만으로 너무 가까워 기준선이 성립하지 않는 경우

---

## 주요 기능

- JPG / PNG / DICOM 업로드 (한 번에 최대 3개, 파일당 최대 100MB)
- 랜드마크·기준선·이동 거리를 그린 결과 이미지 생성
- SQLite 기반 분석 기록 조회 / 수정 / 삭제 (최근 50건 유지)
- 동일 파일 중복 업로드 감지 (파일 해시)

---

## 프로젝트 구조

```
MediByte_R/
├── app.py                  # Flask 웹 서버 + 추론/측정 로직
├── best_2.pt               # 웹앱에서 사용하는 YOLOv8 가중치
├── check_models.py         # 가중치 파일의 task / class 확인
├── evaluate_valid.py       # Valid 셋 기준 모델 비교 · 임계값 분석
├── requirements.txt
├── templates/
│   └── index.html          # 웹 UI
├── static/                 # 업로드·결과 이미지 저장 위치 (실행 시 자동 생성, Git 제외)
├── dataset/
│   ├── data.yaml           # YOLO 데이터셋 설정
│   ├── train.py            # 학습 스크립트
│   ├── data_check_report.md
│   ├── split_manifest.csv  # 환자(그룹) 단위 train/val/test 분할 내역
│   └── overlap_report.csv
└── validation_results/     # 모델 비교 · 임계값 분석 결과
```

---

## 실행 방법

```bash
git clone https://github.com/KYU-SW/MediByte_R.git
cd MediByte_R

python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

브라우저에서 http://127.0.0.1:5000 에 접속합니다.

---

## 데이터셋

- 총 717장 / 어노테이션 2,151개 (이미지당 AF·PF·SP 각 1개)
- 같은 환자의 슬라이스가 train·test에 섞이지 않도록 **환자(그룹) 단위로 재분할**했습니다.

| Split | 이미지 | 그룹 |
|---|---|---|
| Train | 472 | 87 |
| Val | 56 | 18 |
| Test | 189 | 20 |

데이터셋 이미지와 라벨은 용량과 라이선스 문제로 저장소에 포함하지 않았습니다.
직접 학습하려면 데이터를 `dataset/images`, `dataset/labels` 아래에 YOLO 형식으로 두고
`dataset/data.yaml`의 `path`를 본인 환경에 맞게 수정한 뒤 `dataset/train.py`를 실행하세요.

- 데이터 출처: *(Roboflow 프로젝트 링크 / 원본 공개 데이터셋 이름을 적어주세요)*

---

## 모델 성능 (Valid 56장 기준)

학습 설정: YOLOv8n, epochs 50, imgsz 640, batch 16

| 지표 | best (이전 모델) | **best_2 (현재 사용)** |
|---|---|---|
| 3개 랜드마크 모두 검출률 | 32.1% | **100%** |
| AF 검출률 | 32.1% | **100%** |
| 평균 좌표 오차 AF / PF / SP (px) | 2.20 / 3.83 / 14.32 | **1.84 / 2.27 / 7.37** |
| 이동 거리 MAE (px) | 5.31 | **3.16** |
| 평균 추론 시간 (ms) | 86.4 | **51.8** |

승인 임계값 0.60 적용 시 (best_2): 측정 승인 78.6%, 보류 21.4%, 승인된 결과의 거리 MAE 2.52 px

자세한 결과는 `validation_results/` 폴더를 참고하세요.
`evaluate_valid.py`는 두 모델을 비교하는 스크립트로, 이전 모델 `best.pt`는 용량 문제로 저장소에 포함하지 않았습니다.

---

## 개인정보 보호

- DICOM 원본, 분석 기록 DB(`history.db`), 업로드/결과 이미지는 `.gitignore`로 커밋을 막아두었습니다.
- 실제 환자 데이터를 이 저장소에 올리지 마세요.
