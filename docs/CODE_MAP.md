# 코드 안내

[연구 소개](../README.md)에 나온 Qwen 실험을 코드로 따라갈 때는 아래 표부터 보면 된다. 학습 조건을 확인하는 곳부터 모델이 쓴 답을 채점하는 곳까지 순서대로 적었다.

## 본실험 경로

| 역할 | 주요 파일 |
|---|---|
| 학습량과 실행 조건 검증 | `vlm/budget.py`, `vlm/registration.py` |
| VLM 미세조정 | `vlm/pilot_vlm.py` |
| 참여자 학습·연합 집계 | `fl/client_vlm.py`, `fl/uni_fed.py` |
| 생성 전 학습·평가 범위 대조 | `vlm/export_preflight.py` |
| 모델 출력 생성 | `scripts/export_uni.py`, `vlm/export_model.py` |
| 정식 평가 입력 검증 | `evaluation/strict_main.py` |
| 검출 성능과 표본 불확실성 | `evaluation/sample_bootstrap.py` |
| 설명문·조항 평가 | `evaluation/strict_narrative.py`, `evaluation/clause_axis.py` |
| 메타데이터 기반 baseline | `evaluation/box_gate_baseline.py` |

`detection/`과 `rag/`는 검출기와 검색 기반 판정부를 따로 뒀던 사전실험의 코드다. 발표한 Qwen 실험과 모델도 비교 조건도 다르다.

## 환경과 검증

Python 3.11을 사용한다. 의존성은 `pyproject.toml`과 `uv.lock`에 기록되어 있다. Torch 설치 설정은 CUDA 12.8 저장소를 사용하므로 환경에 맞는 장치·드라이버를 먼저 확인해야 한다.

아래 명령은 합성 입력으로 학습 비율과 등록 설정, 생성 직전 검사 규칙을 시험한다. 모델이나 실제 영상 없이 실행할 수 있다.

```powershell
python -m pytest -q -m "not private_assets" tests/test_export_main_eval.py tests/test_budget_fraction.py tests/test_main_registration.py
```

세 시험 파일에는 비공개 토큰표, 학습자료와 평가 벡터가 필요한 통합 검증 10개도 있다. 위 명령은 `private_assets`가 붙은 시험을 제외한다. 자료가 있는 연구 환경에서는 이 시험도 원래 기준으로 실행한다. 학습 비율이 `1.0`이면 사용할 학습 행이 모두 정해져 있어 선택 시드를 검사하는 시험 하나는 건너뛴다.

다른 시험에는 비공개 자료나 개발 기록, 별도 실행 자원이 필요할 수 있다. 위 명령으로 확인하는 범위는 공개 코드의 CPU 시험까지다.

## 실행 설정을 고를 때

- 작업용 `configs/train_registration.yaml`은 학습 비율 `1.0`의 후속 준비 설정이다.
- README에 보고한 결과는 `main-20261102-1`의 약 1/4 학습 조건이다. 현재 작업용 설정과 혼용하지 않는다.
- 재현에는 실행 당시 설정 사본, 동결 분할 목록, 초기·최종 어댑터, 생성 응답 및 채점 산출이 필요하다. 공개 설정의 파일 해시는 동일성 확인용이며 해당 비공개 파일의 배포를 뜻하지 않는다.
- 학습·생성·채점 실행기는 필요한 자산과 조건을 먼저 검사한다. 누락된 자료를 임의로 대체해 기존 실행 이름을 재사용하지 않는다.

## 과거 실행을 추적할 때

주석의 과거 명세 번호, 코드에 저장된 등록 경로·검증 지문은 당시 실행을 추적하는 정보다. 공개 문서와 주석의 정리는 과거 실행의 등록값을 갱신하는 절차가 아니다. 원래 실행을 재현할 때는 당시 코드와 등록·입력 자산을 함께 확보해야 한다. 공개본에 없는 운영 기록을 요구하는 검증은 임의로 우회하지 않는다.

대시보드는 2026년 10월에 코퍼스를 준비하며 남긴 기록을 보여준다. [평가 코드 안내](../evaluation/README.md)에는 발표에 쓴 Qwen 채점 경로와 이전 YOLO 절차가 따로 있다.

상세 조건은 [README 재현 범위](../README.md#재현-범위), 자료를 어디까지 쓸 수 있는지는 [관리 원칙](개발규약.md)에서 확인한다.

## 후속 연구 코드

전체 자료로 모델을 학습하고 집계를 반복하는 방법은 [후속 연구 안내](followup.md)에 있다. 학습, 평가, 운영, 검토 화면의 코드 위치도 함께 적었다. 이미 시작한 실행은 처음에 고정한 코드로 이어간다.
