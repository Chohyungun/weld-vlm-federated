# 전체 학습자료와 반복 연합학습

2026년 11월 포스터는 선택 학습자료 11,224쌍과 연합 집계 1회의 결과다. 후속 연구에서는 정리한 학습자료 49,717장을 사용하고, 글로벌 모델을 다시 배포해 10라운드까지 학습한다. 각 라운드에서 참여자별 자료를 한 번씩 순회한다. 이 문서는 실행 방법을 설명하며, 후속 모델의 성능 개선을 보고하는 문서는 아니다.

현재 실험은 한 GPU에서 세 참여자를 차례로 실행하는 모사 실험이다. Qwen3.5-4B의 기본 가중치를 4비트로 불러오고 LoRA 어댑터를 SFT로 학습한다. 결함 JSON과 설명문에 각각 0.75와 0.25의 손실 가중치를 적용한다. 참여자 어댑터의 A·B 행렬을 학습 영상 수로 가중 평균한다.

## 코드 위치

| 경로 | 역할 |
|---|---|
| `data/followup_dataset.py`, `data/followup_partition.py` | 중복·라벨 충돌 처리, 그룹 분할, 학습자료의 클래스 가중치 |
| `fl/followup_protocol.py` | 실행 설정 생성, 입력·코드·패키지 버전 고정과 검증 |
| `fl/followup.py` | 참여자 학습, 체크포인트 저장·재개, 어댑터 집계 |
| `vlm/followup_backend.py` | 모델 로딩, SFT 손실, 응답 생성 |
| `vlm/followup_validation.py` | 검증 응답 저장·재개, 결함별 재현율·F1 계산 |
| `scripts/followup_federated.py` | 라운드와 참여자 실행 순서 |
| `followup_core/hashing.py` | 공통 JSON·파일 지문 |
| `followup_ops/` | 메모리 감시, 백업·복구, 수동 중지·재개 |
| `followup_analysis/` | 평가 기록 검증, 라운드 비교, 불확실성 분석, 그래프 |
| `followup_quality/` | 원본 라벨과 연결 기록, 입력 메타데이터·SFT 규칙 검사 |
| `followup_xai/`, `inspection/` | 예측 코드의 Grad-CAM과 검토 화면 |

`vlm/followup_runtime.py`는 기존 import 경로를 유지한다. 원본 영상, 학습 쌍, 모델 가중치, 실행 로그, 사례별 응답은 공개 저장소에 포함하지 않는다.

## 설치와 데이터 준비

Python 3.11과 CUDA GPU를 사용한다. 기존 환경 설치는 [코드·설치 안내](CODE_MAP.md)를 따른다. 후속 실험에서 확인한 핵심 패키지 버전은 `requirements/followup.txt`에 있다. GPU 드라이버와 PyTorch의 CUDA 빌드는 장치에 맞춰 설치한다.

```powershell
uv sync --extra vlm --group dev
uv pip install -r requirements/followup.txt
```

데이터를 이용할 권한을 확보한 뒤 기존 원본 라벨·영상과 전처리 매니페스트를 준비해야 한다. `prepare_followup_data.py`는 원본과 대조해 입력을 복원하고, `refine_followup_partition.py`는 확인된 중복 연결을 같은 분할에 묶는다. 실행 중인 데이터 폴더를 덮어쓰지 말고 새 출력 폴더를 지정한다.

```powershell
python scripts/prepare_followup_data.py --out data/processed/followup_rebuilt
python scripts/refine_followup_partition.py --source data/processed/followup_rebuilt --out data/processed/followup_clean
python scripts/verify_followup_data_release.py --dataset data/processed/followup_clean --masked-cases _workspace/audit/masked_input_spotcheck.json --conflict-cases _workspace/audit/duplicate_input_spotcheck.json
```

마지막 두 JSON은 원본 대조에서 발견한 가림·라벨 충돌 사례 목록이다. 개인 작업 폴더를 코드에 고정하지 않고 인자로 받는다. 검증은 원본 라벨, 복원 입력, 분할, 손실 가중치와 SFT 규칙을 대조해 `RELEASE_CHECK.json`을 남긴다. 전문가의 재판독을 대신하지는 않는다.

## 학습과 평가

저장소 루트에서 실행한다. `prepare`는 GPU 학습에 앞서 입력과 코드의 지문을 고정한다.

```powershell
python scripts/followup_federated.py prepare --run outputs/followup_u/full_r10 --dataset data/processed/followup_clean
python scripts/followup_federated.py run --run outputs/followup_u/full_r10
```

라운드 0과 각 집계 후 고정된 개발 검증 표본을 평가한다. 결함별 재현율·F1·누락 수를 먼저 확인하고 정밀도, 정상 영상의 오탐률, 응답 파싱 실패와 표본 수도 함께 본다. 최종 평가 분할은 지정된 마지막 라운드에서 전량 평가한다. 현재 코드는 성능에 따른 자동 조기 종료나 최고 체크포인트 선택을 하지 않는다.

동일한 자료를 나눈 후속 개발 실험이므로 기존에 노출되지 않은 외부 검증으로 해석하지 않는다. 단독·중앙집중 대조군, 여러 시드, 참여자 포함·제외 비교가 있어야 참여 편익·기여·회복률에 답할 수 있다. 10라운드 실행만으로 이 비교들이 완료되지는 않는다. DP, 그래디언트 노름 클리핑과 통신 업데이트 양자화도 현재 학습 조건에는 포함하지 않는다.

## 중지·복구와 모니터링

설정 JSON에 `root`, `run`, `backup`, `protocol_sha`를 지정하고 `scripts/guard_followup_training.py watch --config <설정파일>`로 감시기를 실행한다. `backup`은 가능하면 학습 출력과 다른 디스크를 사용한다. 로그인 자동 실행은 사용하는 PC에 따로 등록해야 한다. 자세한 검증·메모리 기준은 [운영 안내](../followup_ops/README.md)에 있다.

```powershell
python scripts/control_followup_training.py --config <설정파일> --action status
python scripts/control_followup_training.py --config <설정파일> --action pause
python scripts/control_followup_training.py --config <설정파일> --action resume
```

`WELD_RECOVERY_CONFIG` 환경변수로 같은 설정을 지정할 수도 있다. Windows 실행 도구는 `scripts/windows/`에 있다. 재개 도구는 설정의 프로토콜 지문과 실제 실행 기록·코드 지문을 대조한다. 다른 실행의 수동 중지 기록을 재개에 사용할 수 없다. 감시기가 관리하는 `STOP` 파일은 직접 지우지 않는다.

## 실행 중 코드 변경

학습 시작 때 고정한 코드가 바뀌면 재개를 거부한다. 이미 돌아가는 실험은 원래 체크아웃에서 끝내고, 이 리팩토링 버전은 별도 체크아웃의 새 실험에 사용한다. 기존 프로토콜의 지문을 새 코드에 맞춰 고쳐서는 안 된다. 체크포인트 형식과 함수 import 호환성은 유지하지만, 이를 기존 실행의 코드 변경 허용으로 간주하지 않는다.

## CPU 회귀 검사

아래 검사는 합성 자료를 사용하며 모델 다운로드나 GPU 학습을 실행하지 않는다. 장애 시험은 임시 폴더에서 프로세스 종료, 저장 중단, 메모리 오류와 재개를 검증한다.

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
python -m pytest tests/test_followup*.py tests/test_inspection*.py tests/test_xai_queue.py tests/test_vlm_batching.py -q
```

셸이 와일드카드를 확장하지 않으면 해당 테스트 파일을 명시하거나 `python scripts/test_followup_cpu.py`를 실행한다. Grad-CAM의 GPU 실행 검사는 실제 학습이 끝난 뒤 별도로 수행한다.
