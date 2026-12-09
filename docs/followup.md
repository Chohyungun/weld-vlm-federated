# 전체 학습자료와 반복 연합학습

2026년 11월 포스터를 만들 때는 학습자료 11,224쌍으로 연합 집계를 1회 했다. 이번에는 원본과 대조해 정리한 49,717장으로 학습한다. 한 라운드마다 각 참여자의 자료를 한 번씩 읽고, 어댑터를 합쳐 만든 글로벌 모델로 다음 라운드를 시작한다. 목표는 10라운드다. 후속 모델의 성능은 학습 후 평가에서 확인한다.

GPU 한 대에서 세 참여자를 차례로 학습시킨다. Qwen3.5-4B의 기본 가중치는 4비트로 불러오고 LoRA 어댑터만 SFT로 학습한다. 모델에 답을 가르칠 때 결함 JSON의 손실에는 0.75, 설명문의 손실에는 0.25를 곱한다. 어댑터를 합칠 때는 참여자가 학습한 영상 수를 기준으로 A·B 행렬을 각각 가중 평균한다.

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

원본 라벨과 영상, 전처리 매니페스트를 준비한다. 자료는 이용 권한을 얻은 뒤 사용한다. `prepare_followup_data.py`로 원본과 맞춰 입력을 복원하고 `refine_followup_partition.py`로 중복이 확인된 영상을 같은 분할에 묶는다. 출력에는 새 폴더를 지정한다.

```powershell
python scripts/prepare_followup_data.py --out data/processed/followup_rebuilt
python scripts/refine_followup_partition.py --source data/processed/followup_rebuilt --out data/processed/followup_clean
python scripts/verify_followup_data_release.py --dataset data/processed/followup_clean --masked-cases _workspace/audit/masked_input_spotcheck.json --conflict-cases _workspace/audit/duplicate_input_spotcheck.json
```

마지막 명령에는 원본과 대조하며 모은 가림·라벨 충돌 사례 목록 두 개를 넘긴다. 원본 라벨, 복원한 입력, 분할, 손실 가중치와 SFT 규칙을 검사한 결과는 `RELEASE_CHECK.json`에 남는다. 이 검사로 확인하는 범위는 원본과 처리 결과가 맞는지까지다. 전문가 재판독은 별개다.

## 학습과 평가

저장소 루트에서 실행한다. `prepare`는 GPU 학습에 앞서 입력과 코드의 지문을 고정한다.

```powershell
python scripts/followup_federated.py prepare --run outputs/followup_u/full_r10 --dataset data/processed/followup_clean
python scripts/followup_federated.py run --run outputs/followup_u/full_r10
```

학습 전(라운드 0)과 매 집계 후에 같은 개발 검증 표본을 채점한다. 결함별 재현율, F1, 놓친 결함 수를 먼저 보고 정밀도, 정상 영상의 오탐률, 읽을 수 없는 응답 수와 표본 수도 함께 확인한다. 마지막 라운드에서는 최종 평가 분할 전체를 채점한다. 중간 점수와 무관하게 지정한 라운드까지 진행하고 마지막 모델을 평가한다.

검증 표본과 최종 평가 자료는 이전에 사용한 자료를 다시 나눠 만들었다. 외부 촬영 자료에서의 성능은 별도 시험이 필요하다. 10라운드를 돌리면 같은 조건에서 점수가 어떻게 바뀌는지 볼 수 있다. 참여 편익, 기여, 회복률을 확인하려면 단독·중앙집중과 비교하고 시드를 바꿔 반복하거나 참여자를 빼고도 학습해야 한다. DP, 그래디언트 노름 클리핑과 전송할 업데이트의 양자화는 이 실행에 적용하지 않았다.

## 중지·복구와 모니터링

설정 JSON에 `root`, `run`, `backup`, `protocol_sha`를 지정하고 `scripts/guard_followup_training.py watch --config <설정파일>`로 감시기를 실행한다. `backup`은 가능하면 학습 출력과 다른 디스크를 사용한다. 로그인 자동 실행은 사용하는 PC에 따로 등록해야 한다. 자세한 검증·메모리 기준은 [운영 안내](../followup_ops/README.md)에 있다.

```powershell
python scripts/control_followup_training.py --config <설정파일> --action status
python scripts/control_followup_training.py --config <설정파일> --action pause
python scripts/control_followup_training.py --config <설정파일> --action resume
```

`WELD_RECOVERY_CONFIG` 환경변수로 같은 설정을 지정할 수도 있다. Windows 실행 도구는 `scripts/windows/`에 있다. 재개 도구는 설정의 프로토콜 지문과 실제 실행 기록·코드 지문을 대조한다. 다른 실행의 수동 중지 기록을 재개에 사용할 수 없다. 감시기가 관리하는 `STOP` 파일은 직접 지우지 않는다.

## 실행 중 코드 변경

중간에 멈춘 학습은 시작할 때 쓴 체크아웃에서 재개한다. 재개 도구가 당시 코드의 지문을 확인하므로 체크포인트 형식과 import 경로가 같아도 코드가 바뀌면 멈춘다. 새 코드를 시험할 때는 별도 체크아웃과 새 실행을 사용한다. 기존 프로토콜의 지문은 당시 코드와 대조할 때 필요하다.

## CPU 회귀 검사

아래 검사는 합성 자료를 사용하며 모델 다운로드나 GPU 학습을 실행하지 않는다. 장애 시험은 임시 폴더에서 프로세스 종료, 저장 중단, 메모리 오류와 재개를 검증한다.

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
python -m pytest tests/test_followup*.py tests/test_inspection*.py tests/test_xai_queue.py tests/test_vlm_batching.py -q
```

셸이 와일드카드를 확장하지 않으면 해당 테스트 파일을 명시하거나 `python scripts/test_followup_cpu.py`를 실행한다. Grad-CAM의 GPU 실행 검사는 실제 학습이 끝난 뒤 별도로 수행한다.
