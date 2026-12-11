# 표정 분류 모델 (happy · sad · normal) — YOLO11n-cls Fine-tuning

미리 학습된 `yolo11n-cls.pt` 를 직접 모은 표정 사진으로 Fine-tuning 해서 3가지 표정을 분류했다.

## 환경

| 항목 | 값 |
|---|---|
| GPU | NVIDIA GeForce GTX 1060 3GB |
| PyTorch | 2.14.1+cu126 |
| Ultralytics | 8.4.233 |
| 공통 설정 | `imgsz=256` · `seed=0` · `device=0` |

## 1. 데이터

Pexels 에서 표정별로 수집 → 얼굴이 안 보이거나 표정이 애매한 사진 제거 → 클래스 사이 중복 5건 정리 (해시 비교로 확인).
얼굴 사진의 초상권 때문에 데이터셋은 저장소에 올리지 않았다.

| 클래스 | train | val | test |
|---|---|---|---|
| happy | 100 | 20 | 20 |
| sad | 100 | 20 | 20 |
| normal | 100 | 20 | 20 |
| 합계 | 300 | 60 | 60 |

## 2. 3회 실험 비교

한 번에 변수 하나만 바꿨다. exp2 와 exp3 는 둘 다 exp1 과 비교한다.

| 실험 | 바꾼 것 | epochs | batch | best epoch | best val acc | val loss 최저 (epoch) | 학습 시간 | test acc |
|---|---|---|---|---|---|---|---|---|
| exp1 | 기준선 | 30 | 16 | 24 | 0.800 | 0.776 (19) | 약 12분 | 0.817 |
| **exp2** | epochs | **50** | 16 | 28 | **0.833** | **0.529 (28)** | 약 32분 | **0.817** |
| exp3 | batch | 30 | **120** | 27 | 0.800 | 0.852 (3) | 약 15분 | 0.700 |

> exp3 는 처음에 exp1 로 실행했는데 코드에 `batch=-16` 오타가 있었다. Ultralytics 는 batch 가 1보다 작으면 AutoBatch 를 쓰기 때문에 실제로는 batch 120 으로 학습됐다. 조건이 계획한 exp3 와 같아서 exp3 로 사용했다.

## 3. 최종 모델 선택 (val 기준, test 보기 전에 결정)

**exp2** (`runs/classify/exp2/weights/best.pt`, 28 epoch)

- val loss 최저값이 세 실험 중 가장 낮다 (0.529).
- best val acc (0.833) 도 같은 28 epoch 에서 나와서, `best.pt` 가 정확도와 loss 모두 가장 좋은 시점이다.

## 4. 그래프 해석

### 학습 곡선

| exp1 | exp2 | exp3 |
|---|---|---|
| ![](results/exp1/results.png) | ![](results/exp2/results.png) | ![](results/exp3/results.png) |

- **과적합**: 세 실험 모두 마지막 train loss 는 0.04 근처인데 val loss 는 0.9~1.1 이다. train 300장은 거의 외웠지만 처음 보는 사진에서는 그만큼 못 한다.
- **batch**: batch 16 은 epoch 당 업데이트 19번, batch 120 은 3번이다. 1 epoch 정확도가 0.53 대 0.32 로 batch 16 이 훨씬 빨리 배웠다. batch 120 모델은 val 에서 0.800 이었지만 test 에서 0.700 으로 가장 크게 떨어졌다.
- **epochs**: 30 → 50 으로 늘린 exp2 는 val 에서 2장 더 맞혔지만 test 에서는 exp1 과 같았다 (둘 다 49/60). 시간은 2.5배 들었다.
- **학습률 (lr)**: exp1 과 exp2 는 처음 30 epoch 설정이 같아도 곡선이 다르다. 학습률이 전체 epochs 에 맞춰 줄어들기 때문에, epochs=50 인 exp2 는 같은 시점의 학습률이 더 높다.

![TensorBoard — exp1~3 accuracy · lr](tensorboard.png)

### 혼동행렬 (exp2 · test)

![](results/test_exp2/confusion_matrix.png)

| 정답 \ 예측 | happy | normal | sad | 맞힌 비율 |
|---|---|---|---|---|
| happy | **20** | 0 | 0 | 100% |
| normal | 1 | **12** | 7 | 60% |
| sad | 1 | 2 | **17** | 85% |

- 가장 많이 헷갈린 쌍: **정답 normal → 예측 sad (7장)**
- 반대 방향(sad → normal)은 2장뿐이다. 애매한 표정이면 sad 로 기우는 경향이 있다.
- happy 는 입꼬리처럼 뚜렷한 특징이 있어 모두 맞혔다. normal 과 sad 는 입꼬리가 평평하거나 내려가 있어서 경계가 흐리다.

## 5. 회고

**다음에 바꿔볼 것: normal 과 sad 데이터 늘리기**

- 이유: test 혼동행렬에서 정답 normal 을 sad 로 7장 틀렸다 (normal 정확도 60%). 정확도를 높이려면 두 표정의 차이를 더 많이 보여줘야 한다.
- 방법: 정면 무표정(증명사진 같은) normal 사진을 더 모으고, sad 폴더에서 무표정에 가까운 애매한 사진은 뺀다. 클래스별 수량은 계속 같게 맞춘다.
- 확인: 같은 설정(exp1 조건)으로 다시 학습해서 혼동행렬의 normal → sad 칸이 줄어드는지 본다.

## 파일

| 파일 | 내용 |
|---|---|
| `train.py` | 학습 코드 (`epochs` · `batch` · `name` 만 바꿔서 exp1~3 실행) |
| `test.py` | 3개 `best.pt` 를 test 로 평가 |
| `results/expN/` | 실험별 학습 곡선 · val 혼동행렬 |
| `results/test_exp2/` | 최종 모델의 test 혼동행렬 |
