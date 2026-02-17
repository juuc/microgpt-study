# microGPT에서 현대 GPT로 — 발전 지도

> **핵심 알고리즘은 동일. 차이는 구조 개선 + 학습 기법 + Post-Training + 추론 최적화.**

---

## 스케일 비교

| 모델 | n_embd | n_head | n_layer | 파라미터 수 |
|------|--------|--------|---------|------------|
| microGPT | 16 | 4 | 1 | 4,785 |
| GPT-2 | 768 | 12 | 12 | 117M |
| GPT-3 | 12288 | 96 | 96 | 175B |
| Llama 3 405B | 16384 | 128 | 126 | 405B |

---

## 1. 구조 개선

### 위치 임베딩: 절대 -> RoPE

| 기법 | 설명 | 모델 |
|------|------|------|
| 절대 위치 (microGPT) | 위치마다 고정 벡터. 학습 길이 초과 불가 | GPT-2 |
| **RoPE** | 벡터를 위치에 따라 회전. 상대 거리가 내적에 자연 반영 | Llama, GPT-4 |
| ALiBi | 거리에 비례한 페널티를 attention에 직접 추가 | Bloom |

> 자세한 설명: [[RoPE]]

### Attention 헤드: 1:1:1 -> GQA

```
microGPT: Q 4헤드, K 4헤드, V 4헤드 (1:1:1)
GQA:      Q 32헤드, K 8헤드, V 8헤드 (4:1:1) <- KV Cache 메모리 75% 절약
MQA:      Q 32헤드, K 1헤드, V 1헤드 (32:1:1)
```

### 활성화 함수: ReLU -> SwiGLU

| 기법 | 특징 |
|------|------|
| ReLU (microGPT) | 음수면 0. "죽은 뉴런" 문제 |
| GeLU | 부드러운 ReLU. GPT-2/3 |
| SiLU (Swish) | x * sigmoid(x). Llama |
| **SwiGLU** | MLP에 게이팅 추가. Llama 3. 성능 향상 확인 |

### Layer 깊이: 1 -> 100+

```
Layer 1:   "바로 앞 글자가 뭐지?" 수준
Layer 12:  "이 문장의 주어가 뭐지?" 수준
Layer 48:  "이 문단의 논리적 흐름이 뭐지?" 수준
Layer 96+: "이 글의 전체 맥락에서 이 단어의 의미는?" 수준
```

앞쪽 = 문법/표면, 중간 = 의미론, 뒤쪽 = 태스크 추론

### 정규화

```
GPT-2 (Post-Norm): x -> Attention -> LayerNorm -> MLP -> LayerNorm
현대 (Pre-Norm):   x -> RMSNorm -> Attention -> x -> RMSNorm -> MLP
```

microGPT는 이미 Pre-Norm + RMSNorm으로 현대적.

---

## 2. 학습 기법 (microGPT에 없는 것들)

| 기법 | 설명 |
|------|------|
| 배치 학습 (Batch) | 문서 수천 개를 동시에 (GPU 병렬) |
| Mixed Precision | FP16/BF16으로 계산, 메모리와 속도 2배 절약 |
| Gradient Accumulation | 작은 배치 여러 번 gradient 합산 -> 큰 배치 효과 |
| Learning Rate Warmup | lr을 0에서 서서히 올림 -> 초기 안정화 |
| Cosine Decay | 선형 대신 코사인 곡선으로 lr 감소 |
| Weight Decay | 파라미터가 너무 커지는 것 방지 |

---

## 3. Post-Training (가장 큰 차이)

```
Pre-training (microGPT가 하는 것):
  인터넷 텍스트 수조 토큰 -> "다음 토큰 예측"
  -> 그럴듯한 텍스트 생성 (대화 능력 없음)

SFT (Supervised Fine-Tuning):
  사람이 만든 "질문-답변" 쌍으로 추가 학습
  -> 질문에 답변하는 형태를 배움

RLHF / DPO (강화학습):
  사람이 "이 답변이 더 좋다" 피드백
  -> 유해하지 않고, 유용하고, 정직한 답변으로 조정
```

---

## 4. 추론 최적화

| 기법 | 설명 |
|------|------|
| KV Cache | 과거 k, v 재계산 않고 캐시 (microGPT도 함!) |
| Speculative Decoding | 작은 모델이 먼저 예측 -> 큰 모델이 검증 -> 2-3배 속도 |
| Quantization | FP32 -> INT8/INT4 압축. 메모리 4-8배 절약 |
| Continuous Batching | 여러 사용자 요청 동시 처리 |

---

## 발전 지도

```
microGPT (200줄)
    |
    |-- 구조: RoPE, GQA, SwiGLU, 100+ layers
    |-- 학습: Batch, Mixed Precision, Cosine Decay
    |-- Post-Training: SFT + RLHF/DPO
    |-- 추론: Quantization, Speculative Decoding
    |
    v
ChatGPT / Claude (수천억 파라미터)
```

**핵심 알고리즘은 동일:** 임베딩 -> Attention -> MLP -> 다음 토큰 확률 -> 샘플링
