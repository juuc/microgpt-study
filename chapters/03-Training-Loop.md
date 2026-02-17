# Chapter 3: Training Loop — 학습의 반복

> 핵심 질문: **loss를 줄이려면 파라미터를 어떻게 바꿔야 하는가?**

---

## 학습 = 추론 + 2가지 추가

```
추론:     입력 -> gpt() -> 확률 -> 샘플링 -> 다음 토큰 생성
학습:     입력 -> gpt() -> 확률 -> loss 계산 -> backward -> 파라미터 업데이트
                         |
                     여기까지 동일
```

---

## 전체 학습 한 스텝

### 1. 토큰화

```python
tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
```

`"anna"` -> `[26, 0, 13, 13, 0, 26]`

양쪽 BOS:
- 앞 BOS: "이름이 시작된다" 신호
- 뒤 BOS: "이름이 끝났다" 신호 (모델이 언제 멈출지 학습)

### 2. Forward Pass — 예측과 손실 계산

```python
for pos_id in range(n):    # "anna"면 5번
    token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
    logits = gpt(token_id, pos_id, keys, values)
    probs = softmax(logits)
    loss_t = -probs[target_id].log()   # 정답 토큰의 확률에 -log
```

| 입력 | 정답 | 모델 예측 P(정답) | loss |
|------|------|-------------------|------|
| BOS | 'a' | 0.03 | -log(0.03) = 3.51 |
| 'a' | 'n' | 0.08 | -log(0.08) = 2.53 |
| 'n' | 'n' | 0.12 | -log(0.12) = 2.12 |
| 'n' | 'a' | 0.06 | -log(0.06) = 2.81 |
| 'a' | BOS | 0.04 | -log(0.04) = 3.22 |

`-log(확률)`이 loss인 이유:
- 확률 1.0 -> loss 0.0 (완벽)
- 확률 0.5 -> loss 0.69
- 확률 0.01 -> loss 4.61 (거의 틀림)

### 3. Backward — 미분

```python
loss.backward()
```

이 한 줄이 [[01-Autograd|Autograd]]를 작동시킨다. 계산 그래프를 역방향으로 타고 올라가며 **4,785개 파라미터 전부의 .grad를 채움.**

> 자세한 설명: [[Backward-역전파]]

### 4. Adam Optimizer — 파라미터 업데이트

```python
lr_t = learning_rate * (1 - step / num_steps)  # 학습률 선형 감소
```

처음엔 크게 이동(0.01), 마지막엔 미세 조정(~0).

```python
m[i] = beta1 * m[i] + (1 - beta1) * p.grad        # 모멘텀 (방향)
v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2    # 속도 (크기)
p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)  # 업데이트
p.grad = 0                                          # 리셋
```

**왜 Adam인가? (단순 SGD 대비)**

| 요소 | 역할 | 비유 |
|------|------|------|
| `m` (모멘텀) | gradient 방향의 이동평균 | 공의 **관성** — 진동 상쇄 |
| `v` (속도) | gradient 크기의 이동평균 | **적응형 보폭** — 크면 줄임 |

---

## 학습 결과

```
step    1 / 1000 | loss 3.30   <- 랜덤 (27개 중 찍기)
step  500 / 1000 | loss 2.51
step 1000 / 1000 | loss 2.37   <- 패턴 학습 완료
```

1000번 반복하며:
- wq, wk가 적절한 "열쇠-자물쇠" 관계로 진화
- MLP가 이름 패턴을 감지하는 조건 분기 학습
- 임베딩이 비슷한 글자를 가까운 벡터로 배치

---

## 관련 Deep Dives

- [[Backward-역전파]] — gradient가 아키텍처를 관통하는 경로
- [[학습-vs-추론]] — 학습 때 변하는 것 vs 추론 때 고정된 것
