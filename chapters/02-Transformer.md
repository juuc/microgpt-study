# Chapter 2: Transformer — 어텐션과 MLP

> 핵심 질문: **토큰들이 어떻게 서로 "대화"하는가?**

---

## 전체 흐름

```
토큰 'n' (pos=3)                    ← 변하는 것 (입력)
    |
    v wte + wpe + rmsnorm           ← wte, wpe는 고정 (학습됨)
    |
    x = [16차원 벡터]                ← 변하는 것 (입력에서 계산됨)
    |
    |-- x wq -> q                    ← wq 고정, q는 매번 새로 계산
    |-- x wk -> k -> keys에 저장      ← wk 고정, k는 매번 새로 계산
    |-- x wv -> v -> values에 저장    ← wv 고정, v는 매번 새로 계산
    |
    v q.k -> softmax -> sigma(w x v)       ← 전부 이번 입력에서 계산된 값들
    |
    v x wo -> [16]                   ← wo 고정
    + x_residual
    |
    v x fc1 -> relu -> x fc2         ← fc1, fc2 고정
    + x_residual
    |
    v x lm_head -> [27] -> softmax   ← lm_head 고정
    |
    v "다음 토큰 확률"               ← 변하는 것 (출력)
```

---

## 1. 임베딩: 토큰을 벡터로

```python
tok_emb = state_dict['wte'][token_id]  # "이 토큰이 뭐야?" -> 16차원
pos_emb = state_dict['wpe'][pos_id]    # "몇 번째야?" -> 16차원
x = [t + p for t, p in zip(tok_emb, pos_emb)]
x = rmsnorm(x)
```

---

## 2. Attention: 토큰 간 정보 수집

### Q, K, V 생성

```python
q = linear(x, attn_wq)   # "뭘 찾는가"
k = linear(x, attn_wk)   # "뭘 갖고 있는가"
v = linear(x, attn_wv)   # "뭘 공유하는가"
```

**처음에는 Q, K, V 사이에 의미 차이가 없다.** 모두 랜덤 행렬 x 같은 입력. 학습 중 구조적 비대칭(이후 연산에서 다른 위치)으로 인해 gradient가 다르게 흘러들어가면서 **자연스럽게 역할이 분화**된다.

> 자세한 설명: [[QKV-분화]]

### 4개 헤드로 분할

16차원을 4등분하여 4가지 관점 확보. head_dim=4는 의미 있는 내적의 최소 크기.

> 왜 4개인가: [[Multi-Head-왜-4개]]

### 어텐션 계산

```python
attn_logits = [sum(q_h[j] * k_h[t][j] ...) / sqrt(head_dim) for t in ...]
attn_weights = softmax(attn_logits)
head_out = [sum(attn_weights[t] * v_h[t][j] ...) for j in ...]
```

- `q[j]` — 인덱스 1개: **현재 토큰 하나**
- `k[t][j]` — 인덱스 2개: **과거 t번째 토큰**
- 하나의 q가 모든 과거 k와 비교 = "이전 모든 토큰을 고려"

> 숫자 추적: [[Attention-계산과정]]

### 헤드 통합 — attn_wo

4개 헤드 결과를 이어붙인 후 `wo`로 통합. wo가 없으면 헤드 간 발견을 결합한 추론이 불가능.

### 잔차 연결

```python
x = [a + b for a, b in zip(x, x_residual)]
```

> 왜 필요한가: [[잔차-연결]]

---

## 3. MLP: 수집한 정보로 판단

```python
x = linear(x, mlp_fc1)           # 16 -> 64 (확장)
x = [xi.relu() for xi in x]      # 비선형 활성화 (조건 판단)
x = linear(x, mlp_fc2)           # 64 -> 16 (축소)
```

**Attention과 MLP는 근본적으로 다른 연산:**
- Attention: 토큰들 **사이** — "어디서 가져올까" (선택)
- MLP: 각 토큰 **내부** — "뭘 의미하는가" (판단)

> 상호보완 관계: [[MLP-vs-Attention]]

---

## 4. 최종 출력

```python
logits = linear(x, state_dict['lm_head'])  # [16] -> [27]
```

27 = 알파벳 26 + BOS 1. softmax를 거치면 다음 토큰의 확률 분포.

---

## 관련 Deep Dives

- [[Linear-함수와-파라미터]] — linear()과 state_dict의 출처
- [[QKV-분화]] — Q, K, V가 어떻게 서로 다른 역할을 갖게 되는가
- [[Attention-계산과정]] — 숫자로 추적하는 어텐션
- [[Multi-Head-왜-4개]] — 헤드 수와 head_dim의 트레이드오프
- [[MLP-vs-Attention]] — 왜 둘 다 필요한가
- [[잔차-연결]] — gradient 고속도로
