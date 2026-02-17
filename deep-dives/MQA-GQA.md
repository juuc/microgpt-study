# MQA & GQA — K, V 헤드 공유

> **Q는 헤드마다 독립, K와 V는 여러 헤드가 공유. KV Cache 메모리를 대폭 절약.**

---

## microGPT의 방식: 모든 헤드가 독립

```python
q = linear(x, attn_wq)   # 16차원 → 4헤드 x 4차원
k = linear(x, attn_wk)   # 16차원 → 4헤드 x 4차원
v = linear(x, attn_wv)   # 16차원 → 4헤드 x 4차원
```

```
Q: 헤드0[q0-q3]  헤드1[q4-q7]  헤드2[q8-q11]  헤드3[q12-q15]
K: 헤드0[k0-k3]  헤드1[k4-k7]  헤드2[k8-k11]  헤드3[k12-k15]
V: 헤드0[v0-v3]  헤드1[v4-v7]  헤드2[v8-v11]  헤드3[v12-v15]
```

Q, K, V 모두 4개 헤드. **1:1:1 대응.**

---

## 문제: KV Cache가 메모리를 잡아먹는다

[[KV-Cache]]에서 봤듯이, 추론 시 k와 v는 매 토큰마다 누적:

```
Llama 70B 기준:
  n_head = 64, head_dim = 128, n_layer = 80

  토큰 1개당 KV Cache:
  = 2(k,v) x 64(헤드) x 128(차원) x 80(레이어) x 2바이트(BF16)
  = 2.6 MB

  128K 토큰 컨텍스트:
  = 128,000 x 2.6 MB = 333 GB  ← 파라미터(140GB)보다 큼!
```

**KV Cache가 모델 자체보다 메모리를 더 먹는 상황.**

---

## MQA (Multi-Query Attention): K, V를 1개 헤드로

```
Q: 헤드0[...]  헤드1[...]  헤드2[...]  헤드3[...]   ← 4개 (독립)
K: ──────────── 1개 공유 ────────────────            ← 1개
V: ──────────── 1개 공유 ────────────────            ← 1개
```

**모든 Q 헤드가 동일한 K, V를 참조.**

### 어떻게 동작하는가?

```python
# 기존 (MHA: Multi-Head Attention)
q = linear(x, wq)   # 16 → 16 (4헤드 x 4차원)
k = linear(x, wk)   # 16 → 16 (4헤드 x 4차원)
v = linear(x, wv)   # 16 → 16 (4헤드 x 4차원)

# MQA
q = linear(x, wq)   # 16 → 16 (4헤드 x 4차원)  ← 그대로
k = linear(x, wk)   # 16 → 4  (1헤드 x 4차원)  ← 축소!
v = linear(x, wv)   # 16 → 4  (1헤드 x 4차원)  ← 축소!
```

Attention 계산 시:

```
헤드0: q_h0 . k_shared → softmax → sum(w x v_shared)
헤드1: q_h1 . k_shared → softmax → sum(w x v_shared)  ← 같은 k, v
헤드2: q_h2 . k_shared → softmax → sum(w x v_shared)  ← 같은 k, v
헤드3: q_h3 . k_shared → softmax → sum(w x v_shared)  ← 같은 k, v
```

**각 헤드는 다른 q로 "다른 질문"을 하지만, 참조하는 k, v는 동일.**

### 왜 동작하는가?

핵심 통찰: **"어디를 볼까"의 다양성은 Q가 담당하고, K와 V의 다양성은 덜 중요하다.**

```
비유:
  4명이 같은 도서관(K, V)을 방문하지만
  각자 다른 관심사(Q)로 다른 책을 고름
  → 도서관이 1개여도 4가지 관점의 정보 수집 가능
```

실험적으로: MQA는 MHA 대비 성능 손실이 매우 작음 (1-2%).

### KV Cache 절약 효과

```
MHA: K 64헤드 + V 64헤드 = 128헤드분 캐시
MQA: K 1헤드 + V 1헤드 = 2헤드분 캐시

→ 64배 메모리 절약!
```

---

## GQA (Grouped Query Attention): 중간 지점

MQA는 너무 극단적 → 성능 손실 우려. GQA는 절충안:

```
MHA (기존):  Q 32헤드, K 32헤드, V 32헤드  (1:1:1)
GQA:         Q 32헤드, K 8헤드,  V 8헤드   (4:1:1)
MQA (극단): Q 32헤드, K 1헤드,  V 1헤드   (32:1:1)
```

GQA에서는 Q 4개가 K, V 1개를 공유하는 **그룹**을 형성:

```
그룹1: Q헤드0,1,2,3   → K헤드0, V헤드0 공유
그룹2: Q헤드4,5,6,7   → K헤드1, V헤드1 공유
그룹3: Q헤드8,9,10,11 → K헤드2, V헤드2 공유
...
그룹8: Q헤드28-31     → K헤드7, V헤드7 공유
```

### KV Cache 절약

```
MHA: 32헤드분 → 100%
GQA: 8헤드분  → 25%    ← 75% 절약
MQA: 1헤드분  → 3%     ← 97% 절약
```

---

## 실제 사용 현황

| 모델 | 방식 | Q 헤드 | KV 헤드 |
|------|------|--------|---------|
| GPT-2 | MHA | 12 | 12 |
| PaLM | MQA | 16 | 1 |
| Llama 2 70B | GQA | 64 | 8 |
| Llama 3 405B | GQA | 128 | 8 |

**GQA가 현재 표준.** MQA만큼 극단적이지 않으면서 충분한 메모리 절약.

---

## microGPT에서 GQA를 적용한다면

```python
# 기존
state_dict['layer0.attn_wq'] = matrix(16, 16)   # Q: 4헤드
state_dict['layer0.attn_wk'] = matrix(16, 16)   # K: 4헤드
state_dict['layer0.attn_wv'] = matrix(16, 16)   # V: 4헤드

# GQA (Q 4헤드, KV 2헤드)
state_dict['layer0.attn_wq'] = matrix(16, 16)   # Q: 4헤드 (그대로)
state_dict['layer0.attn_wk'] = matrix(8, 16)    # K: 2헤드 (절반!)
state_dict['layer0.attn_wv'] = matrix(8, 16)    # V: 2헤드 (절반!)

# Q헤드0,1 → K헤드0, V헤드0 공유
# Q헤드2,3 → K헤드1, V헤드1 공유
```

파라미터 수와 KV Cache 모두 줄어듦. 성능은 거의 동일.

---

## 핵심 통찰

> **Q의 다양성이 Attention의 품질을 결정한다. K, V는 공유해도 Q가 다른 "질문"을 하면 다른 정보를 추출할 수 있다.**

이것은 [[QKV-분화]]에서 배운 것과 연결됨: Q는 "검색어", K는 "라벨", V는 "내용물". 검색어만 다양하면 같은 도서관에서도 다양한 책을 찾을 수 있다.
