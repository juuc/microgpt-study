# Chapter 4: Inference — 텍스트 생성

> 핵심 질문: **학습된 모델이 어떻게 새로운 이름을 만드는가?**

---

## 전체 코드

```python
temperature = 0.5

for sample_idx in range(20):
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    token_id = BOS
    sample = []

    for pos_id in range(block_size):
        logits = gpt(token_id, pos_id, keys, values)
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size),
                                  weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])

    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
```

---

## 자기회귀(Autoregressive) 생성

**모델이 생성한 토큰이 다음 입력이 된다:**

```
step 0: 입력 BOS   -> 생성 'a'
step 1: 입력 'a'   -> 생성 'n'    (keys에 k_BOS, k_a 저장됨)
step 2: 입력 'n'   -> 생성 'n'    (keys에 k_BOS, k_a, k_n 저장됨)
step 3: 입력 'n'   -> 생성 'a'
step 4: 입력 'a'   -> 생성 BOS    <- 종료!

결과: "anna"
```

**"hello"를 생성하려면 gpt()는 6번 호출 필요** — 5글자 + BOS 종료 신호 생성 1번.

---

## Temperature — 창의성 조절기

```python
probs = softmax([l / temperature for l in logits])
```

나누기를 하면 logit 차이가 증폭됨:

| temperature | 효과 | 결과 |
|-------------|------|------|
| 1.0 | 원래 분포 그대로 | 다양한 결과 |
| 0.5 | 차이 2배 증폭 | 1등에 집중 |
| 0.1 | 차이 10배 증폭 | 거의 항상 같은 결과 |
| 0.01 | 사실상 argmax | 완전히 결정적 |

---

## 샘플링 vs argmax

```python
token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
```

argmax가 아닌 **확률적 선택** -> 같은 모델이라도 매번 다른 이름 생성.
이것이 LLM이 같은 질문에 다른 답을 하는 원리.

---

## KV Cache — k, v는 늘어나고 q는 안 늘어남

```python
keys[li].append(k)    # 매 토큰마다 k를 누적 저장
values[li].append(v)  # 매 토큰마다 v를 누적 저장
```

| pos | q | keys 길이 | values 길이 |
|-----|---|-----------|-------------|
| 0 | 1개 (현재만) | 1 | 1 |
| 1 | 1개 (현재만) | 2 | 2 |
| 5 | 1개 (현재만) | 6 | 6 |

**주의:** 현재 토큰의 k도 append된 후 attention이 계산됨. pos=5에서 attn_weights 길이 = 6 (자기 자신 포함).

> 자세한 설명: [[KV-Cache]]

---

## 추론 중 고정된 것 vs 변하는 것

| 고정 (학습됨) | 변하는 것 (매번 새로 계산) |
|--------------|--------------------------|
| wq, wk, wv, wo | q, k, v |
| fc1, fc2 | MLP 중간값 |
| wte, wpe | x (임베딩 결과) |
| lm_head | logits, probs |

> 자세한 설명: [[학습-vs-추론]]

---

## "환각(Hallucination)"의 원리

생성된 이름이 실제 존재하는지는 모델이 모른다. 모델이 학습한 것은 **"이름의 통계적 패턴"**이지 **"실제 이름 목록"**이 아니다. ChatGPT가 그럴듯하지만 거짓인 정보를 생성하는 것과 동일한 메커니즘.

---

## 퀴즈로 확인

- [[추론-퀴즈]]
