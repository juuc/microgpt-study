# Backward — 역전파

> **계산 그래프를 역순회하며 "각 파라미터가 loss에 미치는 영향"을 자동 계산**

---

## 가장 간단한 예시

```python
a = Value(2.0)
b = Value(3.0)
c = a * b         # 6.0
loss = c + 1      # 7.0
```

```
a(2.0) --+
         +-- c = a*b (6.0) ---- loss = c+1 (7.0)
b(3.0) --+
```

### backward 진행

```
1. loss.grad = 1                  "loss가 변하면 loss가 변한다"
2. c.grad += 1 x 1 = 1           덧셈의 local_grad = 1
3. a.grad += b x c.grad = 3x1 = 3   곱셈: local_grad = 상대방 값
   b.grad += a x c.grad = 2x1 = 2
```

검증: a를 2.0 -> 2.01로 키우면 loss는 7.0 -> 7.03. 변화량 0.03/0.01 = **3.0** OK

---

## 값이 두 곳에서 사용되는 예시

```python
a = Value(2.0)
b = Value(3.0)
c = a * b          # 6.0
d = c + a           # 8.0    <- a가 두 번 사용!
loss = d * 0.5      # 4.0
```

### backward

| 단계 | v | child | local_grad | v.grad | child.grad += |
|------|---|-------|------------|--------|---------------|
| 1 | loss | d | 0.5 | 1 | d: 0.5 |
| 2 | d | c | 1 | 0.5 | c: 0.5 |
| 2 | d | a | 1 | 0.5 | a: **0.5** (1차) |
| 3 | c | a | b=3.0 | 0.5 | a: 0.5 + **1.5** = **2.0** (2차) |
| 3 | c | b | a=2.0 | 0.5 | b: 1.0 |

**`+=`가 중요한 이유:** a가 두 곳에서 사용 -> gradient가 두 경로에서 누적.

---

## microgpt에서 gradient가 흐르는 경로

```
loss                              grad = 1
 |
-log(probs[정답])                  grad = -1/probs[정답]
 |
softmax(logits)                    grad = softmax의 미분
 |
logits = linear(x, lm_head)       grad -> lm_head, x 전파
 |
x = mlp(x) + x_residual           grad -> fc2, fc1 전파
 |                                        + 잔차로 직통 전파 (x1)
x = attn(x) + x_residual          grad -> wo 전파
 |                                        + 잔차로 직통 전파 (x1)
sigma(weight x v)                   grad -> v 쪽, weight 쪽 분기
 |
softmax(q.k)                       grad -> q 쪽, k 쪽 분기
 |              |
q=linear(x,wq)  k=linear(x,wk)
 |        |      |        |
 x       wq *   x       wk *     <- 여기까지 도달!
```

잔차 연결이 **gradient 고속도로** 역할: 아무리 깊어도 직통 경로(x1)로 gradient 생존.

---

## gradient가 "의미하는 것"

```
wq[3][7].grad = -0.02
-> "이 값을 0.01 키우면 loss가 0.0002 줄어든다"
-> Adam이 이 방향으로 업데이트

wk[5][2].grad = +0.05
-> "이 값을 키우면 loss가 늘어난다"
-> Adam이 반대 방향으로 업데이트
```

---

## 규모

```
간단한 예시:  노드 4개,    파라미터 2개
microgpt:    노드 수천 개, 파라미터 4,785개
ChatGPT:     노드 수조 개, 파라미터 수천억 개
```

전부 `child.grad += local_grad x parent.grad` 이 한 줄의 반복.

---

## 한 줄 요약

```
Forward:  입력 -> 연산 -> ... -> loss    (값을 계산하며 "누가 만들었는지" 기록)
Backward: loss -> ... -> 연산 -> 파라미터  (기록을 거꾸로 타며 "영향력" 전파)
```

**Forward = "답을 구하는 과정", Backward = "어디를 고쳐야 하는지 알아내는 과정"**
