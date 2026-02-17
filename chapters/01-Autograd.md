# Chapter 1: Autograd — 자동 미분 엔진

> 핵심 질문: **"파라미터 w를 0.01 키우면 loss가 얼마나 변하는가?"** — 이 답이 `w.grad`

---

## Value 클래스 — 계산 그래프의 노드

```python
class Value:
    def __init__(self, data, children=(), local_grads=()):
        self.data = data                # 실제 숫자값 (순전파 결과)
        self.grad = 0                   # 이 값이 변하면 loss가 얼마나 변하는가
        self._children = children       # 이 값을 만든 입력들
        self._local_grads = local_grads # 입력 각각에 대한 편미분값
```

**핵심 아이디어: 모든 연산이 "누가 나를 만들었는지"를 기억한다.**

---

## 연산별 미분 규칙

| 연산 | 코드 | local_grad | 의미 |
|------|------|------------|------|
| 덧셈 `a+b` | `Value(a+b, (a,b), (1,1))` | 1, 1 | 한쪽이 1 늘면 결과도 1 늘어남 |
| 곱셈 `a*b` | `Value(a*b, (a,b), (b,a))` | b, a | 교차 규칙 — a의 영향 = b의 크기 |
| 거듭제곱 `a^n` | local_grad = `n*a^(n-1)` | 거듭제곱 미분 | |
| log `log(a)` | local_grad = `1/a` | | |
| exp `exp(a)` | local_grad = `exp(a)` | 자기 자신이 미분값 | |
| ReLU `max(0,a)` | local_grad = `1 if a>0 else 0` | 양수면 통과, 음수면 차단 | |

---

## backward() — 체인 룰의 구현

이 함수가 **전체 microgpt에서 가장 중요한 부분**:

```python
def backward(self):
    # 1단계: 위상 정렬 (자식이 부모보다 앞에 오도록)
    topo = []
    visited = set()
    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._children:
                build_topo(child)
            topo.append(v)
    build_topo(self)

    # 2단계: 역방향으로 gradient 전파
    self.grad = 1                    # 시작점: d(loss)/d(loss) = 1
    for v in reversed(topo):
        for child, local_grad in zip(v._children, v._local_grads):
            child.grad += local_grad * v.grad   # ★ 체인 룰 ★
```

### 체인 룰 한 문장

```
child.grad += local_grad × parent.grad

"내가 변하면 loss가 얼마나 변하나?"
= "내가 변하면 부모가 얼마나 변하나?" × "부모가 변하면 loss가 얼마나 변하나?"
```

### `+=`인 이유

한 값이 여러 곳에서 사용되면 각 경로의 gradient를 **합산**해야 한다.

```
loss = (a * b) + (a * c)

a.grad = b (a*b 경로) + c (a*c 경로)
```

---

## 관련 Deep Dives

- [[Backward-역전파]] — microgpt 전체 아키텍처에서 gradient가 흐르는 경로
