# Linear 함수와 파라미터

> **linear()은 행렬-벡터 곱셈. state_dict가 모든 파라미터의 출처.**

---

## linear 함수

```python
def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]
```

w의 각 행과 x를 내적. **행 수 = 출력 차원:**

```
linear([16차원 벡터], [64x16 행렬]) -> [64차원 벡터]
linear([16차원 벡터], [27x16 행렬]) -> [27차원 벡터]
```

### 구체적 예시

x = [x0, x1, x2] (3차원), w = 2x3 행렬:

```
행 0: w00*x0 + w01*x1 + w02*x2 = y0
행 1: w10*x0 + w11*x1 + w12*x2 = y1

결과: [y0, y1] (2차원)
```

---

## state_dict — 모든 파라미터의 출처

```python
matrix = lambda nout, nin, std=0.08: [[Value(random.gauss(0, std)) ...]]

state_dict = {
    # --- 임베딩 ---
    'wte':             27x16,   # 토큰 임베딩 (27개 토큰 x 16차원)
    'wpe':             16x16,   # 위치 임베딩 (16개 위치 x 16차원)

    # --- Attention (layer 0) ---
    'layer0.attn_wq':  16x16,   # Query 변환
    'layer0.attn_wk':  16x16,   # Key 변환
    'layer0.attn_wv':  16x16,   # Value 변환
    'layer0.attn_wo':  16x16,   # 출력 변환 (헤드 통합)

    # --- MLP (layer 0) ---
    'layer0.mlp_fc1':  64x16,   # 확장 (16->64)
    'layer0.mlp_fc2':  16x64,   # 축소 (64->16)

    # --- 출력 ---
    'lm_head':         27x16,   # 로짓 출력 (16->27)
}
```

---

## gpt() 안에서 linear가 호출되는 7번

| 번호 | 호출 | 크기 변환 | 역할 |
|------|------|-----------|------|
| 1 | `linear(x, attn_wq)` | 16->16 | Q 생성 |
| 2 | `linear(x, attn_wk)` | 16->16 | K 생성 |
| 3 | `linear(x, attn_wv)` | 16->16 | V 생성 |
| 4 | `linear(x_attn, attn_wo)` | 16->16 | 헤드 통합 |
| 5 | `linear(x, mlp_fc1)` | 16->64 | MLP 확장 |
| 6 | `linear(x, mlp_fc2)` | 64->16 | MLP 축소 |
| 7 | `linear(x, lm_head)` | 16->27 | 최종 출력 |

---

## 총 파라미터 수

```python
params = [p for mat in state_dict.values() for row in mat for p in row]
# len(params) = 4785
```

모두 작은 랜덤 가우시안 값으로 시작. 학습을 통해 의미 있는 값으로 변해감.
