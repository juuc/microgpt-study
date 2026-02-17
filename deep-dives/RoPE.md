# RoPE (Rotary Position Embedding)

> **위치 정보를 벡터 "회전"으로 인코딩. 상대 거리가 내적에 자연스럽게 반영됨.**

---

## microGPT의 문제: 절대 위치 임베딩

```python
pos_emb = state_dict['wpe'][pos_id]   # 위치 3 = 고정 벡터 하나
x = tok_emb + pos_emb
```

문제점:
1. **고정 길이:** `block_size=16`을 넘으면 동작 불가 (wpe[17]이 없음)
2. **절대 위치:** "위치 3"과 "위치 7"의 관계를 직접 학습해야 함
3. **거리 무시:** "4칸 떨어진 토큰"이라는 상대적 정보가 없음

---

## RoPE의 핵심 아이디어

**위치 정보를 "더하기"가 아닌 "회전"으로 넣는다.**

### 2차원에서의 직관

q 벡터가 2차원 [q0, q1]이라 하면, 위치 p에서:

```
q_rotated = [q0 * cos(p*theta) - q1 * sin(p*theta),
             q0 * sin(p*theta) + q1 * cos(p*theta)]
```

이건 2D 평면에서 벡터를 **각도 p*theta만큼 회전**시키는 것.

```
위치 0: 회전 0도   (원래 방향)
위치 1: 회전 theta도
위치 2: 회전 2*theta도
위치 3: 회전 3*theta도
...
```

### 왜 회전이 좋은가?

q (위치 m)와 k (위치 n)의 내적을 계산하면:

```
q_rot(m) . k_rot(n) = f(q, k, m-n)
```

**내적 결과가 절대 위치 m, n이 아니라 상대 거리 (m-n)에만 의존!**

직관적으로: 두 벡터를 각각 m도, n도 회전시킨 후 내적하면, 두 벡터 사이의 각도 = (m-n)도. 절대 각도는 사라지고 **차이만 남는다.**

```
"위치 3의 q"와 "위치 1의 k" -> 거리 2
"위치 8의 q"와 "위치 6의 k" -> 거리 2 (같은 내적값!)
```

---

## 절대 위치 vs RoPE 비교

```
절대 위치 (microGPT):
  x = tok_emb + pos_emb          <- 위치를 "더함"
  q = linear(x, wq)
  k = linear(x, wk)
  score = q . k                   <- 절대 위치가 q, k에 섞여있음

RoPE:
  q = linear(tok_emb, wq)         <- 토큰만으로 q 생성
  k = linear(tok_emb, wk)
  q_rot = rotate(q, pos)          <- 나중에 위치를 "회전"으로 적용
  k_rot = rotate(k, pos)
  score = q_rot . k_rot           <- 자동으로 상대 거리만 반영
```

---

## 실제 구현 (16차원 예시)

16차원 벡터를 2차원씩 8쌍으로 묶어서, 각 쌍을 독립적으로 회전:

```
q = [q0,q1, q2,q3, q4,q5, q6,q7, q8,q9, q10,q11, q12,q13, q14,q15]
     -----  -----  -----  -----  -----  -------  -------  -------
     쌍1    쌍2    쌍3    쌍4    쌍5    쌍6      쌍7      쌍8

각 쌍의 회전 주파수가 다름:
  쌍1: theta_1 (고주파 -> 가까운 위치에 민감)
  쌍2: theta_2
  ...
  쌍8: theta_8 (저주파 -> 먼 위치에도 반응)
```

**다양한 주파수 = 다양한 거리 스케일을 동시에 인코딩.**
가까운 토큰 관계 + 먼 토큰 관계를 모두 포착.

---

## RoPE의 장점

| 장점 | 설명 |
|------|------|
| **상대 위치** | 절대 위치가 아닌 거리만 반영 -> 더 일반화됨 |
| **길이 확장** | 학습 때 4K로 학습해도 추론 때 128K 가능 (NTK-aware scaling 등) |
| **추가 파라미터 없음** | wpe 테이블 불필요. 수식으로 직접 계산 |
| **효율적** | 회전은 sin/cos 곱셈 몇 번이면 끝 |

---

## 길이 확장이 가능한 이유

```
절대 위치:
  wpe[0], wpe[1], ..., wpe[4095] <- 학습 시 정의됨
  wpe[4096]? -> 존재하지 않음. 불가!

RoPE:
  rotate(q, pos=0), rotate(q, pos=1), ..., rotate(q, pos=4095) <- 학습
  rotate(q, pos=4096)? -> 그냥 더 많이 회전하면 됨. 수식이니까!
```

다만 학습 때 보지 못한 각도이므로 성능이 약간 저하될 수 있음. 이를 보완하는 기법들:
- **YaRN**: 주파수를 재조정하여 긴 시퀀스 적응
- **NTK-aware scaling**: theta 값을 길이에 맞게 조정
- **Position Interpolation**: 기존 각도를 압축하여 재활용

---

## microGPT에 RoPE를 적용한다면

```python
# 기존 (절대 위치)
tok_emb = state_dict['wte'][token_id]
pos_emb = state_dict['wpe'][pos_id]      # 이 줄이 사라짐
x = [t + p for t, p in zip(tok_emb, pos_emb)]

# RoPE 적용
tok_emb = state_dict['wte'][token_id]
x = tok_emb                               # 위치 더하기 없음
# ... linear로 q, k 생성 후 ...
q = rotate(q, pos_id)                     # 여기서 위치 적용
k = rotate(k, pos_id)
```

wpe 파라미터가 사라지고 (16x16 = 256개 절약), 대신 회전 수식이 들어감.
