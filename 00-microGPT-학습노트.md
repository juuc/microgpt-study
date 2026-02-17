# microGPT 학습노트

Karpathy의 [microGPT](https://karpathy.github.io/2026/02/12/microgpt/) — 200줄 순수 Python으로 구현한 GPT의 핵심 알고리즘.

---

## Chapters

| Chapter | 주제 | 핵심 질문 |
|---------|------|-----------|
| [[01-Autograd]] | 자동 미분 엔진 | 컴퓨터가 어떻게 "학습"하는가? |
| [[02-Transformer]] | 어텐션과 MLP | 토큰들이 어떻게 서로 "대화"하는가? |
| [[03-Training-Loop]] | 학습의 반복 | Loss → Backward → Update 사이클 |
| [[04-Inference]] | 텍스트 생성 | 학습된 모델이 어떻게 새 텍스트를 만드는가? |

---

## Deep Dives (Q&A에서 파생된 심화 주제)

| 주제 | 핵심 통찰 |
|------|-----------|
| [[QKV-분화]] | Q, K, V는 같은 입력에서 시작하지만 구조적 비대칭으로 자연 분화 |
| [[Linear-함수와-파라미터]] | linear()는 행렬-벡터 곱셈, state_dict가 모든 파라미터의 출처 |
| [[Attention-계산과정]] | q·k → softmax → Sigma(weight*v) 를 숫자로 추적 |
| [[잔차-연결]] | gradient 고속도로 — 없으면 깊은 네트워크 학습 불가 |
| [[Multi-Head-왜-4개]] | head_dim과의 트레이드오프, 경험적 선택 |
| [[MLP-vs-Attention]] | Attention=정보 수집(선택), MLP=정보 해석(판단), 상호보완 |
| [[KV-Cache]] | k,v는 매 토큰마다 늘어남, q는 안 늘어남, 컨텍스트 제한의 원인 |
| [[Backward-역전파]] | 계산 그래프를 역순회하며 모든 파라미터의 gradient 계산 |
| [[학습-vs-추론]] | 학습: 파라미터가 변함 / 추론: 파라미터 고정, 입력만 변함 |
| [[microGPT에서-현대GPT로]] | 구조 개선 + 학습 기법 + Post-Training + 추론 최적화 |
| [[RoPE]] | 위치를 "회전"으로 인코딩, 상대 거리가 내적에 자연 반영 |
| [[Mixed-Precision]] | FP32 대신 FP16/BF16으로 계산, 메모리·속도 2배 절약 |
| [[MQA-GQA]] | K,V 헤드를 공유하여 KV Cache 메모리 대폭 절약 |
| [[변수-차원-총정리]] | 모든 파라미터와 중간값의 차원, 역할, 데이터 흐름도 |

---

## Quiz

- [[추론-퀴즈]]

---

## 핵심 한 줄 요약

> **GPT는 학습된 고정 파라미터(wq, wk, wv, ...)로 입력을 변환해서 다음 토큰의 확률을 내는 함수다.**

---

## 소스 코드

- [[microgpt.py]] — 200줄, 의존성 없는 순수 Python GPT 구현
