# 조사 요청: Physics AI · AI-CAE foundation model의 encoding/decoding 기법

## 0. 역할과 목표

당신은 과학기계학습(scientific machine learning) 연구자로서 문헌 조사를 맡는다.
목표는 **구조해석(CAE) foundation model의 범용 encoder/decoder를 설계하기 위한 근거 자료**를 만드는 것이다.
조사 대상은 물리 시뮬레이션 데이터를 토큰 또는 latent로 바꾸는 encoding, 그리고 그것을 다시 물리장으로 되돌리는 decoding 기법이다.
기법 소개 자체가 목적이 아니다. 아래 2절의 **열린 질문에 답하는 것**이 목적이다.

보고서는 한국어로 쓴다. 기법 이름, 수식 기호, 전문 용어(channel, token, attention pooling, Fourier encoding 등)는 영어 그대로 둔다.

## 1. 우리 설계 (현재 초안)

한 샘플(해석 결과 하나)의 입력:

| 입력 | 크기 | 내용 |
|---|---|---|
| 정규화 좌표 X̂ | N×3 | (x − bounding box 중심) / L |
| 크기 L | 스칼라 | bounding box 긴 변의 절반(m). 크기 정보는 여기에만 담김 |
| 절점 값 행렬 Y | N×K | 열 하나 = channel 하나(물리량 하나). 열 이름과 순서는 주지 않음 |
| mask M | N×K | 값이 있으면 1, 없으면 0 |
| channel tag T | K×64 | channel마다 무작위 N(0, I). 매 forward pass마다 새로 뽑음 |

encoder:

1. channel scale s_k = max|Y_:k|. channel feature는 [tag 64 | γ(Y_ik/s_k) 17 | γ(log₁₀s_k / 10) 17] = 98이다.
   - γ는 NeRF식 Fourier encoding이다: [v, sin(2^l πv), cos(2^l πv)], l = 0..7.
2. 공유 MLP 98 → 256으로 channel embedding을 만든다.
3. 절점마다 channel들을 masked multi-head attention pooling(learned query 1개, 4 heads)으로 합쳐 256 벡터 하나로 만든다.
   - channel 순서와 개수에 대해 불변이다.
4. 여기에 MLP([γ(x̂), γ(log₁₀L / 3)])를 더해 node token(N×256)을 만든다.
5. FPS로 supernode 2,048개를 고르고, 메시지를 평균해 2,048×256을 만든다(UPT 방식).
6. 그 뒤 Perceiver식 latent transformer를 거친다.
7. decoder는 (위치, channel tag)로 값을 묻는다.

결정한 것: SDF와 element connectivity는 쓰지 않는다(점 집합으로 취급). 크기는 L로 따로 넣는다. 용어는 "channel"로 통일한다.

## 2. 열린 질문 (조사의 중심)

### Q1. channel의 정체를 어떻게 주는가 (가장 중요)

현재 설계는 이름 없이(name-blind) 무작위 태그만 쓴다. 다음 경우에 문제가 된다.

- **출력이 입력에 없다:** 정적 해석 surrogate에서 입력은 경계조건, 하중, 물성뿐이다. u와 σ는 값이 없으므로 "무엇을 예측하라"를 이름 없이 지정할 수 없다.
- **초기조건이 0이다:** u(0) = 0, σ(0) = 0인 channel은 feature가 태그를 빼면 똑같다. 어느 것이 변위인지 구분할 수 없다.
- **입력의 의미가 모호하다:** 위쪽 경계에만 5.0이 있는 channel은 표면력일 수도, 강제 변위일 수도 있다.
- **이름을 쓰면 동의어 문제가 생긴다:** σ_xx, σ_11, S11, SX, SXX가 서로 다른 것으로 취급된다.
- **이름을 다 붙일 수 없다:** 기존 데이터는 해석마다 빠진 필드가 많고 이름이 제각각이라, 이름 전체를 붙이는 것은 현실적으로 불가능하다.

지금까지 파악한 세 가지 접근은 다음과 같다. 이것을 검증하고 넘어서라.

- **(a) 이름:** 고정 변수 목록과 변수별 학습 embedding. ClimaX, Aurora, MPP.
  - 변형으로 이름·단위 텍스트를 언어모델로 embedding하는 방법이 있다. CARTE, TARTE, TabSTAR.
- **(b) 이름 없이 같은 샘플 안의 값으로 판단:** TabPFN v2의 무작위 feature token, Moirai의 any-variate attention bias.
- **(c) 이름 없이 다른 샘플의 예제로 판단:** PhysICL. episode마다 무작위 코드를 뽑고, 이미 푼 예제 해석이 코드의 의미를 정한다.

조사할 것:

- 각 방식이 위 다섯 가지 경우를 어떻게 처리하는지(또는 못 하는지), 1차 문헌의 근거와 함께 정리한다.
- 무작위 태그를 학습된 descriptor로 대체하거나 보강한 연구가 있는지 찾는다.
  - 예: channel의 공간 분포를 pooling해 만드는 descriptor, contrastive로 학습한 channel identity.
- 태그를 샘플 단위로 뽑는 것과 episode 단위로 뽑는 것의 장단점을 정리한다.
- 이름을 선택적으로 넣는 학습 방법을 찾는다.
  - 예: 학습 중 이름을 일정 확률로 빼는 name dropout, 이름 embedding이 없을 때의 unknown token.
- 물리 변수의 동의어와 단위 문제를 다룬 연구를 찾는다.
  - 예: 변수 ontology, CGNS나 PLAID의 이름 규약, 단위 인식 embedding.

### Q2. 값의 정규화와 크기 보존

- 각 정규화 방식을 비교한다.
  - per-channel, per-sample, per-dataset 통계
  - max-abs, 표준화, median/IQR
  - log, asinh 변환
  - per-patch (μ, log σ) — Ariadne 방식
  - RevIN — MPP 방식
- 정규화로 잃는 크기 정보를 어떻게 다시 넣는지 정리한다.
- 단위 의존성(GPa와 Pa)과 이상치(응력 특이점)를 어떻게 다루는지 정리한다.
- 우리의 max|·| 방식과 γ(log s) 방식이 가진 위험을 평가한다.

### Q3. 형상과 domain 표현

- point cloud, mesh graph(connectivity), SDF, octree/quadtree patch를 비교한다.
- 좌표 정규화를 할 때 크기(scale)를 어떻게 보존하는지 정리한다.
- supernode나 latent query를 고르는 방식을 비교한다.
  - FPS, 반경 이웃, kNN 할당, 학습된 query(Perceiver), slice(Transolver)
- 메쉬 밀도가 편향되어 있을 때 각 방식이 얼마나 견고한지 평가한다.
- 구조해석 특유의 얇은 판, shell, beam 요소와 다중 부품을 다룬 사례를 찾는다.

### Q4. 토큰의 단위

- 토큰 하나가 무엇을 담는지에 따라 방식을 비교한다.
  - channel마다 별도 토큰 (ClimaX의 variable tokenization)
  - 절점마다 channel을 합친 토큰 (우리 방식)
  - patch와 channel마다 하나의 토큰 (Ariadne)
  - 공간 patch에 모든 channel을 담은 토큰
- 연속 latent와 이산 토큰(VQ, FSQ, lookup-free)의 장단점을 정리한다. 특히 다운스트림 생성 모델과 surrogate 관점에서 본다.
- 256차원 하나에 channel 약 20개를 담을 수 있는지(capacity)에 관한 근거를 찾는다.

### Q5. decoding

- neural field decoder, 즉 임의 위치에 대한 query 방식을 정리한다.
  - query를 무엇으로 구성하는지 정리한다(위치, channel identity, 조건).
- partition of unity로 patch를 합성하는 방식(Ariadne)을 정리한다.
- 출력 channel을 따로 decoding하는 방식과 한꺼번에 decoding하는 방식을 비교한다.
- 불확실성 출력을 정리한다(quantile, 확률 decoder).
- encoder와 decoder를 비대칭으로 설계한 사례를 찾는다.

### Q6. 이질적이고 불완전한 데이터

- 결측 channel, 일부 절점에만 있는 값, 스칼라 파라미터와 장(field)이 섞인 경우를 다룬 방식을 정리한다.
- 절점이 아닌 데이터를 같은 encoder로 받는 사례를 찾는다.
  - element 적분점 값, 스트레인 게이지, DIC
- 시계열(과도 해석)과 정적 해석을 함께 다룬 사례를 찾는다.

### Q7. 사전학습 목표

- masked reconstruction, contrastive, autoregressive, in-context(prior-fitted)를 비교한다.
- 합성 데이터 prior(절차적 생성) 방식을 정리한다.
- 어떤 목표가 위 Q1의 channel 정체 문제와 잘 맞는지 평가한다.

### Q8. 구조해석 특화

- solid mechanics와 구조해석 foundation model 사례를 정리한다.
- 공개 데이터셋을 정리한다: PLAID(Tensile2d, Rotor37, 2D_MSHE 등), SHIFT, elasticity 계열.
- 각 데이터셋의 채널 구성과 이름 규약을 확인한다.

## 3. 이미 파악한 출발점 (검증하고 넘어설 것)

아래는 출발점일 뿐이다. 각 항목의 메커니즘이 실제로 그런지 **원문으로 확인**하고, 빠진 중요한 연구를 찾아라.

- **PDE·물리 모델:**
  - UPT (arXiv 2402.12365), AB-UPT (2502.09692)
  - Perceiver, Perceiver IO
  - Transolver, GINO, MeshGraphNets
  - MPP (2310.02994), Poseidon, DPOT
  - MORPH (2509.21670), Walrus (2511.15684)
  - GPhyT (2509.13805), PhysiX (2506.17774), PDE-FM (2511.21861)
  - ICON (2304.07993)
- **토크나이저:**
  - Ariadne (2612.19893)
  - Phaedra, GAOT-AE
  - Mesh-Native Tokenisation (2610.12618)
- **in-context 물리:** PhysICL (2611.15965)
- **기상:** ClimaX (2301.10343), Aurora (2405.13063), VarteX (2406.19615)
- **시계열:** Moirai (2402.02592). Chronos-2와 그 밖의 multivariate foundation model
- **표 데이터:** TabPFN v2, TabICL, CARTE (2402.16785), TARTE (2505.14415), TabSTAR (2505.18125)
- **집합과 위치 encoding:** Deep Sets, Set Transformer, Fourier features (Tancik 2020), NeRF

인접 분야(기상, 시계열, 표, point cloud, 의료 다중 모달)의 기법도 Q1–Q6에 직접 답이 되면 포함하라.

## 4. 조사 범위와 규칙

- **기간과 출처:**
  - 기간은 2020–2026년이다.
  - 출처는 arXiv, NeurIPS, ICML, ICLR, CMAME, JCP, Nature Machine Intelligence, Nature 등이다.
- **원문 확인:**
  - 메커니즘에 관한 주장은 초록이 아니라 **본문이나 코드로 확인**한다.
  - 확인하지 못했으면 "미확인"이라고 적는다.
- **사실과 추론을 구분한다.**
  - 논문이 말한 것과 당신의 해석을 섞지 않는다.
  - 해석에는 "(해석)"이라고 표시한다.
- **위조 금지:**
  - 인용, 수치, 저자, 연도, arXiv 번호를 지어내지 않는다.
  - 모든 참고문헌에는 실제로 연 링크를 단다.
- **상태 표시:**
  - preprint인지 학회·저널 게재인지 표시한다.
  - 단일 저자, 최신 preprint처럼 검증이 덜 된 연구는 그 점을 밝힌다.
- **수치 기록:** 성능 비교는 데이터셋, 지표, 비교 대상을 함께 적는다. 저자 자체 비교인지도 표시한다.
- **물어볼 것이 있으면:** 질문으로 멈추지 말고, 합리적인 가정을 명시한 뒤 진행한다.

## 5. 산출물

1. **요약 (1쪽 이내):** Q1–Q8 각각에 대한 결론과 우리 설계에 대한 권고를 한두 문장씩 쓴다.
2. **기법 비교표:** 행은 기법, 열은 아래와 같다.
   - 분야
   - 입력 형태(grid / mesh / point cloud)
   - 토큰 단위
   - channel 정체 방식(이름 / 무작위 코드 / 예제 / 고정 배치)
   - 값 정규화
   - 크기(scale) 보존 방법
   - 형상 표현
   - decoder 형태
   - 사전학습 목표
   - 결측 처리
   - 코드 공개 여부
   - 출처 링크
3. **질문별 분석:** Q1–Q8마다 다음을 쓴다.
   - 선택지들
   - 각 선택지의 근거 문헌
   - 우리 설계(1절)에 적용했을 때의 장단점
   - 권고안
   - Q1은 2절의 다섯 가지 경우 각각에 대해 "어떤 방식으로 해결되는가"를 표로 정리한다.
4. **우리 설계의 위험 목록:** 문헌에 비추어 현재 설계에서 실패할 가능성이 큰 부분과 그 이유를 정리한다.
5. **아무도 풀지 않은 문제 (연구 공백):** 우리가 기여할 수 있는 지점을 정리한다.
6. **참고문헌:** 저자, 제목, 연도, 게재처, 링크를 적는다.
