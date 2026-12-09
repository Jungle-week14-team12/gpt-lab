# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
|302|12팀|조은, 신예나| |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

1. **text → token**
   - `<pad>`, `<unk>`, `<bos>`, `<eos>`를 ID 0~3으로 쓰고 byte 0~255를 기본 token으로 둔다(byte 값 + 4 = ID 4~259). 학습 text를 byte 열로 바꾼 뒤, 가장 자주 붙어 나오는 pair를 새 token(ID 260부터)으로 합치는 일을 vocab_size가 될 때까지 반복해 사전을 만든다.
   - text를 넣으면 문장을 UTF-8 bytes로 바꾸고, 학습한 merge를 순서대로 적용해 BPE token ID로 만든다. byte에서 시작하므로 처음 보는 글자도 항상 표현할 수 있다.
2. **Dataset**
   - token 열을 `max_length` 길이로 자르고, target은 input을 한 칸 민 것이다(`input[1:] == target[:-1]` 확인).
   - 위치 t의 정답은 t+1번째 token이고, 한 sample에서 T개의 다음 token 예측을 동시에 학습한다.
3. **Embedding**
   - token embedding `(B, T, C)`에 position embedding `(T, C)`를 broadcasting으로 더한다.
   - position embedding은 문장 안에서의 위치 정보로, 없으면 attention은 순서를 구분하지 못한다. position embedding을 더함으로써 같은 token이라도 위치가 다르면 벡터가 달라진다.
4. **Causal multi-head attention**
   - attention: 입력에 Wq, Wk, Wv를 곱해 query, key, value를 만든다. query와 key의 내적으로 위치 사이의 관련도 점수를 구하고, softmax로 weight를 만든 뒤 value를 가중합해서 정보를 섞는다.
   - causal mask: 대각선보다 위쪽(미래 위치)을 마스킹하여 훈련할 때 자신의 정답을 미리 보지 못하게 한다(미래 정보 누출 방지). 미래 token을 바꿔도 과거 출력은 같게 나온다.
   - multi-head: `(B, T, C)`에서 C차원을 H개 head(각 C/H차원)로 나눠 head마다 다른 관계를 본다.
5. **TransformerBlock × N**
   - attention과 FeedForward를 사전 층 정규화(Pre-LN) + shortcut 구조로 쌓는다.
   - shortcut: 각 경로의 출력을 입력에 더한다(`x + f(x)`). block이 입력을 갈아엎지 않고 수정분만 더하므로 앞 단계 정보가 유지되고, 미분값이 `1 + f'(x)`라 block을 쌓아도 gradient가 앞쪽까지 전달된다.
   - shape은 `(B, T, C)` 그대로지만 각 위치의 벡터에 문맥 정보가 쌓인다.
6. **final_norm → out_head**
   - 마지막 LayerNorm 뒤 Linear(C → V)로 위치마다 다음 token 후보 V개(vocabulary 크기: Smoke 300 / Light 1000 / Basic 3000)의 점수(logits)를 낸다.
7. **사전 학습과 생성**
   - `(B·T, V)` logits와 `(B·T,)` target으로 cross entropy를 계산한다. 학습 전에는 분포가 거의 균등이라 loss ≈ ln V다(Smoke 5.861 vs ln 300 = 5.704).
   - 생성은 마지막 위치의 logits만 꺼내 다음 token을 고르고(greedy, temperature, top-k 방식 활용) 이어 붙이기를 반복한다.
8. **분류**
   - out_head를 C → 2 Linear로 바꾸고, 문장 전체를 본 유일한 위치인 마지막 non-pad 위치의 logits `(B, 2)`로 긍정/부정을 판단한다. causal이라 앞 위치는 뒤 문장을 못 보고, `[:, -1, :]`는 오른쪽 padding 자리를 읽기 때문이다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
  - pytest(노트북 셀 기준): bpe 17, dataset 6, attention_practice 10, attention 12, model+train 28, finetune 11 → **84 passed, 실패 0**
  - selfcheck: 노트북 helper의 `subprocess.run(..., text=True)`가 출력을 cp949로 읽다가 `UnicodeDecodeError`가 나서 노트북에서는 확인하지 못함 → 터미널에서 `PYTHONUTF8=1`로 실행: ____
- 초기 loss와 `ln(vocab_size)` 비교: **5.861 vs 5.704** (Smoke, 무작위 입력·target)
  - 학습 step 0 기준: Smoke 5.750 vs 5.704 / Light 7.058 vs 6.908 / Basic 8.156 vs 8.006
  - 세 규모 모두 ln(V)보다 0.05~0.15 높다. 초기 출력이 거의 균등 분포라는 뜻이다.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
  - `MultiHeadAttention(d=8, H=2)`, T=5: `causal_mask=True`에서는 상삼각이 모두 0이고 각 행의 합이 1이다. `False`에서는 미래 위치에도 0.13~0.35의 weight가 있다. 마지막 행(위치 4)은 원래 모든 위치를 보므로 두 경우가 같다.
  - 미래 token 변경: T=8에서 위치 5~7만 바꿔도 위치 0~4 출력이 같다(`allclose` True, atol 1e-5).
- tiny-batch overfit: 초기 loss **5.718** -> 최종 loss **0.0030** (**200** step)
  - Smoke 모델, 무작위 batch `(2, 8)` 하나, AdamW lr 3e-3. 50 step에 이미 0.013까지 떨어졌다. 계산 graph가 끝까지 연결돼 있다는 확인이다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 (1 epoch) | train 5,000자 / val 1,000자, 완료 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (5 epoch × 160) | train 100,000자 / val 10,000자, 완료 (69초) | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3000 | 128 | 2,954,112 | 784 (2 epoch × 392) | train 전체 1,378,687자 / val 전체 121,314자, 완료 | 8.156 → 6.759 | 8.162 → 6.805 |

- loss 값은 마지막 평가 시점(Smoke step 60, Light step 700, Basic step 600) 기준이다. 그때까지 본 token 수는 7,808 / 358,912 / 1,230,848개다.
- val loss 감소폭은 Smoke 1.37, Light 1.43, Basic 1.36이다. 마지막 val loss를 perplexity로 바꾸면 각각 약 84 / 279 / 900이다. vocab이 커서 출발점(ln V)이 높을 뿐, 세 규모 모두 비슷한 폭으로 내려갔다.
- Basic 설정은 1,500,000자지만 train corpus가 1,378,687자라서 전체를 사용했다.
- 실행 환경 (로컬 CPU / Colab GPU 등):
  - 로컬 Windows 노트북 CPU, Python 3.12.10, torch 2.15.0+cpu
  - Basic BPE 학습 2,043초. encode가 37,715초로 찍혔지만 실행 중 노트북을 덮어서 **절전 시간이 포함된 wall-clock 값**(`time.time()`)이다. 실제 계산 시간이 아니다.
- loss curve: `data/loss_smoke.png`, `data/loss_light.png`, `data/loss_basic.png`

  ![Smoke](data/loss_smoke.png) ![Light](data/loss_light.png) ![Basic](data/loss_basic.png)

- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
  - Basic, prompt `'이 영화는'`, greedy 50 token (학습 루프의 epoch 끝 sample, eval 모드)
    - epoch 1: `이 영화는가고가고이해이나이나이 이에가고이가고한가고이가지이 …` → 조사만 반복
    - epoch 2: `이 영화는 잘한 느낌을 보고 그려운거운거운가...이 아니라, 이것은 이지. 정말 재미있다. …` → 띄어쓰기와 리뷰 말투("정말 재미있다")가 나타남
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):

  | | backbone | train / val 수 | max_length | epoch | 기타 |
  |---|---|---|---|---|---|
  | Smoke | smoke_ckpt | 2,000 / 500 | 32 | 2 | batch 16, AdamW lr 5e-4, wd 0.1 |
  | Light | light_ckpt | 4,000 / 800 | 64 | 3 | 같음 |

  학습 대상은 마지막 TransformerBlock, final_norm, 새 out_head다. 학습 parameter는 Smoke 50,050 / 121,090, Light 198,402 / 532,482다.

- 감성 분류 loss, 관찰 정확도, 예측 예시:
  - Smoke: train loss 0.700 → 0.691, val loss 0.732 → 0.699, val 정확도 49.69% → 49.69%. loss가 ln 2 ≈ 0.693 근처에 머물러 **사실상 찍기 수준**이다.
  - Light: train loss 0.797 → 0.480, val loss 0.848 → 0.712, val 정확도 53.75% → 56.56% → 56.25%. train 정확도는 60.0 → 67.5%로 오르는데 val은 정체한다. **과적합 조짐**이다.
  - 정확도는 `eval_iter=5` batch로만 잰 값이다(val 5×64 = 320개, train 5×16 = 80개). 예를 들어 49.69% = 159/320이다.
  - 예측 예시 (Light, val 앞 5개 중 4개 정답):

    | 정답 | 예측 | 리뷰 |
    |---|---|---|
    | 부정 | 긍정 ✗ | 개재미없다. 감독의 연출력의 한계 |
    | 긍정 | 긍정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
    | 부정 | 부정 | 소주미라클을 만들어라 |
    | 긍정 | 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
    | 부정 | 부정 | 블랙 코미디가 싫어요. |

### 4.1 선택 심화 — temperature·top-k가 token 분포에 미치는 영향

**조건**

- 모델: Light checkpoint(`data/light_ckpt.pth`), `eval()` 모드
- prompt: `'\n내인생 최고의'`. Light 학습 데이터에 실제로 있는 리뷰 시작이라, 데이터의 실제 다음 말(`' 영화'`, id 306)과 비교할 수 있다. 학습 데이터에서 리뷰는 줄바꿈 다음에 시작하므로 형식을 맞추려고 앞에 `\n`을 붙였다.
- 바꾼 변수: temperature T ∈ {0.5, 1.0, 1.5} × top-k ∈ {없음, 20, 5}, 그리고 greedy
- 생성 실험: 조건마다 seed 0~9로 40 token 생성(greedy는 난수를 쓰지 않으므로 1회)

**가설**

1. T를 내릴수록 분포가 뾰족해지고(1등 확률↑, 분포의 perplexity↓), 올릴수록 완만해진다.
2. top-k의 k를 줄일수록 생성 결과의 `�`가 줄지만 다양성(distinct-1)도 줄어든다.
3. greedy는 `�`가 거의 없지만 같은 구절을 가장 많이 반복한다.

**지표**

- 1등 확률: 다음 token 분포에서 가장 큰 확률
- 분포의 perplexity = e^(엔트로피), 엔트로피 = −Σ p·log p. 사실상 몇 개 후보 중에서 고르는지로 읽는다(하나에 몰리면 1, 1000개 균등이면 1000). 4절의 모델 perplexity(e^val loss)와는 다른 값이다.
- 허용 후보 수: 확률이 0보다 큰 token 수. top-k를 쓰면 k가 된다.
- `�` 개수: 생성된 부분을 decode했을 때 UTF-8로 완성되지 못해 U+FFFD로 바뀐 자리의 수. byte 수가 아니라 깨진 자리 수다.
- distinct-1: 생성된 40 token 중 고유 token의 비율. 낮을수록 같은 말을 반복한다.

**관찰 1 — 다음 token 분포** (`'\n내인생 최고의'` 다음 한 token)

| | top-k 없음 | k=20 | k=5 |
|---|---|---|---|
| T=0.5 | 1등 0.380 · perplexity 37.7 | 0.541 · 7.1 | 0.726 · 2.6 |
| T=1.0 | 0.044 · 456.1 | 0.206 · 16.7 | 0.449 · 4.3 |
| T=1.5 | 0.015 · 687.4 | 0.133 · 18.7 | 0.354 · 4.7 |

- T를 0.5 → 1.5로 올리면 분포의 perplexity가 37.7 → 687.4로 커진다. 같은 logits인데 T로 나누는 값만 바꿔서 1등('도')의 몫이 0.380에서 0.015로 줄었다.
- top-k는 k등 아래의 확률을 0으로 만들고, 그 확률을 남은 후보에게 다시 나눠 준다. 같은 T=1.0에서 `' 영화'`의 확률이 0.014(k 없음) → 0.064(k=20) → 0.140(k=5)으로 커졌다.
- `' 영화'`는 9개 조건 모두에서 **3등**이었다. T와 top-k는 후보의 순서를 바꾸지 않고 확률 사이의 간격만 바꾼다.
- T=1.0, top-k 없음에서 1등 확률이 0.044, 분포의 perplexity가 456이다. Light 모델은 이 문맥에서 다음 token을 거의 확신하지 못한다.

**관찰 2 — 생성 결과** (seed 10회 평균, 괄호는 최소~최대)

`�` 개수:

| | top-k 없음 | k=20 | k=5 |
|---|---|---|---|
| T=0.5 | 2.8 (1~5) | 2.0 (1~3) | 2.1 (0~4) |
| T=1.0 | 5.7 (1~8) | 2.3 (1~7) | 1.7 (0~5) |
| T=1.5 | 8.0 (3~11) | 2.7 (0~6) | 1.4 (0~3) |
| greedy | 0.0 | | |

distinct-1:

| | top-k 없음 | k=20 | k=5 |
|---|---|---|---|
| T=0.5 | 0.83 | 0.79 | 0.69 |
| T=1.0 | 0.96 | 0.84 | 0.72 |
| T=1.5 | 0.97 | 0.84 | 0.74 |
| greedy | 0.33 | | |

**가설 확인**

| 가설 | 결과 | 근거 |
|---|---|---|
| 1 | ✅ | 분포의 perplexity 37.7 → 456.1 → 687.4 |
| 2 | ✅ | T=1.0에서 `�` 5.7 → 2.3 → 1.7, distinct-1 0.96 → 0.84 → 0.72 |
| 3 | ✅ | greedy는 `�` 0개, distinct-1 0.33(40 token 중 고유 token 13개) |

**해석**

- top-k가 없으면 T를 0.5 → 1.5로 올릴 때 `�`가 평균 2.8 → 8.0개로 늘었다. 반면 k=20에서는 2.0 → 2.7, k=5에서는 2.1 → 1.4로 거의 변하지 않았다. `�`는 주로 확률이 낮은 꼬리 token을 뽑을 때 생기는데, top-k가 그 꼬리를 미리 잘라서 T의 영향이 사라진 것으로 해석한다. k=5에서 T가 오를수록 평균이 조금 줄었지만 범위가 겹쳐서 의미 있는 차이로 보지 않았다.
- `�`를 줄이는 설정(T↓, k↓, greedy)은 모두 다양성도 같이 줄였다. 깨짐과 다양성 사이에 trade-off가 있다.
- `�`는 byte-level BPE에서 알려진 현상이다. 한 글자의 UTF-8 bytes가 여러 token으로 나뉠 수 있어서(Light vocabulary merge 중 약 32%가 불완전한 UTF-8 조각), 조각 token 다음에 그 글자를 완성하지 못하는 token이 오면 decode할 때 U+FFFD가 된다. 이번 실험의 범위는 디코딩 설정(T, top-k)이 이 현상을 얼마나 바꾸는지 측정하는 데까지로 정했다.

**한계**

- prompt 1개, 모델 1개(Light)로만 측정했다. 다른 문맥이나 Basic 모델에서는 결과가 다를 수 있다.
- 작은 모델(val loss 5.63, 모델 perplexity ≈ 279)이라 원래 분포가 넓다. 큰 모델에서는 T의 영향이 다르게 나타날 수 있다.
- seed 10회는 표본이 작다. 범위가 겹치는 조건끼리는 차이를 단정하지 않았다.
- `�` 개수는 decode한 문자열 기준이라 문장의 의미적 품질은 반영하지 않는다.

**더 발전시킬 수 있는 것**

- 생성 단계 UTF-8 masking: 지금까지 생성된 bytes 중 덜 끝난 부분을 기준으로, 이어 붙였을 때 UTF-8이 깨지는 후보의 logit을 −inf로 막는다(JSON 형식 강제 같은 constrained decoding과 같은 방식). 실제 서비스는 출력 단계에서 덜 끝난 bytes를 buffer에 모았다가 글자가 완성되면 보여 준다.
- UTF-8 보조 loss: 규칙을 지키는 후보들의 확률 합 p_ok로 −log p_ok를 학습 loss에 더한다. mask가 상수라 정확도와 달리 미분이 가능하다. 다만 학습 데이터가 전부 올바른 UTF-8이라 cross entropy만으로도 결국 같은 방향으로 학습되므로, 작은 모델에서 규칙을 더 빨리 배우게 하는 효과가 있는지 확인이 필요하다.
- top-p(nucleus) 샘플링과 비교, prompt 여러 개와 Basic 모델로 확장

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| | | | | |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| | | | |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
