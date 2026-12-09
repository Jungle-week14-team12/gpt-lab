# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302 | 12 | 신예나,<br/> 조 은 | 팀원마다 개인 브랜치에서 직접 구현하고, PR로 서로의 코드를 리뷰한 뒤 `main`에 머지. `main`에는 전체 테스트를 통과한 코드만 남김 |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.<br/>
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

| 단계 | 하는 일 | 출력 |
|---|---|---|
| ① Tokenize | 텍스트를 UTF-8 byte로 바꾼 뒤, 학습한 merges 순서대로 병합 | token ID 목록 |
| ② Dataset | max_length 길이로 stride씩 밀며 자름. target은 input을 한 칸 민 것 → 각 위치의 정답 = 다음 토큰 | (B, T) / (B, T) |
| ③ Embedding | "어떤 토큰인지"(token emb) + "몇 번째 위치인지"(position emb) | (B, T, C) |
| ④ Attention | causal mask로 자신과 앞쪽만 보고, head마다 다른 기준으로 참고 비율(T×T weight)을 정해 value를 섞은 뒤 합침 | (B, T, C) |
| ⑤ Block × N | LayerNorm → attention(토큰 사이 섞기) → FeedForward(토큰별 변환), shortcut으로 입력을 더함. 입출력이 같아 N개를 쌓을 수 있음 | (B, T, C) |
| ⑥ Head | final_norm 후 out_head가 V개 점수(logits, 확률 아님)로 바꿈 = 각 어휘가 다음 토큰일 점수 | (B, T, V) |
| ⑦ 사용 | **학습**: logits와 target으로 cross entropy<br>**생성**: 마지막 위치 argmax를 입력에 붙여 반복(greedy, 자기 회귀)<br>**분류**: out_head를 Linear(C, 2)로 교체, 마지막 non-pad 위치 logits로 감성 판단 | loss / token / (B, 2) |

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

**token ID 구성**

| ID | 종류 | 의미 |
|---|---|---|
| 0~3 | 특수 token | `<pad>`, `<unk>`, `<bos>`, `<eos>` |
| 4~259 | byte token | byte 하나. 학습 전부터 존재 |
| 260~ | merge token | 자주 붙어 나온 pair를 합친 byte 묶음. 학습 순서대로 생김 |

**`get_pair_counts` vs `merge_pair`**

| | `get_pair_counts` | `merge_pair` |
|---|---|---|
| 하는 일 | 세기만 함 (`zip(ids, ids[1:])`) | 실제로 합침 |
| 이동 | 항상 1칸 | 일치하면 2칸, 아니면 1칸 |
| 겹침 | 겹쳐 세도 됨: `[5,5,5]` → `(5,5): 2` | 겹치면 안 됨: `[5,5,5]` → `[99, 5]` |

- `merge_pair`는 이동 폭을 직접 조절해야 해서 `for` 대신 `while`을 썼음
- 마지막 원소에서는 `i+1` 범위를 먼저 확인함

**`train` 반복 한 번**

1. pair 빈도를 셈
2. 최다 pair 하나를 고름 (동률이면 ID가 작은 pair, `key=(count, -p0, -p1)`)
3. `new_id = len(id_to_token)`으로 두 byte 묶음을 이어 붙여 등록하고, `merges`에 순서를 기록
4. `merge_pair`로 병합
5. 멈춤 조건: vocab_size 도달 또는 최다 빈도 < 2

**판단 지점**

- merges에 순서를 기록하는 이유: encode할 때 학습한 순서대로 똑같이 병합을 다시 적용하기 때문
- 동률 규칙이 있어야 같은 데이터에서 항상 같은 vocabulary가 나옴

**한글 round-trip**

- merge token은 원래 byte 묶음으로 저장됨
- decode는 모든 token을 byte로 펼쳐 이어 붙인 뒤 **마지막에 한 번만** UTF-8로 바꿈
- token 경계가 3 byte 한글 글자 중간을 자를 수 있어서, token마다 바꾸면 깨짐

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

**슬라이딩 윈도**

- 시작 위치: `range(0, N - max_length, stride)`
- input `[i : i+max_length]`, target `[i+1 : i+1+max_length]`
- target에 한 칸이 더 필요하므로 마지막 시작 위치에서도 `i + max_length`번 token이 있어야 함

**한 칸 shift의 의미**

- 위치 i의 정답이 다음 token → 레이블 없이 학습 가능 (자기 지도 학습)
- 샘플 하나로 T개의 예측 문제를 한꺼번에 학습: `[10]→11`, `[10,11]→12`, `[10,11,12]→13`
- 뒤쪽 token을 못 보게 막는 건 데이터가 아니라 **모델 안의 causal mask**

**stride**

- stride가 작을수록 샘플 수 ↑, 샘플 간 겹침 ↑
- 예: token 10개, max_length 4 → stride 4는 2개, stride 1은 6개

**Embedding**

| | 표현하는 것 |
|---|---|
| token embedding | 어떤 token인지 (처음엔 랜덤, 학습으로 의미가 생김) |
| position embedding | 몇 번째 위치인지 (attention 자체에는 순서 개념이 없어서 필요) |

- `(B,T,C) + (T,C)`는 브로드캐스팅으로 더해짐

### 2.3 Attention (single-head, causal multi-head)

**계산 순서**

```text
Q @ Kᵀ → mask(True 칸 = -inf) → / sqrt(D) → softmax(dim=-1) → dropout(가중합용 weight에만) → @ V
```

- 반환하는 `attn_weights`는 dropout 전 값 (`nn.Dropout`은 새 tensor를 반환하므로 원본 유지)

**각 단계의 이유**

| 항목 | 설명 |
|---|---|
| score(i, j) | i번째 query와 j번째 key의 내적(유사도). 클수록 softmax 후 weight ↑ → i의 출력에 j의 value가 많이 섞임 |
| sqrt(head_dim) | head_dim ↑ → 내적 ↑ → softmax가 계단 함수처럼 한 칸에 몰림 → 기울기가 0에 가까워짐. 그래서 크기를 맞춤 |
| mask 값 `-inf` | softmax 전에 0을 넣으면 e⁰=1이라 여전히 확률을 나눠 가짐. `-inf`여야 0이 됨 |
| `triu(diagonal=1)` | 미래(j > i)만 가림.<br/> △ 대각선까지 가리면 첫 행이 전부 `-inf` → NaN, 자기 정보도 못 씀 |

**Day 5: multi-head**

- **축 지정**: `transpose(-2, -1)`처럼 뒤에서부터 지정 → Day 4 함수가 (B,T,D)와 (B,H,T,D)에 모두 동작
  - 앞 축은 batch처럼 처리되므로 head마다 반복 호출 없이 B×H개의 attention이 한 번에 독립적으로 계산됨
- **head 분리**: `view(B,T,H,D)` → `transpose(1,2)` → (B,H,T,D)
  - △ 곧바로 (B,H,T,D)로 view하면 shape는 맞아도 서로 다른 token의 feature가 한 head에 섞임
- **head 결합**: `transpose(1,2)` → `contiguous().view(B,T,d_out)` → `out_proj`
  - △ transpose는 stride만 바꾸고 view는 연속 메모리가 필요 → `contiguous()` 필수 
- **mask 크기**: 생성자의 mask는 context_length 크기 → `self.mask.bool()[:T, :T]`로 잘라 넘김
- **multi-head의 목적**: head마다 따로 weight를 계산해 token 쌍마다 여러 기준의 관계를 동시에 봄. 결과는 이어 붙인 뒤 out_proj로 섞어 (B,T,C)로 되돌림
- **causal 검증의 의미**: 미래 token을 바꿔도 과거 출력이 그대로 → 학습 때 정답을 미리 보지 않고, 생성할 때와 같은 조건으로 학습함

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

**LayerNorm**

- token 하나의 임베딩 C개 값으로 평균·분산 계산 (`dim=-1, keepdim=True`, `unbiased=False`)
- 다른 token이나 문장이 섞이지 않음 → batch 크기와 무관 (batch 축으로 평균 내는 BatchNorm과 다른 점)
- 이후 학습 가능한 scale, shift 적용

**FeedForward**

- `Linear(C, 4C) → GELU → Linear(4C, C)`
- attention = token 사이 정보 섞기 / FFN = 각 token을 독립적으로 비선형 변환
- GELU를 빼면 두 Linear가 하나의 선형 변환이 됨

**TransformerBlock (pre-LN)**

```text
shortcut = x → norm1 → att → dropout → x + shortcut
shortcut = x → norm2 → ff  → dropout → x + shortcut
```

- shortcut은 원소별 덧셈이라 shape이 같아야 함 → 그래서 FFN이 다시 C로 줄임
- block 입출력이 모두 (B,T,C) → N개를 쌓을 수 있음

**GPTModel.forward**

```text
tok_emb(in_idx) + pos_emb(arange(T, device=in_idx.device)) → drop_emb → trf_blocks → final_norm → out_head
```

- △ position index를 input과 같은 device에 만들지 않으면 GPU에서 device 불일치 에러 (CPU 테스트로는 안 드러남)
- final_norm 출력 (C) = 앞 문맥을 반영한 token 표현
- logits (V) = 각 어휘가 다음 token일 점수 (확률 아님)

**`calc_loss_batch`**

- `F.cross_entropy`는 (N, C)와 (N,)을 받음
- `logits.flatten(0,1)` → (B·T, V), `target.flatten()` → (B·T)
- softmax는 적용하지 않고 logits를 그대로 넘김

**`generate_text_simple` (greedy)**

- 매 반복마다 `idx[:, -context_size:]`로 context window를 넘지 않게 자름
- 마지막 위치 logits에서 `argmax(..., keepdim=True)` → (B,1) 유지 → `cat`으로 이어 붙임
- 생성 중에는 `torch.no_grad()` 사용
- 예측한 token을 다시 입력으로 넣는 자기 회귀 방식

**검증 두 가지**

| 검증 | 확인하는 것 | 확인 못 하는 것 |
|---|---|---|
| 초기 loss ≈ ln(V) | 학습 전 모든 어휘가 약 1/V 확률 → -ln(1/V) = ln(V) (V=300이면 약 5.70). 시작 상태가 정상 | 학습이 잘 된다는 것 |
| tiny-batch overfit | 같은 batch 반복 시 loss가 크게 떨어지면 shift→loss→backward→step 연결됨 (끊겼으면 loss가 그대로) | 일반화 성능 (validation loss로 확인) |

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

**`prepare_for_classification`**

1. 모든 parameter를 `requires_grad=False`로 동결
2. `out_head`를 `Linear(기존 out_head.in_features, num_classes)`로 교체 (새 Linear는 기본적으로 학습 가능)
3. 마지막 TransformerBlock과 final_norm만 다시 학습 가능하게

- 이유: V개 점수 대신 부정/긍정 2개 점수를 내고, 적은 레이블 데이터로 사전 학습 지식을 망가뜨리지 않도록 출력에 가까운 층만 조정
- 교체 후에는 다음 token 생성 불가

**`last_token_logits`**

1. `(input != pad).sum(-1) - 1` → 샘플마다 마지막 유효 위치
2. `clamp(min=0)` → 전부 pad인 샘플은 위치 0
3. `logits[arange(B), last]` → (B, num_classes)

- padding이 오른쪽에 붙어 있다는 전제를 이용함
- 왜 마지막 non-pad인가: causal 모델에서는 마지막 유효 token만 문장 전체를 봄
- △ 교재의 `[:, -1]`을 쓰면 짧은 리뷰는 pad 위치가 선택되어, 같은 문장도 padding 길이에 따라 결과가 달라짐

**두 loss의 차이**

| | 사전 학습 loss | 분류 loss |
|---|---|---|
| 정답 | 다음 token | 긍정/부정 label |
| 선택지 | V개 | 2개 |
| 계산 위치 | 모든 위치 (B·T, V) | 문장당 하나 (B, 2) |
| 목적 | 언어 모델링 | 감성 분류 |

---

## 3. 검증 결과

**전체 테스트** (`python tools/selfcheck.py --all`): 84 passed (23.06s)

- Smoke shape trace (batch=2, seq_len=8), 파라미터 140,160개

```text
input (2,8) → tok_emb (2,8,64) + pos_emb (8,64) → trf_blocks (2,8,64) → final_norm (2,8,64) → logits (2,8,300)
```

**초기 loss와 `ln(vocab_size)` 비교**

| 설정 | 초기 loss | ln(V) |
|---|---:|---:|
| Smoke (랜덤 입력 (4, 16), logits (4, 16, 300)) | 5.861 | ln(300) = 5.704 |
| Light 사전 학습 첫 loss | 7.058 | ln(1000) = 6.908 |

**causal mask 확인** (mask 적용 전·후 attention matrix, 미래 token 변경 실험)

- MultiHeadAttention(d=8, head 2), 입력 (1, 5, 8), weight (B,H,T,T) = (1,2,5,5)의 head 0
  - `causal_mask=True`: 상삼각이 모두 0, 첫 행 `[1, 0, 0, 0, 0]`
  - `causal_mask=False`: 첫 행부터 미래 위치에 weight가 퍼짐 `[0.195, 0.249, 0.189, 0.214, 0.155]`
  - 마지막 행은 원래 모두 볼 수 있어서 두 경우가 같음
- 입력 (1, 8, 8)에서 위치 5~7만 바꿨을 때 위치 0~4 출력이 같은가: `True`
- pad 길이만 2 → 8로 바꿨을 때
  - 마지막 non-pad 위치 logits: 같음 (`True`)
  - 교재의 `[:, -1, :]`: 달라짐 (`False`)

**tiny-batch overfit**

- 초기 loss 5.718 → 최종 loss 0.0030 (150 step 이상, step 50에서 이미 0.0134)
- 계산 graph와 gradient가 끝까지 연결된 것을 확인함

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 5천 자, 1 epoch 완료<br>train 270 / val 55 sample<br>tokens seen 7,808 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 | 10만 자, 5 epoch 완료<br>train 1,282 / val 128 sample<br>tokens seen 358,912<br>학습 92초, encode 73.5초 | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3000 | 128 | | | 실행하지 않음 (`RUN_BASIC = False`)<br>로컬 CPU라 BPE 학습·encode에만 수십 분 예상 → Light에서 멈춤 | | |

**실행 환경**: 로컬 CPU (Windows, Python 3.12.16, torch 2.15.0+cpu)

**loss curve**: (이미지 첨부) — 노트북이 `data/loss_smoke.png`, `data/loss_light.png`로 저장함

### 생성 예시

Light, prompt `이 영화는`, greedy (`generate_text_simple`)

| 시점 | 결과 | 관찰 |
|---|---|---|
| epoch 1~2 | `이 영화는이는이는이는이는...` | 짧은 token 반복 |
| epoch 4 | `이 영화는 ㅋㅋ 정말. 99. 99999999. ...` | 리뷰에 자주 나오는 token이 섞이기 시작 |
| 학습 후 | `이 영화는건가 있는 이영화는건는 이야기 영화. 계 그리고에 이야기 ...` | 문장은 어색하지만 `이야기`, `영화`, `있는` 같은 단어 조각이 나옴. greedy라 같은 패턴을 반복하는 경향 |

- Smoke 생성은 `이 영화는� ����...`처럼 깨짐
  - vocab 300이라 대부분 byte token이 나옴
  - 한글 글자의 3 byte가 다 모이기 전에 끝나거나 순서가 맞지 않아 UTF-8로 복원되지 않음 (`errors="replace"`)

### 감성 분류

**실행 조건**

| backbone | 데이터 수 (train / val) | max_length | epoch | optimizer | 학습 parameter / 전체 |
|---|---|---:|---:|---|---|
| Smoke | 2,000 / 500 | 32 (= context_length) | 2 | AdamW lr 5e-4 | 50,050 / 121,090 |
| Light | 4,000 / 800 | 64 | 3 | AdamW lr 5e-4 | 198,402 / 532,482 |

**loss와 정확도**

| backbone | train loss | val loss | train 정확도 | val 정확도 |
|---|---|---|---:|---:|
| Smoke | 0.700 → 0.691 | 0.732 → 0.699 | 55.00% | 49.69% (찍는 수준) |
| Light | 0.797 → 0.480 | 0.848 → 0.712 | 67.50% | 56.25% (epoch 2에서 56.56%) |

- Light: train loss만 계속 내려가고 val은 0.69~0.71에서 멈춤 → 약한 과적합
- 사전 학습 규모를 키우니(Smoke → Light) val 정확도가 49.69% → 56.25%로 조금 오름

**Light 예측 예시** (5개 중 4개 정답)

| 리뷰 | 예측 | 결과 |
|---|---|---|
| `블랙 코미디가 싫어요.` | 부정 | 정답 |
| `이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!` | 긍정 | 정답 |
| `개재미없다. 감독의 연출력의 한계` | 긍정 | 오답 |

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `RuntimeError: view size is not compatible with input tensor's size and stride ... Use .reshape(...) instead.` (`contiguous()`를 빼고 실험) | MultiHeadAttention forward, head 결합 단계 | `transpose(1,2)` 후 (B,T,H,D)는 stride만 바뀌어 메모리가 연속이 아님. view는 연속 메모리를 요구 | transpose는 메모리를 재배치하지 않음 | `contiguous().view(B,T,d_out)`로 되돌리고 `pytest tests/test_attention.py` 통과 확인 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 1~6장 | 각 Day 먼저 읽을 범위, 셀프체크 근거(1.3, 1.6, 2.7 ~ 2.8, 3.3 ~ 3.6, 4.2 ~ 4.7, 5.1.2, 6.5) | 노션에 장별 정리 후 구현 | 작은 입력으로 손계산(merge 순서, stride 샘플 수)과 테스트 |
| AI (Claude) | Day 1~8 셀프체크 문답: 질문만 받고 답은 직접 작성. 막힌 부분은 교재 위치 안내와 더 작은 질문으로 나눠 받음 | 먼저 직접 답하고 틀린 부분만 다시 생각 | 답을 교재·코드에서 다시 찾아 확인 (예: mnist BatchNorm `mean(axis=0)`과 LayerNorm `dim=-1` 비교) |

---

## 7. 회고

### 이해한 개념

**1. 학습과 추론의 조건 일치**

- Causal Mask: 학습 중에도 미래 토큰을 가려 실제 생성 환경과 동일한 조건을 만듦
- LayerNorm: 토큰 하나의 C개 특성을 기준으로 정규화 → batch 크기와 무관하게 동작함
- 분류: Padding이 아닌 마지막 실제 토큰의 위치를 기준으로 결과를 가져와야 함

**2. Shape과 실제 연산 결과는 다를 수 있음**

- 텐서의 크기가 맞더라도 `view`, `mask`, `LayerNorm` 등의 구현이 잘못되면 의도와 다른 결과가 나올 수 있음
- 따라서 Shape뿐 아니라 연산의 조건을 함께 검증해야 함
  - Attention 행의 합이 1인지
  - 미래 토큰을 변경해도 이전 출력이 유지되는지

**3. 테스트마다 검증 범위가 다름**

- 초기 Loss ≈ `ln(V)`: 초기 출력의 정상 여부만 확인
- Tiny-batch Overfit: 순전파부터 역전파, 파라미터 업데이트까지 연결되는지 확인. 일반화 성능은 보장하지 않음
- CPU 테스트: GPU에서 발생하는 device 불일치 문제까지는 확인하지 못함

**4. Residual Connection과 차원**

- 입력과 출력을 원소별로 더하기 때문에 두 텐서의 차원이 같아야 함
- 그래서 FFN은 `C → 4C → C` 구조이고, Attention의 `out_proj`도 Head의 출력을 원래 차원으로 맞춰 줌

**5. Token과 Embedding**

- BPE는 한글 글자 중간에서도 토큰을 나눌 수 있음 → 토큰을 byte로 복원한 뒤 마지막에 한 번만 UTF-8 디코딩해야 함
- Embedding 벡터도 처음부터 의미를 갖는 것이 아니라 학습을 통해 조정됨

**6. 재현성**

- BPE에서 동일한 빈도의 토큰 쌍이 나오면 작은 Token ID를 우선하는 규칙 → 같은 데이터에서 동일한 Vocabulary가 생성됨

**7. 텐서 축과 메모리 구조**

- `(B, T, C)`에서 C는 토큰 하나를 표현하는 벡터의 크기임. 각 축의 의미를 알아야 LayerNorm이나 Attention의 연산을 이해할 수 있음
- `transpose`는 stride를 변경하고, `view`는 연속적인 메모리 배치를 필요로 함 → `contiguous()`가 필요한 경우가 있음. 직접 제거하고 실행하면서 차이를 확인함

### 남은 질문

- **Embedding 학습**
  - `nn.Embedding`의 가중치가 역전파를 통해 어떻게 업데이트되는지
  - 특정 Token ID에 해당하는 행에 gradient가 어떻게 전달되는지 직접 확인하기
- **Output Projection**
  - `out_proj(W_o)`가 여러 Head의 출력을 어떤 방식으로 결합하는지
  - 단순히 Value를 이어 붙이는 것과 가중치를 적용하는 과정의 차이 확인하기
- **SFT와 강화학습**
  - Base Model이 질문에 바로 답하지 못하는 이유
  - SFT, 강화학습을 통해 모델의 동작이 어떻게 달라지는지
- **학습 규모와 성능**
  - Smoke → Light로 사전 학습 규모를 늘리니 감성 분류 val 정확도가 49.69% → 56.25%로 조금 오름
  - 하지만 train loss만 0.48까지 내려가고 val loss는 0.69~0.71에서 멈춰 약한 과적합이 보임
  - Basic처럼 사전 학습 데이터를 더 늘리거나 분류 데이터 수를 늘리면 val 성능이 더 오르는지 확인하기
- **구현 효율**
  - 현재 BPE는 병합할 때마다 전체 빈도를 다시 계산하고, 텍스트 생성 시에도 이전 연산 결과를 재사용하지 않음
  - 실제 구현에서 사용하는 KV Cache 등의 최적화 방법 알아보기

### 다시 구현할 때 확인할 것

- Shape을 출력하고 B, T, C, H, D, V 각 축의 의미 설명하기
- Shape뿐 아니라 연산의 불변 조건도 테스트하기
  - Attention 가중치의 각 행의 합이 1인지 확인
  - 미래 토큰을 변경해도 이전 위치의 출력이 유지되는지 확인
  - Padding 길이가 달라도 실제 문장의 결과가 동일한지 확인
- Head 분리: `view(B, T, H, D)` → `transpose`
- Head 결합: `transpose` → `contiguous().view`
- Mask는 softmax 전에 `-inf` 적용, 대각선은 가리지 않기
- Position Index 생성 시 `device=in_idx.device` 지정하기
- 분류 시 `[:, -1]` 대신 마지막 Non-pad 위치 사용하기
- 셀프체크는 교재 내용을 그대로 옮기기보다 작은 예시(token 10개, V=300)로 직접 계산해 보기
