# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
|302|12팀|조은, 신예나| 팀원마다 개인 브랜치에서 직접 구현하고, PR로 서로의 코드를 리뷰한 뒤 main에 머지.<br/> main에는 전체 테스트를 통과한 코드만 남김|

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

![mini GPT 전체 흐름](figures/flow_overview.png)

설명:

1. **text → token**
   - `<pad>`, `<unk>`, `<bos>`, `<eos>`를 ID 0 ~ 3으로 쓰고 byte 0 ~ 255를 기본 token으로 둔다(byte 값 + 4 = ID 4~259). 학습 text를 byte 열로 바꾼 뒤, 가장 자주 붙어 나오는 pair를 새 token(ID 260부터)으로 합치는 일을 vocab_size가 될 때까지 반복해 사전을 만든다.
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

- `get_pair_counts`: `zip(ids, ids[1:])`로 인접 쌍을 만들고 `Counter`로 센다. Basic vocabulary(약 138만 자) 학습에서 이 함수가 수천 번 불리므로 빠르게 코드가 돌아야한다고 판단해 C로 구현된 `Counter`를 썼다.
- `merge_pair`: 왼쪽부터 훑다가 매칭되면 **두 칸 건너뛴다.** 그래서 `[5,5,5]` + `(5,5)` → `[99, 5]`이고 겹쳐서 `[99, 99]`가 되지 않는다. 입력 리스트는 수정하지 않고 새 리스트를 반환한다.
- `train`:
    - 같은 객체로 여러 번 학습해도 결과가 같도록 `_init_special_tokens()`로 초기화한다.
    - 빈도가 같으면 ID가 작은 pair를 고르도록 `key=(count, -p[0], -p[1])`을 쓴다. 이 규칙이 다르면 제공된 vocabulary와 merge 순서가 달라진다.
    - 새 ID는 `len(id_to_token)`(260부터)이다. encode가 k번째 merge를 `260 + k`로 계산하므로 이 순서가 어긋나면 encode 결과가 틀어진다.
- 관찰: byte-level이라 merge token 중 **불완전한 UTF-8 조각**이 있다.
    - 예: `262 = b'\xec\x9d'`('이'의 앞 2 byte). decode가 `errors="replace"`라서 이런 조각이 완성되지 못하면 U+FFFD(`�`)로 보인다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- `range(0, N - max_length, stride)`: 마지막 window에서도 target(`i+1 : i+1+max_length`)이 끝까지 차도록 범위를 `N - max_length`까지만 잡았다.
- 노트북에서는 `stride = max_length`로 겹치지 않게 잘라서 같은 token이 여러 sample에 반복되지 않게 했다.
- 관찰: window 경계에서 한글 byte가 잘리면 decode 결과 양 끝에 `�`가 생긴다. 예: input `'최고의영화네요 자�'`, target `'��고의영화네요 자야'`.
- position 인덱스는 `torch.arange(T, device=in_idx.device)`로 입력과 같은 device에 만드는 게 포인트다

### 2.3 Attention (single-head, causal multi-head)

- **scaling.** D=64에서 `√D`로 나누지 않으면 softmax가 한 위치에 몰렸다(unscaled `[0, 0, 0.873, 0, 0.127]` vs scaled `[0.129, 0.102, 0.365, 0.117, 0.287]`). 차원이 커지면 내적의 분산도 커지기 때문이다.
- **head 분리.** `(B, T, d_out)` → `view(B, T, H, D)` → `transpose(1, 2)` → `(B, H, T, D)`. 곧바로 `view(B, H, T, D)`를 하면 shape는 맞지만 token과 head가 섞인다.
- **head를 나누는 이유 (W_v split).**
    - head를 여러 개 두는 이유: head마다 attention weight(softmax)를 따로 가지므로, token 사이의 관계를 여러 방식으로 동시에 볼 수 있다.
    - 문제: value 변환은 입력도 E, 출력도 E라서 head마다 따로 두면 E×E 행렬이 head 수만큼 필요하다. Light 기준 head 하나에 128×128 = 16,384개, head 4개면 value에만 65,536개다.
    - 해결: head마다 E×E 하나를 **E×d(W_v, 줄이기)와 d×E(W_o, 다시 늘리기) 두 개로 쪼갠다**(E → d → E, d = E/H = 32). head 하나에 128×32 + 32×128 = 8,192개로 줄어든다.
    - 대가: head 하나는 d차원 통로를 지나므로 d개 방향만 전달할 수 있다(low-rank). 대신 head H개가 서로 다른 d개 방향을 맡으므로, 합치면 H × d = E로 전체 차원을 다시 쓸 수 있다.
    - 결과: attention 한 층의 parameter 수가 head 1개(크기 E)일 때와 같다. Light 기준 `W_value` 128×128 = 16,384 = 4 head × (128×32).
    - 우리 코드에서는 head별 행렬을 따로 만들지 않는다. `W_value`(E×E)로 **한 번에 곱한 뒤 `view(B, T, H, D)`로 결과를 나눈다.** `W_value`를 열 d개씩 자른 것이 각 head의 W_v이고, `out_proj`를 행 d개씩 자른 것이 각 head의 W_o다. 행렬곱은 열끼리 독립이라, 가중치를 먼저 나눠 곱하든 한 번에 곱한 뒤 결과를 나누든 값이 같다.
    - **그래서 마지막에 `out_proj`가 필요하다.** head마다 d차원 결과가 나오므로, 단순히 이어 붙이면(concat) head 결과들이 **옆에 나란히 놓이기만 하고 서로 섞이지 않는다.** `out_proj`(E×E)는 행 d개씩이 각 head의 W_o라서, 곱하면 각 head 결과를 E차원으로 되돌린 뒤 **전부 더한 것**과 같다.
- **mask.** buffer `mask`를 `bool()`로 바꾸고 `[:T, :T]`만 잘라 쓴다. 자르지 않으면 context_length보다 짧은 입력에서 shape이 맞지 않는다.
- **head 결합.** `transpose(1, 2)` 뒤에는 memory가 연속적이지 않아서 `view`가 RuntimeError를 낸다. 그래서 `contiguous().view(B, T, d_out)`로 합친다.
- **검증:** mask를 적용하면 상삼각이 0이고 각 행의 합이 1이다. 미래 token을 바꿔도 과거 출력이 같다(`allclose` True). `test_attention_practice.py` 10 passed, `test_attention.py` 12 passed.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- **LayerNorm.** batch가 아니라 **마지막 차원**(`dim=-1, keepdim=True`)을 정규화한다. 분산은 `unbiased=False`(n으로 나눔)를 써서 `nn.LayerNorm`과 수치를 맞췄다. 학습 가능한 scale(1로 시작)과 shift(0으로 시작)가 있어 parameter가 2C개다. 검증: 출력 평균 0, 표준편차 1, `nn.LayerNorm`과 일치.
- **FeedForward.** `C → 4C → GELU → C`. 각 token을 독립적으로 변환한다. 검증: 위치 0만 바꾸면 FFN의 위치 1~3 출력은 같지만 MHA 출력은 달라진다.
- **TransformerBlock (사전 층 정규화(Pre-LN) + shortcut).**
    - 구조: `x = x + drop(att(norm1(x)))`, 그다음 `x = x + drop(ff(norm2(x)))`. LayerNorm은 attention·FFN **안쪽(앞)** 에만 두고, shortcut 경로는 정규화하지 않는다.
    - shortcut이 하는 일: block이 입력을 통째로 바꾸지 않고 **수정분 f(x)만 더한다.** 그래서 앞 단계 정보(token, 위치)가 block을 지나도 유지된다. 미분하면 `1 + f'(x)`라서, f'이 작아도 gradient가 최소 1만큼 앞쪽으로 전달된다. block을 여러 개 쌓아도 앞쪽 층까지 학습 신호가 닿는 이유다.
    - 구현에서 판단한 점: shortcut은 **각 경로에 들어가기 직전의 x**로 따로 저장한다. attention 경로가 끝난 뒤 `shortcut = x`로 다시 저장하고 FFN 경로를 지난다. 처음 입력 하나만 저장해 두 번 더하면, FFN 경로가 attention 결과가 아닌 원래 입력에 더해져서 틀린다.
    - `drop_shortcut`(dropout)은 f(x) 쪽에만 적용하고 더한다.
    - shape이 `(B, T, C)` 그대로 유지되는 이유도 shortcut 때문이다. `x + f(x)`를 하려면 f(x)가 x와 같은 shape이어야 해서, attention의 `out_proj`와 FFN의 마지막 Linear가 C로 돌아간다.
    - 검증: shape 동일 True, 값 동일 False(입력을 그대로 내보내지 않음). attention과 FFN 양쪽으로 gradient가 흐르는 것을 확인했다(`W_query` grad norm 1.35, `ff.layers.0` 5.71).
- **GPTModel.forward.** token embedding + position embedding → drop_emb → blocks → final_norm → out_head. logits에는 softmax를 적용하지 않는다.
- **`calc_loss_batch`.** `(B, T, V)` → `flatten(0, 1)` → `(B·T, V)`, target `(B, T)` → `(B·T,)`. cross entropy가 (N, 클래스 수) 형태를 기대하기 때문이다. softmax 없이 logits를 그대로 넘긴다.
- **`generate_text_simple`.** 뒤쪽 `context_size`개만 잘라 넣어 position embedding 범위를 넘지 않게 했다. `argmax(..., keepdim=True)`로 `(B, 1)` 모양을 유지해서 `cat`한다. 길이 4 → 44.
- **생성 전 `model.eval()`.** `src/train.py`의 학습 루프는 끝날 때 모델을 train 모드로 남기고(`train_model_simple`, `generate_and_print_sample`이 `model.train()` 호출), `generate()`는 `torch.no_grad()`만 쓰고 모드를 바꾸지 않는다. 그래서 학습 직후 노트북에서 생성하면 dropout(0.1)이 켜진 채로 동작해, greedy인데도 실행할 때마다 결과가 달라졌다. `src` 코드는 그대로 두고, 노트북에서 생성하는 셀(4장 요약 셀, 선택 심화 셀)의 생성 직전에 `light_model.eval()`을 추가했다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- **`prepare_for_classification`.** ① 전체 parameter를 동결하고 ② out_head를 `in_features → 2` Linear로 교체한 뒤 ③ 마지막 block과 final_norm을 다시 학습 가능하게 한다.
    - **순서가 중요하다.** 새로 만든 Linear는 `requires_grad=True`이므로 동결을 먼저 해야 새 head가 학습된다. 교체한 뒤에 동결하면 새 head까지 얼어서 학습 parameter가 50,050 → 49,920(head 130개 빠짐)이 된다.
- **`last_token_logits`.**
    - `(input != pad).sum(-1) - 1`로 샘플마다 마지막 유효 위치를 구한다. padding이 오른쪽에만 붙는다는 전제를 쓴다.
    - 전부 pad인 샘플은 −1이 되므로 `clamp(min=0)`으로 위치 0을 쓴다.
    - `logits[torch.arange(B), last]`(advanced indexing)로 샘플마다 다른 위치를 한 번에 골라 `(B, 2)`를 만든다.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): **84 passed** (49.11s)
  - Day별 pytest: bpe 17, dataset 6, attention_practice 10, attention 12, model+train 28, finetune 11
  - 노트북의 `selfcheck()` 셀은 subprocess 출력을 Windows 기본 인코딩(cp949)으로 읽다가 `UnicodeDecodeError`가 나서, VS Code 터미널에서 직접 실행했다(5절).
  - shape trace(Smoke, batch 2, seq_len 8): `(2, 8)` → tok_emb `(2, 8, 64)` → block 2개 `(2, 8, 64)` → logits `(2, 8, 300)`, parameter 140,160

- 초기 loss와 `ln(vocab_size)` 비교: **5.861 vs 5.704** (Smoke, 학습 전 모델, 무작위 입력·target)
  - 학습 전에는 V개 후보에 거의 같은 확률을 주므로 정답 확률 ≈ 1/V, loss ≈ −log(1/V) = ln V가 기대값이다.
  - 학습 step 0 기준: Smoke 5.750 vs 5.704 / Light 7.058 vs 6.908 / Basic 8.156 vs 8.006
  - 세 규모 모두 ln V보다 0.05~0.16 높다. 초기 가중치가 무작위라 확률이 완전히 균등하지 않아서 평균 loss가 ln V보다 조금 크게 나온다.
  
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
  - 확인하려는 것: 위치 t가 0..t만 보고, 미래 위치의 정보가 출력에 영향을 주지 않는가.

  **① mask 전·후 attention weight 비교** (attention 1개, 무작위 가중치)

  ```python
  mha = MultiHeadAttention(d_in=8, d_out=8, context_length=16, dropout=0.0, num_heads=2)
  mha.eval()
  xx = torch.randn(1, 5, 8)
  _, w_on  = mha(xx, causal_mask=True,  return_attention_weights=True)
  _, w_off = mha(xx, causal_mask=False, return_attention_weights=True)
  print(w_on[0, 0].round(decimals=3)); print(w_off[0, 0].round(decimals=3))
  ```

  ```text
  weight shape (B, H, T, T): (1, 2, 5, 5)

  causal_mask=True  (head 0)
  [[1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
   [0.4320, 0.5680, 0.0000, 0.0000, 0.0000],
   [0.4480, 0.2830, 0.2690, 0.0000, 0.0000],
   [0.2280, 0.2320, 0.2770, 0.2630, 0.0000],
   [0.1510, 0.2340, 0.2700, 0.2310, 0.1140]]

  causal_mask=False (head 0)
  [[0.1950, 0.2490, 0.1890, 0.2140, 0.1550],
   [0.1740, 0.2280, 0.2240, 0.2110, 0.1640],
   [0.2180, 0.1380, 0.1310, 0.1610, 0.3520],
   [0.1810, 0.1840, 0.2200, 0.2080, 0.2060],
   [0.1510, 0.2340, 0.2700, 0.2310, 0.1140]]
  ```

  - mask ON은 상삼각(미래 위치)이 모두 0이고 각 행의 합이 1이다. mask OFF는 미래 위치에도 0.13~0.35의 weight가 있다.
  - 마지막 행(위치 4)은 볼 미래가 없어서 두 경우가 같다. mask가 미래만 가린다는 확인이다.

  **② 미래 입력을 바꿨을 때 과거 출력 비교** (같은 attention)

  ```python
  x1 = torch.randn(1, 8, 8)
  x2 = x1.clone(); x2[0, 5:] = torch.randn(3, 8)          # 위치 5~7만 변경
  print('과거(0~4) 출력이 동일한가:', torch.allclose(mha(x1)[0, :5], mha(x2)[0, :5], atol=1e-5))
  ```

  ```text
  과거(0~4) 출력이 동일한가: True
  ```

  - ①은 weight만 본 것이고, ②는 attention 출력에도 미래 정보가 새지 않는다는 확인이다.

  **③ 학습된 Light 모델 전체로 확인** (`eval()`, embedding → block → out_head)

  `'\n내인생 최고의 영화'`(T=6)에서 뒤 2개 token만 무작위 token으로 바꾸고, 바꾸기 전·후의 logits `(1, 6, 1000)`을 위치별로 비교했다.

  ```python
  torch.manual_seed(0)
  light_model.eval()
  ids1 = text_to_token_ids('\n내인생 최고의 영화', light_tok).to(DEVICE)   # (1, 6)
  T, K = ids1.shape[1], 2                                                  # 뒤 K개 = 미래
  ids2 = ids1.clone()
  ids2[0, -K:] = torch.randint(4, LIGHT_CONFIG['vocab_size'], (K,))
  with torch.no_grad():
      out1, out2 = light_model(ids1), light_model(ids2)                    # 각 (1, T, V)
  # 위치 t마다 입력, logits 앞 4개, 최대 차이 |out1 - out2|, argmax 예측 token을 출력
  ```

  ```text
    위치 |   입력 전→후 |             logits 전 (앞 4개) |             logits 후 (앞 4개) |  최대 차이 | 다음 token 예측 전→후
  0 과거 |   14 →   14 | [-1.371, -1.122, -1.002, -1.164] | [-1.371, -1.122, -1.002, -1.164] |  0.00e+00 | '정말' → '정말'
  1 과거 |  455 →  455 | [-5.129, -5.986, -5.993, -5.533] | [-5.129, -5.986, -5.993, -5.533] |  0.00e+00 | '가' → '가'
  2 과거 |  337 →  337 | [-3.321, -4.239, -4.528, -3.824] | [-3.321, -4.239, -4.528, -3.824] |  0.00e+00 | '가' → '가'
  3 과거 |  500 →  500 | [-4.67, -4.574, -4.151, -4.75]   | [-4.67, -4.574, -4.151, -4.75]   |  0.00e+00 | '각' → '각'
  4 바뀜 |  925 →  456 | [-3.99, -4.976, -4.433, -4.904]  | [-1.746, -2.664, -3.222, -3.461] |  5.97e+00 | '도' → '라마'
  5 바뀜 |  306 →  139 | [-4.787, -5.509, -4.893, -5.276] | [-3.16, -4.572, -4.08, -4.402]   |  4.72e+00 | '.' → '�'

  과거 위치 logits 전부 동일: True
  바뀐 위치 logits 전부 동일: False
  ```

  - 과거 위치(0~3)는 logits가 소수점까지 같고 최대 차이가 정확히 0이다. mask된 미래 위치의 weight가 정확히 0이라, 과거 위치를 계산할 때 미래 값이 아예 곱해지지 않기 때문이다.
  - 바뀐 위치(4~5)는 logits가 4.7 ~ 6.0 달라지고 예측 token도 바뀌었다. 비교가 변화를 제대로 잡아낸다는 대조군이다.
  - attention 하나뿐 아니라 모델 전체에서도 미래 정보가 과거 예측으로 새지 않는다.

- tiny-batch overfit: 초기 loss **5.718** -> 최종 loss **0.0030** (**200** step)
  - Smoke 모델, 무작위 batch `(2, 8)` 하나, AdamW lr 3e-3. 50 step에 이미 0.013까지 떨어졌다. 계산 graph가 끝까지 연결돼 있다는 확인이다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 (1 epoch × 67) | train 5,000자 / val 1,000자, 완료 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (5 epoch × 160) | train 100,000자 / val 10,000자, 완료 (69초) | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3000 | 128 | 2,954,112 | 784 (2 epoch × 392) | train 전체 1,378,687자 / val 전체 121,314자, 완료 | 8.156 → 6.759 | 8.162 → 6.805 |

학습 설정(`src/configs.py`):

| 규모 | train sample 수 | batch | steps/epoch | epoch | learning rate | weight decay | eval_freq | grad clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Smoke | 270 | 4 | 67 | 1 | 1e-3 | 0.1 | 20 | 1.0 |
| Light | 1,282 | 8 | 160 | 5 | 3e-4 | 0.1 | 100 | 1.0 |
| Basic | 6,281 | 16 | 392 | 2 | 3e-4 | 0.1 | 200 | 1.0 |

- step은 batch 하나로 가중치를 한 번 업데이트한 횟수다. steps/epoch = train sample 수 ÷ batch(나머지는 버림, `drop_last=True`), 총 step = steps/epoch × epoch. sample 하나는 context 길이만큼의 token이다.

- loss 값은 마지막 평가 시점(Smoke step 60, Light step 700, Basic step 600) 기준이다. 그때까지 본 token 수는 7,808 / 358,912 / 1,230,848개다.
- val loss 감소폭은 Smoke 1.37, Light 1.43, Basic 1.36이다. 마지막 val loss를 perplexity로 바꾸면 각각 약 84 / 279 / 900이다. vocab이 커서 출발점(ln V)이 높을 뿐, 세 규모 모두 비슷한 폭으로 내려갔다.
- Basic 설정은 1,500,000자지만 train corpus가 1,378,687자라서 전체를 사용했다.
- 실행 환경 (로컬 CPU / Colab GPU 등):
  - 로컬 Windows 노트북 CPU, Python 3.12.10, torch 2.15.0+cpu
  - Basic 실행 시간: BPE vocabulary 학습 2,043초(첫 실행, 이후 `nsmc_bpe_vocab_basic.json`을 불러와 재사용), encode **678초**, 셀 전체 **26분 36초**(encode를 빼면 학습 2 epoch 약 15분).
  - 첫 실행에서는 encode가 37,715초로 찍혔는데, 실행 중 노트북을 덮어서 **절전 시간이 포함된 wall-clock 값**(`time.time()`)이었다. 절전을 끈 상태로 같은 셀을 다시 실행해 실제 encode 시간 678초를 얻었다.
  - 재실행한 Basic의 loss는 첫 실행과 모든 평가 지점에서 같았다(Step 0 8.156/8.162, 200 7.290/7.303, 400 7.220/7.235, 600 6.759/6.805). `set_seed(42)`로 같은 결과가 재현된다.
- loss curve: 
`figures/loss_smoke.png`

  ![Smoke](figures/loss_smoke.png) 

   `figures/loss_light.png`
  
  ![Light](figures/loss_light.png) 
  
  `figures/loss_basic.png`

  ![Basic](figures/loss_basic.png)

  제공된 `plot_losses`로 그린 원본은 Light에서 위쪽 Tokens seen 축의 숫자가 겹쳐 읽을 수 없어서, 학습 로그의 평가 시점 값(tokens seen = (step+1) × batch × context)으로 같은 그래프를 다시 그리고 축 숫자를 k/M 단위로 줄였다. 원본은 `data/loss_*_orig.png`로 남겨 두었다.

- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
  - Basic, prompt `'이 영화는'`, greedy 50 token (학습 루프의 epoch 끝 sample, eval 모드)
    - epoch 1: `이 영화는가고가고이해이나이나이 이에가고이가고한가고이가지이 …` → 조사만 반복
    - epoch 2: `이 영화는 잘한 느낌을 보고 그려운거운거운가...이 아니라, 이것은 이지. 정말 재미있다. …` → 띄어쓰기와 리뷰 말투("정말 재미있다")가 나타남
    
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):

  | | backbone | train / val 수 | max_length | epoch | 기타 |
  |---|---|---|---|---|---|
  | Smoke | smoke_ckpt | 2,000 / 500 | 32 | 2 | batch 16, AdamW lr 5e-4, wd 0.1 |
  | Light | light_ckpt | 4,000 / 800 | 64 | 3 | 같음 |
  | Basic | basic_ckpt | 4,000 / 800 | 128 | 3 | 같음 (Light와 같은 조건으로 비교) |

  학습 대상은 마지막 TransformerBlock, final_norm, 새 out_head다. 학습 parameter는 Smoke 50,050 / 121,090, Light 198,402 / 532,482, Basic 445,058 / 2,378,498다.

- 감성 분류 loss, 관찰 정확도, 예측 예시:
  - Smoke: train loss 0.700 → 0.691, val loss 0.732 → 0.699, val 정확도 49.69% → 49.69%. loss가 ln 2 ≈ 0.693 근처에 머물러 **사실상 찍기 수준**이다.
  - Light: train loss 0.797 → 0.480, val loss 0.848 → 0.712, val 정확도 53.75% → 56.56% → 56.25%. train 정확도는 60.0 → 67.5%로 오르는데 val은 정체한다. **과적합 조짐**이다.
  - Basic: train loss 0.670 → 0.641, val loss 0.704 → 0.708(최저 0.663), val 정확도 60.31% → 55.94% → 58.75%, train 정확도 61.25% → 57.50% → 73.75%. 분류 학습 279초. epoch 3에서 train과 val 정확도가 15%p 벌어져 **과적합 조짐**이 Light보다 크다. val loss는 0.66~0.73으로 ln 2 ≈ 0.693 근처에 머문다.
  - Light와 Basic 비교: 마지막 val 정확도는 Light 56.25%, Basic 58.75%로 Basic이 2.5%p 높다. 다만 val 320개로 잰 값이라 정확도 58% 근처에서 우연에 의한 흔들림이 약 ±2.8%p이고, Basic도 epoch 사이에 60.31 → 55.94%로 4%p 넘게 오르내렸다. 그래서 backbone 크기의 효과라고 단정하지 않았다.
  - 정확도는 `eval_iter=5` batch로만 잰 값이다(val 5×64 = 320개, train 5×16 = 80개). 예를 들어 49.69% = 159/320이다.
  - 예측 예시 (val 앞 5개, 괄호는 모델이 낸 긍정 확률 = softmax 후 긍정 class의 확률. 0.5보다 크면 긍정으로 예측):

    | 정답 | Smoke | Light | Basic | 리뷰 |
    |---|---|---|---|---|
    | 부정 | 부정 (0.431) | 긍정 ✗ (0.876) | 긍정 ✗ (0.620) | 개재미없다. 감독의 연출력의 한계 |
    | 긍정 | 부정 ✗ (0.395) | 긍정 (0.913) | 긍정 (0.665) | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
    | 부정 | 긍정 ✗ (0.505) | 부정 (0.406) | 부정 (0.401) | 소주미라클을 만들어라 |
    | 긍정 | 긍정 (0.501) | 긍정 (0.527) | 부정 ✗ (0.321) | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
    | 부정 | 긍정 ✗ (0.516) | 부정 (0.143) | 긍정 ✗ (0.607) | 블랙 코미디가 싫어요. |

    - 긍정 확률을 보려고 Smoke·Light 분류 모델을 같은 조건(`set_seed(42)`)으로 다시 학습했고, val 정확도(Smoke 49.69%, Light 56.25%)와 5개 예측이 처음 실행과 같았다.
    - Smoke는 긍정 확률이 0.395~0.516으로 모두 0.5 근처다. 사실상 구분하지 못하고 있어서, val 정확도 49.69%와 loss ≈ ln 2와 맞는다.
    - Light는 맞힌 문장에서 확신이 크고(0.913, 0.143), 틀린 문장 '개재미없다…'에서도 0.876으로 크게 확신하며 틀렸다. Basic은 0.32~0.67로 확신이 상대적으로 작다.
    - '개재미없다'는 Light와 Basic이 모두 긍정으로 틀렸다. '재미'라는 긍정적인 말이 들어 있고 부정은 뒤의 '없다'로 표현되는 문장이라 어려운 사례로 보인다(확인하지 않은 추정).
    - 5개로는 모델끼리 우열을 비교할 수 없어 예시로만 둔다. 비교는 위의 val 정확도로 했다.
    - **결론:**
      - 정확도만으로는 보이지 않던 차이가 긍정 확률에서 보인다
      -  Smoke는 모든 문장을 0.5 근처로 보며 감성을 구분하지 못하고, Light와 Basic은 감성을 어느 정도 구분하지만 정확도가 비슷한 이유가 다르다. Light는 확신 있게 맞히기도 하고 확신 있게 틀리기도 하는 반면, Basic은 확신이 작아 경계 근처에서 예측이 갈린다. 5개 중 Light 4개, Basic 2개 정답이라는 차이도 이 **확신의 차이에서 나온 것이고 모델 성능의 우열을 뜻하지는 않는다.**
      - 또 두 모델이 '개재미없다'처럼 긍정 단어 뒤에 부정이 붙는 문장을 똑같이 틀린 것은, 사전 학습이 작은 backbone이 문장 구조보다 '재미' 같은 표면 단어에 기대어 판단하고 있을 가능성을 보여 준다. 이 가능성은 부정 표현이 들어간 문장만 모아 정확도를 재 보면 확인할 수 있다.

### 4.1 선택 심화 — temperature·top-k가 token 분포에 미치는 영향

**온도(temperature)와 탑-k(top-k)**

- **온도**: 로짓을 T로 나눈 다음 소프트맥스를 한다. T < 1이면 1등 후보에 확률이 몰리고, T > 1이면 확률이 평평하게 퍼진다. 모든 로짓을 같은 양수로 나누므로 후보의 순위는 바뀌지 않는다.
- **탑-k**: 로짓이 가장 큰 k개만 남기고 나머지를 −∞로 바꾼 뒤 소프트맥스를 한다. 잘린 후보의 확률은 0이 되고, 남은 k개 안에서 확률을 다시 나눠 뽑는다.
- **greedy**: 확률이 가장 큰 token 하나만 고른다. 난수를 쓰지 않으므로 항상 같은 결과가 나온다.

예시 (로짓 `[2, 1, 0]`인 후보 A·B·C):

| 설정 | A | B | C |
|---|---|---|---|
| T=0.5 | 0.867 | 0.117 | 0.016 |
| T=1 | 0.665 | 0.245 | 0.090 |
| T=2 | 0.506 | 0.307 | 0.186 |
| T=1, k=2 | 0.731 | 0.269 | 0 |

**동기:** 학습 중 생성 예시는 매번 확률이 가장 높은 token만 고르는 greedy로 뽑았다. 그런데 같은 구절이 반복되고 `�`(깨진 글자)가 계속 나왔다. 그래서 다음 token을 고르는 방식(temperature, top-k)을 바꾸면 분포와 생성 결과가 어떻게 달라지는지 확인했다.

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

<table>
  <tr><th rowspan="2"></th><th colspan="2">top-k 없음</th><th colspan="2">k=20</th><th colspan="2">k=5</th></tr>
  <tr><th>1등 확률</th><th>perplexity</th><th>1등 확률</th><th>perplexity</th><th>1등 확률</th><th>perplexity</th></tr>
  <tr><th>T=0.5</th><td align="right">0.380</td><td align="right">37.7</td><td align="right">0.541</td><td align="right">7.1</td><td align="right">0.726</td><td align="right">2.6</td></tr>
  <tr><th>T=1.0</th><td align="right">0.044</td><td align="right">456.1</td><td align="right">0.206</td><td align="right">16.7</td><td align="right">0.449</td><td align="right">4.3</td></tr>
  <tr><th>T=1.5</th><td align="right">0.015</td><td align="right">687.4</td><td align="right">0.133</td><td align="right">18.7</td><td align="right">0.354</td><td align="right">4.7</td></tr>
</table>

- T를 0.5 → 1.5로 올리면 분포의 perplexity가 37.7 → 687.4로 커진다. 같은 logits인데 T로 나누는 값만 바꿔서 1등('도')의 몫이 0.380에서 0.015로 줄었다.
- top-k는 k등 아래의 확률을 0으로 만들고, 그 확률을 남은 후보에게 다시 나눠 준다. 같은 T=1.0에서 `' 영화'`의 확률이 0.014(k 없음) → 0.064(k=20) → 0.140(k=5)으로 커졌다.
- `' 영화'`는 9개 조건 모두에서 **3등**이었다. T와 top-k는 후보의 순서를 바꾸지 않고 확률 사이의 간격만 바꾼다.
- T=1.0, top-k 없음에서 1등 확률이 0.044, 분포의 perplexity가 456이다. Light 모델은 이 문맥에서 다음 token을 거의 확신하지 못한다.

![temperature·top-k별 1등 token 확률](figures/simhwa41_top1.png)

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

![temperature·top-k별 깨진 글자 수](figures/simhwa41_bad.png)

![깨진 글자 수와 다양성(distinct-1)의 trade-off](figures/simhwa41_tradeoff.png)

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

### 4.2 심화 확장 — 분류 모델에 온도 스케일링 적용

**동기:** 4.1에서 온도(T)는 후보의 순위는 그대로 두고 확률 사이의 간격만 바꾼다는 것을 확인했다. 4절의 예측 예시에서 미세 튜닝한 Light 분류 모델이 부정 리뷰 '개재미없다…'를 긍정 확률 0.876으로 높게 확신하며 틀렸다. 이것이 이 문장 하나의 우연인지, Light 모델이 원래 확률을 실제보다 높게 말하는 모델인지 확인하고, 같은 온도로 정확도를 해치지 않고 이를 고칠 수 있는지 확인했다.

**이 절에서 쓰는 용어**

책(『밑바닥부터 만들면서 배우는 LLM』)에 나오는 용어는 그대로 쓰고, 책에 없는 용어는 이 실험을 위해 아래처럼 정의했다.

| 용어 | 뜻 | 책에 있나 |
|---|---|---|
| 로짓 | 소프트맥스를 적용하기 전 모델의 출력 점수. 분류 모델은 문장마다 (부정 점수, 긍정 점수) 2개를 낸다 | 있음 |
| 온도 T | 로짓을 T로 나눈 뒤 소프트맥스를 적용한다. T > 1이면 확률이 0.5 쪽으로 평평해지고, T < 1이면 한쪽으로 쏠린다. 두 점수의 크고 작음은 바뀌지 않으므로 예측과 정확도는 그대로다 | 있음 (5장, 텍스트 생성) |
| 온도 스케일링 (분류) | 책에서는 다음 토큰을 생성할 때 쓴 온도를, 이번에는 분류 모델의 출력 확률에 적용한 것. 모델의 가중치는 바꾸지 않고 온도 하나만 정한다 | 생성용으로만 있음 |
| 확신 | 모델이 고른 클래스의 확률. 긍정 확률이 0.876이면 확신은 0.876, 긍정 확률이 0.143(부정으로 예측)이면 확신은 1 − 0.143 = 0.857 | 없음 (새로 정의) |
| 평균 확신 | 평가한 모든 문장의 확신을 평균 낸 값 | 없음 (새로 정의) |
| 확신 − 정확도 | 평균 확신에서 정확도를 뺀 값(%p). **+이면 과신**(맞힐 거라 말한 것보다 덜 맞힘), **−이면 확신 부족**, **0이면 모델이 말하는 확률을 그대로 믿을 수 있다** | 없음 (새로 정의) |
| 크로스 엔트로피 손실 | 문장마다 정답 클래스의 확률에 −log를 씌워 평균 낸 값. 미세 튜닝 때 쓴 손실과 같은 계산이다. 확신하며 틀리면 크게 오른다(정답 확률 0.124 → 2.09). 낮을수록 확률의 크기가 정답과 잘 맞는다 | 있음 |
| ln 2 ≈ 0.693 | 모든 문장에 0.5를 줄 때의 크로스 엔트로피 손실. 이 값 근처면 사실상 찍는 수준이다 | 계산값 |
| 고르기용 데이터 / 평가용 데이터 | 온도를 고를 때 쓰는 데이터와, 고른 온도가 정말 좋은지 확인하는 데이터. 같은 데이터로 고르고 평가하면 그 데이터에만 맞춘 결과가 나오므로 나눴다 | 없음 (새로 정의) |
| 후보 중 선택 | 온도 후보 {0.5, 0.75, 1, 1.25, 1.5, 2, 3}을 하나씩 넣어 고르기용 데이터의 손실을 계산하고 가장 낮은 값을 고르는 방법 | 없음 (새로 정의) |
| 경사 하강법으로 찾기 | 고르기용 데이터의 손실을 온도로 미분해 손실이 가장 낮은 온도를 찾는 방법. 원래 온도 스케일링에서 쓰는 방법이다(PyTorch `LBFGS`, 학습하는 값은 온도 하나) | 경사 하강법은 있음 |
| ±(95% 범위) | 평가 문장 수가 유한해서 생기는 정확도의 흔들림 폭. 1.96 × √(정확도 × (1 − 정확도) ÷ 문장 수) | 없음 |

**가설**

1. 온도를 바꿔도 세 모델의 정확도는 변하지 않는다. 온도는 후보의 순위를 바꾸지 않기 때문이다.
2. Light는 과신이 클 것이고(확신 − 정확도가 +), 온도를 1보다 크게 하면 과신이 줄어든다.
3. Basic은 예측 예시에서 확률이 0.32~0.67로 0.5 근처였으므로, 오히려 확신이 부족할 것이다(확신 − 정확도가 −).

**조건**

- 모델: 4절에서 미세 튜닝한 Smoke · Light · Basic 분류 모델 (`set_seed(42)`로 같은 결과 재현)
- 실험 1: 검증 세트 800개 중 앞 400개를 고르기용, 뒤 400개를 평가용으로 나누고 후보 중 선택으로 온도를 골랐다.
- 실험 2: 검증 세트 800개 전체를 고르기용, 테스트 세트 5,000개(긍정 비율 0.504)를 평가용으로 쓰고, 후보 중 선택과 경사 하강법으로 찾기를 비교했다.

**실험 1 결과** (검증 세트 뒤 400개로 평가)

| 모델 | 정확도 (온도와 무관) | 온도 1 손실 | 온도 1 확신 − 정확도 | 평가용에서 손실이 가장 낮은 온도 | 고르기용으로 고른 온도 |
|---|---|---|---|---|---|
| Smoke | 52.25% | 0.6931 | +2.8%p | 2.0 (0.6913) | 3.0 (0.6916) |
| Light | 62.50% | 0.6853 | **+8.6%p** | 2.0 (**0.6500**, 확신 − 정확도 −0.4%p) | 3.0 (0.6539) |
| Basic | 63.00% | 0.6518 | +1.7%p | 1.25 (0.6478) | 2.0 (0.6520) |

![실험 1: 온도별 확신 − 정확도와 크로스 엔트로피 손실](figures/simhwa42_calibration.png)

**실험 2 결과** (검증 세트 800개로 온도를 고르고, 테스트 세트 5,000개로 평가)

| 모델 | 테스트 정확도 (온도와 무관) | 고른 온도 (후보 중 선택 / 경사 하강법) | 확신 − 정확도 (온도 1 → 후보 → 경사 하강법) | 손실 (온도 1 → 후보 → 경사 하강법) |
|---|---|---|---|---|
| Smoke | 51.16% (±1.4%p) | 3.0 / 6.59 | +3.6 → +0.4 → −0.4%p | 0.6973 → 0.6931 → 0.6930 |
| Light | 62.62% (±1.3%p) | 3.0 / 2.52 | **+8.4** → −4.3 → −2.9%p | 0.6681 → 0.6483 → **0.6445** |
| Basic | 62.64% (±1.3%p) | 1.5 / 1.60 | +2.4 → −2.0 → −2.6%p | 0.6516 → 0.6477 → 0.6483 |

![실험 2: 테스트 세트에서 온도를 정하는 방법별 확신 − 정확도와 크로스 엔트로피 손실](figures/simhwa42_test.png)

**관찰**

- 세 모델 모두 온도를 바꿔도 정확도가 같았다. 4.1의 "온도는 순위를 바꾸지 않는다"가 분류에서도 성립한다.
- Light는 실험 1에서 평균 확신 71.1%, 정확도 62.5%로 +8.6%p 과신했고, 평가 문장이 12배인 실험 2(테스트 세트 5,000개)에서도 +8.4%p로 거의 같았다. 예시의 0.876은 문장 하나의 우연이 아니라 Light 모델 전체의 경향이다.
- 온도를 1보다 크게 하면 Light의 과신이 줄고 손실도 낮아졌다(실험 2: 0.6681 → 0.6445). 다만 손실이 가장 낮은 온도(2.52)에서 확신 − 정확도는 0이 아니라 −2.9%p로 약간 확신 부족 쪽으로 넘어갔다. 손실은 문장 하나하나의 확률을 보고 확신 − 정확도는 전체 평균만 보기 때문에, 두 기준이 정확히 같은 온도를 가리키지는 않는다.
- Basic은 처음부터 확신 − 정확도가 +1.7 ~ +2.4%p로 작아, 온도로 얻는 이득이 거의 없었다(손실 −0.004).
- Smoke는 모든 온도에서 손실이 ln 2 ≈ 0.693 근처다. 긍정·부정을 구분하지 못하는 모델은 확률을 모두 0.5로 만드는 것이 최선이라, 경사 하강법은 온도를 6.59까지 키웠다. 이 값은 의미 있는 온도가 아니다.
- 후보 중 선택과 경사 하강법으로 찾은 온도는 Light 3.0 vs 2.52, Basic 1.5 vs 1.60으로 조금 달랐지만, 테스트 손실 차이는 0.004 이하였다. 정할 값이 온도 하나이고 손실이 온도에 따라 완만한 U자 모양이라, 후보를 넣어 보는 방법으로도 거의 같은 결과를 얻는다.
- 테스트 세트 5,000개에서 Light와 Basic의 정확도는 62.62%와 62.64%로 같았다. 4절에서 검증 세트 320개로 잰 차이(Light 56.25%, Basic 58.75%)는 평가 문장 때문에 생긴 차이였다.

**결론**

- 온도 스케일링은 정확도를 바꾸지 않고 확신의 크기만 고친다. 그래서 효과는 모델이 과신할 때만 있었다. 과신하던 Light는 확신 − 정확도가 +8.4%p에서 −3%p 안팎으로 줄었고, 이미 확신이 정확도와 비슷하던 Basic과 감성을 구분하지 못하는 Smoke는 나아질 것이 없었다.
- 4절의 질문 "Light가 '개재미없다'를 0.876으로 확신한 것을 믿어도 되나"에 대한 답은 "그대로 믿으면 안 된다"이다. Light의 확률은 전체적으로 실제로 맞히는 비율보다 높게 나오고, 로짓을 2.5 안팎의 온도로 나눈 확률이 실제로 맞히는 비율에 더 가깝다.
- 이 결론은 평가용 데이터를 400개(실험 1)에서 테스트 세트 5,000개(실험 2)로 늘려도 바뀌지 않았다.

**한계**

- 실험 1처럼 고르기용 데이터가 400개면 고른 온도가 흔들린다(Light 3 vs 평가용 최적 2, Basic 2 vs 1.25). 실험 2에서 고르기용을 800개로 늘리고 경사 하강법으로 찾은 온도(Light 2.52)도 후보 사이 값이라, 정확한 최적 온도는 2 ~ 3 사이라고만 말할 수 있다.
- 확신 − 정확도는 전체 평균 하나라서, 확신이 높은 문장은 과신하고 낮은 문장은 확신이 부족하면 서로 상쇄되어 0처럼 보일 수 있다. 확률 구간별(0.5 ~ 0.6, 0.6 ~ 0.7 …)로 나눠 비교하면 더 자세히 볼 수 있다.
- 테스트 세트는 49,997개 중 앞 5,000개만 썼다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Day별 `selfcheck()` 셀마다 `UnicodeDecodeError: 'cp949' codec can't decode byte 0xe2` | `selfcheck(1)` | 테스트 자체가 아니라 helper가 subprocess 출력을 읽는 단계에서 실패. selfcheck.py는 UTF-8로 출력하는데 Windows 기본 인코딩(cp949)으로 decode함 | helper의 `subprocess.run(..., text=True)`에 인코딩을 지정하지 않아 Windows 기본값 cp949가 쓰임 | VS Code 터미널에서 `python tools/selfcheck.py --all` 직접 실행 → 84 passed (3절) |
| (Day 8) `prepare_for_classification`에서 out_head를 먼저 교체하고 동결하도록 순서를 바꿔 봄 | 교체 → 전체 동결 → 마지막 block·final_norm만 해제 | 학습 parameter가 50,050 → 49,920으로 줄어듦. 새 out_head(130개)까지 `requires_grad=False` | 새로 만든 Linear는 학습 가능 상태로 생성되는데, 그 뒤에 전체 동결을 하면 새 head까지 얼어붙음 | 원래 순서(전체 동결 → out_head 교체 → 마지막 block·final_norm 해제)로 유지. 학습 parameter 50,050 확인 |
| greedy(`temperature=0`)인데 실행할 때마다 생성 문장이 다름 | Light 학습 직후 `generate(light_model, '이 영화는', 40, …)`를 두 셀에서 실행 | greedy는 결정적이어야 하는데 출력이 바뀜. `light_model.training == True` 상태 | 학습 루프가 끝날 때 모델을 train 모드로 남기고, `generate()`는 `no_grad()`만 쓰고 모드를 바꾸지 않아 dropout(0.1)이 켜진 채 생성 | 생성 셀에 `light_model.eval()` 추가 → 두 셀의 greedy 출력이 같고, 학습 루프의 epoch 5 sample과도 일치 (2.4) |
| (심화) top-k 적용 후 확률이 이상하게 나옴 | `kth = torch.topk(l, k)[-1]`, `l = (l < kth) * (-inf)` | ① `topk(...)[-1]`은 k등 값이 아니라 **인덱스 목록**. ② bool × (−inf)에서 False 자리가 `0 × (−inf) = nan`이 되고 살아남아야 할 원래 logit도 사라짐 | `topk`가 (값, 인덱스)를 반환한다는 점과 곱셈 방식의 nan을 놓침 | `kth = torch.topk(l, k)[0][-1]`, `l = torch.where(l < kth, float('-inf'), l)` → k=20에서 허용 후보 수 20, k=5에서 5 확인 |


**구현하면서 헷갈렸던 지점과 확인한 방법**

| 헷갈린 점 | 처음 생각 | 확인한 사실 | 확인한 방법 (노트북 출력) |
|---|---|---|---|
| (Day 6) `dim`이 무엇이고 LayerNorm은 어느 `dim`으로 평균을 내나 | batch 전체를 묶어서 정규화하는 줄 앎 | `dim=-1`은 마지막 축(feature C). token마다 C개 값으로 평균·분산을 낸다. `keepdim=True`가 있어야 `(B, T, 1)`로 남아 `(B, T, C)`와 다시 계산할 수 있다 | 출력 평균 0, 표준편차 1, `nn.LayerNorm`과 일치 True |
| (Day 7) position 인덱스에 왜 `device`를 넣나 | `torch.arange(T)`만 써도 되는 줄 앎 | `device`를 안 주면 CPU에 만들어져, 모델이 GPU에 있을 때 embedding 입력과 장치가 달라 오류가 난다. 입력과 같은 장치에 만들어야 한다 | `torch.arange(0, T, device=in_idx.device)`로 작성. 이번 실행은 CPU라 오류는 나지 않았음 |
| (Day 5) head를 나눌 때 `view`만 쓰면 되나 | `(B, T, d_out)`을 바로 `view(B, H, T, D)` | shape은 맞지만 token과 head가 섞인다. `view(B, T, H, D)` 뒤 `transpose(1, 2)`가 맞다 | `test_attention.py`의 head 분리 테스트 통과 |
| (Day 5) head를 합칠 때 왜 `contiguous()`가 필요하나 | `transpose` 뒤에 바로 `view` | `transpose`는 메모리 순서를 바꾸지 않아 `view`가 실패한다 | 노트북 출력: `is_contiguous: False`, `view 오류: view size is not compatible with input tensor's size and stride …`, `contiguous() 후 view: (2, 4, 15)` |
| (Day 7) loss 계산 전에 왜 `flatten`하나 | `(B, T, V)`를 그대로 cross entropy에 넣음 | `F.cross_entropy`는 `(N, 클래스 수)`와 `(N,)`을 받는다. logits와 target을 같은 순서로 펴야 위치마다 정답이 짝지어진다 | 초기 loss 5.861 vs ln 300 = 5.704 (3절) |
| (Day 8) `last_token_logits`에서 샘플마다 다른 위치를 꺼내는 방법 | 처음에는 이중 for문으로 구현: 샘플마다 오른쪽 끝부터 왼쪽으로 훑다가 처음 만난 non-pad 위치의 logits를 모아 `torch.stack` (전부 pad면 `flag`로 위치 0) | 결과는 맞지만 최악의 경우 샘플 수 × 길이만큼 파이썬 반복을 돈다(Light batch 16 × 64 = 1,024번 비교). `(input != pad).sum(-1) - 1`로 마지막 위치를 한 번에 구하고, `clamp(min=0)`으로 전부 pad인 경우를 처리하고, `logits[torch.arange(B), last]`(advanced indexing)로 (샘플 i, 위치 last[i]) 짝을 한 번에 고르도록 바꿨다. 대신 non-pad 개수로 위치를 계산하므로 **pad가 오른쪽에만 붙는다는 전제**가 생긴다(처음 코드는 오른쪽부터 훑어서 이 전제가 필요 없었음). NSMCDataset은 오른쪽 padding만 쓰고 encode가 pad id 0을 만들지 않아 전제가 성립한다 | `test_finetune.py` 11 passed. pad 2개 vs 8개 결과 같음 True, 교재의 `[:, -1, :]`는 False |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 『밑바닥부터 만들면서 배우는 LLM』 | Day별 해당 장(2~6장, 부록 D)의 구현 흐름 | 교재를 읽고 TODO 구현 | pytest, 노트북 검증 셀 |
| PyTorch 공식 문서 | `dim`·`keepdim`, `device`, `view`·`transpose`·`contiguous`, `flatten`, `topk`, `where`, `masked_fill`, `allclose` 등 함수의 동작과 반환값 | 코드에 먼저 써 보고 결과가 예상과 다를 때 확인 | 작은 tensor로 shape과 값을 출력해 확인 |
| AI (Claude) — 개념 설명 | 교재 내용 중 이해가 안 되는 부분을 **작은 행렬·숫자 예시**로 설명해 달라고 요청 (attention 계산, multi-head에서 가중치를 나누는 이유, LayerNorm, shortcut, cross entropy, temperature·top-k 등) | 교재와 노트북 출력을 먼저 보고 막히는 부분만 질문 | 설명받은 예시를 노트북에서 직접 계산해 같은 값이 나오는지 확인 |
| AI (Claude) — PyTorch 사용법 | `dim`이 무엇인지, `device`를 왜 맞춰야 하는지, `view`와 `transpose` 차이, advanced indexing 등 함수 사용법 | 문서를 먼저 보고 헷갈리는 부분을 질문 | 작은 입력으로 직접 실행해 shape 확인 |
| AI (Claude) — 오류 해석 | 직접 작성한 코드의 오류 메시지와 이상한 출력의 원인(5절) | 오류 메시지와 출력을 먼저 확인 | 5절 표의 "수정 후 검증" 열 |
| AI (Claude) — 심화와 문서 | 선택 심화의 실험 설계와 측정·그래프 코드 일부, REPORT 문장 정리 | 가설을 먼저 세우고 필요한 측정을 질문, REPORT 초안은 직접 수정 | 출력값이 앞 단계 결과와 맞는지 확인, 숫자는 노트북 출력과 대조 |

TODO 함수(`src/`의 학생 구현 부분)는 AI가 생성한 코드를 붙여 넣지 않고 직접 작성했다. AI가 작성한 코드는 선택 심화의 측정·시각화 셀과 검증 보조 셀에 한정된다.

---

## 7. 회고

### 이해한 개념

**1. 학습과 추론의 조건 일치**
- Causal Mask: 학습 중에도 미래 토큰을 가려 실제 생성 환경과 동일한 조건을 만듦
- LayerNorm: 토큰 하나의 C개 특성을 기준으로 정규화 → batch 크기와 무관하게 동작함
- 분류: Padding이 아닌 마지막 실제 토큰의 위치를 기준으로 결과를 가져와야 함

**2. 테스트마다 검증 범위가 다름**
- 초기 Loss ≈ `ln(V)`: 초기 출력의 정상 여부만 확인
- Tiny-batch Overfit: 순전파부터 역전파, 파라미터 업데이트까지 연결되는지 확인. 일반화 성능은 보장하지 않음
- CPU 테스트: GPU에서 발생하는 device 불일치 문제까지는 확인하지 못함

**3. Residual Connection과 차원**
- 입력과 출력을 원소별로 더하기 때문에 두 텐서의 차원이 같아야 함
- 그래서 FFN은 `C → 4C → C` 구조이고, Attention의 `out_proj`도 Head의 출력을 원래 차원으로 맞춰 줌

**4. Token과 Embedding**
- BPE는 한글 글자 중간에서도 토큰을 나눌 수 있음 → 토큰을 byte로 복원한 뒤 마지막에 한 번만 UTF-8 디코딩해야 함
- Embedding 벡터도 처음부터 의미를 갖는 것이 아니라 학습을 통해 조정됨

**5. 재현성**
- BPE에서 동일한 빈도의 토큰 쌍이 나오면 작은 Token ID를 우선하는 규칙 → 같은 데이터에서 동일한 Vocabulary가 생성됨
- `set_seed(42)`를 고정하면 학습 결과도 재현됨. Basic을 다시 학습했을 때 모든 평가 지점의 loss가 첫 실행과 같았고, Smoke·Light 분류를 다시 학습했을 때도 정확도와 예측이 같았음

**6. 텐서 축과 메모리 구조**
- `(B, T, C)`에서 C는 토큰 하나를 표현하는 벡터의 크기임. 각 축의 의미를 알아야 LayerNorm이나 Attention의 연산을 이해할 수 있음
- `transpose`는 stride를 변경하고, `view`는 연속적인 메모리 배치를 필요로 함 → `contiguous()`가 필요한 경우가 있음. 직접 제거하고 실행하면서 차이를 확인함

**7. Temperature는 답이 아니라 확신의 크기를 바꿈**
- logits를 T로 나누면 후보의 순위는 그대로이고 확률 사이의 간격만 바뀜. 생성에서는 정답 `' 영화'`가 9개 조건 모두 3등이었고, 분류에서는 T를 바꿔도 정확도가 그대로였음
- 같은 원리로 분류 모델의 과신을 줄일 수 있음. Light는 확신이 정확도보다 8.6%p 높았는데 T=2에서 거의 일치함

**8. 평가 데이터가 작으면 측정값 자체가 흔들림**
- 같은 Light 분류 모델의 정확도가 val 앞 320개 기준 56.25%, 뒤 400개 기준 62.50%로 6%p 넘게 달랐음
- temperature scaling에서도 tune 400개로 고른 T와 eval 400개에서 가장 좋은 T가 달랐음(Light 3 vs 2, Basic 2 vs 1.25)
- 그래서 몇 %p 차이로 모델의 우열을 말하면 안 되고, 평가 개수와 흔들림의 크기를 같이 봐야 함

### 남은 질문
- **Embedding 학습**
  - `nn.Embedding`의 가중치가 역전파를 통해 어떻게 업데이트되는지
  - 특정 Token ID에 해당하는 행에 gradient가 어떻게 전달되는지 직접 확인하기
- **학습 규모와 성능**
  - Smoke → Light로 사전 학습 규모를 늘리니 감성 분류 val 정확도가 49.69% → 56.25%로 조금 오름. Basic은 58.75%였음
  - 하지만 train loss만 0.48까지 내려가고 val loss는 0.69~0.71에서 멈춰 약한 과적합이 보임
  - 다만 같은 모델도 평가 문장에 따라 정확도가 6%p 넘게 흔들려서, 지금 차이가 규모의 효과인지는 알 수 없음
  - val 전체나 더 큰 평가 데이터로, 사전 학습 데이터나 분류 데이터 수를 늘렸을 때 val 성능이 실제로 오르는지 확인하기
- **표면 단어 의존**
  - Light와 Basic이 모두 '개재미없다'를 긍정으로 틀림. '재미' 같은 단어에 기대 판단하는지, 부정 표현이 들어간 문장만 모아 정확도를 재서 확인하기
- **깨진 글자(`�`)를 생성 단계에서 막기**
  - byte-level BPE라 한 글자의 bytes가 여러 token으로 나뉘고(Light merge의 약 32%가 불완전한 UTF-8 조각), 샘플링 중 글자를 완성하지 못하는 token이 오면 `�`가 생김. top-k로 꼬리를 자르면 줄지만 다양성도 같이 줄었음
  - 다음 token을 뽑기 전에, 지금 반쪽만 만들어진 글자 뒤에 각 후보를 붙여 보고 글자가 완성되지 않는 후보는 미리 빼 두면(확률 0), top-k처럼 멀쩡한 후보까지 자르지 않고 `�`만 없앨 수 있는지 확인하기
  - 실제 서비스의 출력 단계 buffering은 뽑힌 token은 그대로 두고 글자가 완성될 때까지 보여 주는 것만 미루므로, 이미 규칙이 깨진 조합은 여전히 `�`로 남는다. 생성 단계 masking은 깨지는 후보를 아예 뽑지 않아서 그 뒤에 이어지는 문맥까지 바뀐다. 이 차이 때문에 masking을 쓰면 `�` 외에 반복도(distinct-1)나 문장 흐름까지 달라지는지 같은 seed로 비교해 보기
  - 규칙을 지키는 후보들의 확률 합 p_ok로 −log p_ok를 보조 loss로 더하면, 작은 모델이 UTF-8 규칙을 더 빨리 배우는지
- **구현 효율**
  - 현재 BPE는 병합할 때마다 전체 빈도를 다시 계산하고, 텍스트 생성 시에도 이전 연산 결과를 재사용하지 않음
  - 실제 구현에서 사용하는 KV Cache 등의 최적화 방법 알아보기

### 더 발전시킬 수 있는 것

- 생성 단계 UTF-8 masking: 지금까지 생성된 bytes 중 덜 끝난 부분을 기준으로, 이어 붙였을 때 UTF-8이 깨지는 후보의 logit을 −inf로 막는다(JSON 형식 강제 같은 constrained decoding과 같은 방식). 실제 서비스는 출력 단계에서 덜 끝난 bytes를 buffer에 모았다가 글자가 완성되면 보여 준다.
- UTF-8 보조 loss: 규칙을 지키는 후보들의 확률 합 p_ok로 −log p_ok를 학습 loss에 더한다. mask가 상수라 정확도와 달리 미분이 가능하다. 다만 학습 데이터가 전부 올바른 UTF-8이라 cross entropy만으로도 결국 같은 방향으로 학습되므로, 작은 모델에서 규칙을 더 빨리 배우게 하는 효과가 있는지 확인이 필요하다.
- top-p(nucleus) 샘플링과 비교, prompt 여러 개와 Basic 모델로 확장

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
- 생성·평가 전에 `model.eval()` 호출하기
- 정확도는 일부 batch(`eval_iter`)가 아니라 평가 데이터 전체로 재고, 값을 고르는 데이터(tune)와 평가하는 데이터(eval)를 나누기
- 셀프체크는 교재 내용을 그대로 옮기기보다 작은 예시(token 10개, V=300)로 직접 계산해 보기
