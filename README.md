# PAWS-X 한국어 문장 패러프레이즈 판별 (Siamese GRU)

딥러닝자연어처리 기말 프로젝트

두 한국어 문장이 같은 의미(paraphrase)인지 판별하는 이진 분류 문제입니다.
Kiwi 형태소 분석으로 train 데이터에서만 어휘를 구축하고,
단어 겹침 baseline(A)과 Siamese GRU 모델(B, C)을 비교했습니다.

| 항목 | 내용 |
|---|---|
| 데이터 | PAWS-X Korean (Hugging Face `paws-x`, config `ko`) |
| 라벨 | 0 = Not paraphrase, 1 = Paraphrase |
| 토큰화 | Kiwi 형태소 분석 (`kiwipiepy`) |
| 모델 | A: 단어 겹침(Jaccard) / B: Siamese GRU (hidden 64) / C: Siamese GRU (hidden 128) |
| 평가 | Accuracy, Macro-F1, Confusion Matrix |
| 환경 | Windows, Python, PyTorch 2.5.1, CPU |

---

## 1. 폴더 구조

```
Korean_PAWSX_Project/
├── README.md
├── changes.md                  # 직접 구현한 부분, AI 사용 내역
├── requirements.txt
├── notebooks/
│   └── 01_preprocessing.ipynb  # 다운로드, 정제, Kiwi 토큰화, 어휘 구축, 인코딩
├── paws_models.py              # 모델 A/B/C 학습·평가, 오류 저장, 새 문장 예측
├── make_token_examples.py      # 문장 → 토큰 → ID 예시 3개
├── data/
│   ├── vocab.json              # 어절 단위 어휘 (비교용, 74,293)
│   └── vocab_kiwi.json         # Kiwi 형태소 어휘 (최종 사용, 39,053)
└── results/                    # 결과 표, 그래프, 오류 목록
```

원본 데이터(`data/paws_x_ko/`), 인코딩 데이터(`data/paws_x_ko_encoded/`),
모델 가중치(`models/*.pt`)는 용량 문제로 저장소에 포함하지 않았습니다.
아래 실행 방법으로 다시 만들 수 있습니다.

## 2. 설치

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## 3. 실행 방법

1. **전처리** — `notebooks/01_preprocessing.ipynb`를 처음부터 끝까지 실행합니다.
   - Hugging Face에서 PAWS-X Korean 다운로드 → `data/paws_x_ko/`
   - 두 문장이 모두 빈 train 쌍 272개 제거
   - Kiwi 토큰화, train 데이터만으로 어휘 구축 → `data/vocab_kiwi.json`
   - 최대 길이 41로 잘라내기·패딩 → `data/paws_x_ko_encoded/`
2. **모델 학습·평가**
   ```bash
   python paws_models.py
   ```
3. **토큰 → ID 예시**
   ```bash
   python make_token_examples.py
   ```

> 경로는 `~/OneDrive/Desktop/Korean_PAWSX_Project`가 기본값입니다.
> 다른 위치에서 실행할 때는 환경변수 `PAWSX_PROJECT_DIR`로 지정합니다.
> 재현성을 위해 seed = 42로 고정했습니다.

## 4. 데이터

| 분할 | 원본 | 정제 후 | label 0 | label 1 |
|---|---|---|---|---|
| Train | 49,401 | 49,129 (빈 쌍 272개 제거) | 55.81% | 44.19% |
| Validation | 2,000 | 2,000 | 58.00% | 42.00% |
| Test | 2,000 | 2,000 | 55.20% | 44.80% |

## 5. 어휘 구축

| 토큰화 방식 | 어휘 크기 | Valid UNK | Test UNK |
|---|---|---|---|
| 어절 단위 (공백 + 정규식) | 74,293 | 21.22% | 22.40% |
| **Kiwi 형태소 (최종)** | **39,053** | **8.26%** | **7.96%** |

- 어휘는 **train 데이터에서만** 구축했습니다 (`<PAD>` = 0, `<UNK>` = 1).
- 모델 학습 시 `min_freq = 2`를 적용했습니다. train에서 1번만 나온 형태소 2,093개를 `<UNK>`로 합쳐 `<UNK>` 임베딩도 학습되도록 했습니다 (유효 어휘 36,960).
- 최대 길이 41 = train 문장 길이(형태소 수)의 95 퍼센타일입니다.

## 6. 결과 (Test)

| 모델 | Accuracy | Macro-F1 | 비고 |
|---|---|---|---|
| Majority (참고) | 0.5520 | 0.3557 | 항상 0 예측 |
| A. 단어 겹침 (Jaccard) | 0.5430 | 0.4775 | threshold 0.69 (valid로 선택) |
| B. Siamese GRU (h=64) | 0.5350 | 0.5231 | best epoch 4 |
| **C. Siamese GRU (h=128)** | **0.5625** | **0.5603** | best epoch 9 |

- B와 C는 hidden size만 다르며, 둘 다 10 epoch을 학습했습니다. 최적 epoch는 valid macro-F1로 골랐고, test는 한 번만 평가했습니다.
- Jaccard 평균은 label 0이 0.525, label 1이 0.549로 거의 같습니다. PAWS는 어휘 중복으로 구분할 수 없도록 설계된 데이터입니다.
- train loss는 계속 감소했지만 valid macro-F1은 약 0.56에서 정체되어 과적합이 나타났습니다 (`results/learning_curves.png`).

## 7. 결과 파일 (`results/`)

| 파일 | 내용 |
|---|---|
| `results_summary.csv` | 모델별 valid/test 성능 |
| `train_log_B.csv`, `train_log_C.csv` | epoch별 loss와 valid 성능 |
| `learning_curves.png` | 학습 곡선 |
| `confusion_A.png`, `confusion_B.png`, `confusion_C.png` | 혼동 행렬 |
| `errors_B.csv`, `errors_C.csv` | test 오답 목록 (오류 분석용) |
| `new_pairs_predictions.csv` | 직접 만든 새 문장 5쌍 예측 |
| `token_id_examples.txt` | 문장 → 토큰 → ID 예시 |
