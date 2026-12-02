# changes.md — 구현 내용 및 AI 사용 내역

개인 프로젝트 (팀원 없음)

## 1. 직접 수행·결정한 부분

- 주제 선정: PAWS-X Korean 패러프레이즈 판별
- 데이터 다운로드, 저장 경로 설정, 전체 코드 실행과 결과 확인
- 데이터 점검: 빈 문장 쌍 272개 발견 및 제거 결정
- 토큰화 비교 실험: 어절 단위(UNK 21.22%)와 Kiwi 형태소(UNK 8.26%)를 비교해 Kiwi를 선택
- 최대 길이 41 결정 (길이 분포의 95 퍼센타일)
- B/C 비교 조건 수정: B가 patience=2로 조기 종료되어, 두 모델 모두 10 epoch 학습으로 재실행
- 새 문장 5쌍 직접 작성 및 결과 해석
- 오류 분석 결과 검토, 보고서 작성

## 2. 외부 라이브러리

| 라이브러리 | 용도 |
|---|---|
| Hugging Face `datasets` | PAWS-X 다운로드, 저장, 전처리(`map`, `filter`) |
| `kiwipiepy` (Kiwi) | 한국어 형태소 분석 |
| PyTorch | Embedding, GRU, 학습 루프 |
| scikit-learn | accuracy, macro-F1, confusion matrix |
| pandas, matplotlib | 결과 표, 그래프 |

교수님 제공 코드는 사용하지 않았습니다.

## 3. AI 사용 내역

| 도구 | 사용 단계 | 내용 |
|---|---|---|
| ChatGPT | 주제 선정, 전처리 | 주제 비교, 데이터 다운로드·점검 코드, 어절/Kiwi 토큰화 및 어휘 구축 코드, 빈 문장 처리, 인코딩, PyTorch Dataset/DataLoader 코드 작성 보조 |
| Claude | 모델링, 분석 | 전처리 결과 검토, `paws_models.py`(모델 A/B/C, min_freq, pack_padded_sequence, 평가·저장 코드) 및 `make_token_examples.py` 작성 보조, 결과 해석, 오류 분류, README 초안 |

- AI가 제안한 코드는 모두 직접 실행해 출력 결과를 확인했습니다.
- 보고서의 모든 수치는 실제 실행 결과입니다.

## 4. 주요 변경 이력

| 단계 | 변경 | 이유 |
|---|---|---|
| 토큰화 | 어절 단위 → Kiwi 형태소 | valid UNK 21.22% → 8.26% |
| 데이터 | train 49,401 → 49,129 | 두 문장이 모두 빈 쌍 272개 제거 |
| 어휘 | min_freq 1 → 2 | train UNK가 0%라 `<UNK>` 임베딩이 학습되지 않는 문제 해결 |
| 모델 | PAD 위치를 건너뛰도록 `pack_padded_sequence` 적용 | 패딩이 GRU 은닉 상태를 오염시키는 문제 방지 |
| 실험 | patience 2 → 10 | B와 C의 학습 조건을 같게 하기 위해 |
