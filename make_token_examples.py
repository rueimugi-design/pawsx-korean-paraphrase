"""
문장 → 토큰 → ID 예시 3개 생성 (과제 요구사항: 어휘 구축 단계)

실행:  python make_token_examples.py   (또는 노트북에서 %run make_token_examples.py)
결과:  results/token_id_examples.txt
"""
import os
import re
import json
import unicodedata
from pathlib import Path

from datasets import load_from_disk
from kiwipiepy import Kiwi

PROJECT_DIR = Path(os.environ.get(
    "PAWSX_PROJECT_DIR",
    Path.home() / "OneDrive" / "Desktop" / "Korean_PAWSX_Project",
))
ENCODED_DIR = PROJECT_DIR / "data" / "paws_x_ko_encoded"
VOCAB_PATH = PROJECT_DIR / "data" / "vocab_kiwi.json"
OUT_PATH = PROJECT_DIR / "results" / "token_id_examples.txt"
MAX_LENGTH = 41

kiwi = Kiwi()
with open(VOCAB_PATH, encoding="utf-8") as f:
    vocab = json.load(f)
PAD_ID, UNK_ID = vocab["<PAD>"], vocab["<UNK>"]
encoded = load_from_disk(str(ENCODED_DIR))


def kiwi_tokenize_normalized(sentence):
    result = []
    for token in kiwi.tokenize(sentence):
        word = unicodedata.normalize("NFC", token.form)
        if re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)?", word):
            word = word.lower()
        result.append(word)
    return result


def describe(title, sentence):
    tokens = kiwi_tokenize_normalized(sentence)
    ids = [vocab.get(t, UNK_ID) for t in tokens]
    unk_tokens = [t for t, i in zip(tokens, ids) if i == UNK_ID]
    padded = ids[:MAX_LENGTH] + [PAD_ID] * max(0, MAX_LENGTH - len(ids))
    lines = [
        f"===== {title} =====",
        f"문장      : {sentence}",
        f"토큰 ({len(tokens)}개): {tokens}",
        f"ID        : {ids}",
        f"<UNK> 토큰: {unk_tokens if unk_tokens else '없음'}",
        f"패딩 후 ({MAX_LENGTH}): {padded}",
        "",
    ]
    return "\n".join(lines)


# 예시 1: Train 문장 (모든 토큰이 어휘에 있음)
s1 = encoded["train"][0]["sentence1"]

# 예시 2: Validation 문장 중 <UNK>가 포함된 첫 문장 (OOV 처리 확인)
s2 = None
for ex in encoded["validation"]:
    toks = kiwi_tokenize_normalized(ex["sentence1"])
    if any(t not in vocab for t in toks):
        s2 = ex["sentence1"]
        break

# 예시 3: 직접 만든 문장
s3 = "철수가 영희에게 책을 주었다."

output = "\n".join([
    f"Vocabulary size: {len(vocab)}  (<PAD>={PAD_ID}, <UNK>={UNK_ID})\n",
    describe("예시 1: Train 문장", s1),
    describe("예시 2: Validation 문장 (OOV 포함)", s2),
    describe("예시 3: 직접 만든 문장", s3),
])
print(output)
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(output, encoding="utf-8")
print(f"저장 완료: {OUT_PATH}")
