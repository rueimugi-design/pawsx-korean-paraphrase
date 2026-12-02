"""
PAWS-X Korean — Model A / B / C сургалт ба үнэлгээ (CPU)
=========================================================

Өмнөх алхмуудад хийсэн зүйлсийг ашиглана (дахин Kiwi ажиллуулахгүй):
  - data/paws_x_ko_encoded   ← encoded_dataset.save_to_disk(...)
  - data/vocab_kiwi.json     ← зөвхөн Train-ээс үүсгэсэн Kiwi vocabulary

Хийх зүйл:
  0. Seed тогтоох, өгөгдөл ачаалах
  1. min_freq=2 тохиргоо (Train-д 1 удаа гарсан ID → <UNK>)
  2. Majority baseline (лавлах зорилгоор)
  3. Model A — Word Overlap (Jaccard) baseline, threshold-ыг Validation-аар сонгоно
  4. Model B — Siamese GRU (hidden 64)
  5. Model C — Siamese GRU (hidden 128)  ← B-ээс зөвхөн hidden size өөр
  6. Test дээр нэг удаа үнэлэх, confusion matrix, алдаатай жишээ хадгалах
  7. Шинэ өгүүлбэрийн хос таамаглах (Kiwi хэрэгтэй)

Ажиллуулах:
  python paws_models.py
  эсвэл Notebook дээр:  %run paws_models.py
"""
#%%
import os
import json
import time
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import TensorDataset, DataLoader
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

#%%
# ============================================================
# 0. Тохиргоо
# ============================================================
PROJECT_DIR = Path(os.environ.get(
    "PAWSX_PROJECT_DIR",
    Path.home() / "OneDrive" / "Desktop" / "Korean_PAWSX_Project",
))
ENCODED_DIR = PROJECT_DIR / "data" / "paws_x_ko_encoded"
VOCAB_PATH = PROJECT_DIR / "data" / "vocab_kiwi.json"
MODEL_DIR = PROJECT_DIR / "models"
RESULT_DIR = PROJECT_DIR / "results"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MIN_FREQ = 2          # 1 болговол min_freq хэрэглэхгүй (анхны vocab)
BATCH_SIZE = 32
EMBED_DIM = 100
DROPOUT = 0.2
LR = 1e-3
MAX_EPOCHS = 10
PATIENCE = 10         # Validation macro-F1 2 epoch сайжрахгүй бол зогсоно
DEVICE = torch.device("cpu")

EXPERIMENTS = {       # B ба C-ийн ялгаа нь зөвхөн hidden_size
    "B": {"hidden_size": 64},
    "C": {"hidden_size": 128},
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed()

#%%
# ============================================================
# 1. Өгөгдөл ба vocabulary ачаалах
# ============================================================
encoded = load_from_disk(str(ENCODED_DIR))
with open(VOCAB_PATH, encoding="utf-8") as f:
    vocab = json.load(f)
PAD_ID = vocab["<PAD>"]
UNK_ID = vocab["<UNK>"]
id_to_token = {i: t for t, i in vocab.items()}

print(encoded)
print("Vocabulary size (original):", len(vocab))


def to_tensors(split):
    s1 = torch.tensor(encoded[split]["input_ids1"], dtype=torch.long)
    s2 = torch.tensor(encoded[split]["input_ids2"], dtype=torch.long)
    y = torch.tensor(encoded[split]["label"], dtype=torch.long)
    return s1, s2, y


data = {split: to_tensors(split) for split in ["train", "validation", "test"]}

# ------------------------------------------------------------
# 1-1. min_freq: Train-д MIN_FREQ-ээс цөөн гарсан ID-г <UNK> болгоно.
#      Ингэснээр <UNK>-ийн embedding Train дээр сурагдана.
#      (Давтамжийг 41-ээр тайрсан Train дарааллаас тоолно.)
# ------------------------------------------------------------
train_ids = torch.cat([data["train"][0], data["train"][1]]).flatten().tolist()
id_counts = Counter(i for i in train_ids if i != PAD_ID)

remap = torch.arange(len(vocab), dtype=torch.long)
if MIN_FREQ > 1:
    for idx in range(len(vocab)):
        if idx in (PAD_ID, UNK_ID):
            continue
        if id_counts.get(idx, 0) < MIN_FREQ:
            remap[idx] = UNK_ID
    for split in data:
        s1, s2, y = data[split]
        data[split] = (remap[s1], remap[s2], y)

kept = sum(1 for idx in range(len(vocab))
           if idx in (PAD_ID, UNK_ID) or remap[idx] == idx)
print(f"\nMIN_FREQ = {MIN_FREQ}: effective vocabulary = {kept} "
      f"(<UNK>-д нэгтгэсэн ID: {len(vocab) - kept})")


def unk_rate(split):
    s1, s2, _ = data[split]
    ids = torch.cat([s1, s2]).flatten()
    real = ids[ids != PAD_ID]
    return (real == UNK_ID).float().mean().item() * 100


for split in ["train", "validation", "test"]:
    print(f"{split:<10} UNK rate (41-ээр тайрсны дараа): {unk_rate(split):.2f}%")


def lengths_of(x):
    return (x != PAD_ID).sum(dim=1)

#%%
# ============================================================
# 2. Үнэлгээний функцууд
# ============================================================
def evaluate_preds(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


def save_confusion(y_true, y_pred, name):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["0 (Not para)", "1 (Para)"])
    ax.set_yticks([0, 1], ["0 (Not para)", "1 (Para)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {name} (test)")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"confusion_{name}.png", dpi=150)
    plt.close(fig)
    return cm


results = []


#%%
# ============================================================
# 3. Majority baseline (лавлах)
# ============================================================
majority = int(torch.mode(data["train"][2]).values)
for split in ["validation", "test"]:
    y = data[split][2].numpy()
    m = evaluate_preds(y, np.full_like(y, majority))
    print(f"\n[Majority={majority}] {split}: acc={m['accuracy']:.4f}, "
          f"macro-F1={m['macro_f1']:.4f}")
y_te = data["test"][2].numpy()
y_va = data["validation"][2].numpy()
m_va = evaluate_preds(y_va, np.full_like(y_va, majority))
m_te = evaluate_preds(y_te, np.full_like(y_te, majority))
results.append({"model": "Majority", "val_acc": m_va["accuracy"],
                "val_macro_f1": m_va["macro_f1"], "test_acc": m_te["accuracy"],
                "test_macro_f1": m_te["macro_f1"], "params": 0,
                "setting": f"always {majority}"})


#%%
# ============================================================
# 4. Model A — Word Overlap (Jaccard) baseline
#    Хоёр өгүүлбэрийн морфем ID-ийн олонлогийн Jaccard:
#      J = |A ∩ B| / |A ∪ B|,  J >= threshold → 1 (paraphrase)
#    threshold-ыг зөвхөн Validation дээр сонгоно.
# ============================================================
def jaccard_scores(split):
    s1, s2, _ = data[split]
    scores = []
    for a, b in zip(s1.tolist(), s2.tolist()):
        A = {t for t in a if t != PAD_ID}
        B = {t for t in b if t != PAD_ID}
        union = A | B
        scores.append(len(A & B) / len(union) if union else 0.0)
    return np.array(scores)


jac = {split: jaccard_scores(split) for split in ["validation", "test"]}
best_t, best_f1 = 0.0, -1.0
for t in np.arange(0.0, 1.001, 0.01):
    f1 = f1_score(y_va, (jac["validation"] >= t).astype(int), average="macro")
    if f1 > best_f1:
        best_t, best_f1 = float(t), f1

pred_va_A = (jac["validation"] >= best_t).astype(int)
pred_te_A = (jac["test"] >= best_t).astype(int)
m_va = evaluate_preds(y_va, pred_va_A)
m_te = evaluate_preds(y_te, pred_te_A)
save_confusion(y_te, pred_te_A, "A")
print(f"\n[Model A] threshold={best_t:.2f} (Validation-аар сонгосон)")
print(f"  val : acc={m_va['accuracy']:.4f}, macro-F1={m_va['macro_f1']:.4f}")
print(f"  test: acc={m_te['accuracy']:.4f}, macro-F1={m_te['macro_f1']:.4f}")
print(f"  Jaccard mean (test) label0={jac['test'][y_te == 0].mean():.3f}, "
      f"label1={jac['test'][y_te == 1].mean():.3f}")
results.append({"model": "A (Word Overlap)", "val_acc": m_va["accuracy"],
                "val_macro_f1": m_va["macro_f1"], "test_acc": m_te["accuracy"],
                "test_macro_f1": m_te["macro_f1"], "params": 0,
                "setting": f"Jaccard threshold={best_t:.2f}"})



#%%
# ============================================================
# 5. Model B / C — Siamese GRU
#    - Хоёр өгүүлбэрт ИЖИЛ embedding + ИЖИЛ GRU (жин хуваалцана)
#    - pack_padded_sequence: PAD хэсгийг GRU алгасна
#    - Харьцуулах шинж: [u, v, |u - v|, u * v]
# ============================================================
class SiameseGRU(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, dropout, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.gru = nn.GRU(embed_dim, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 4, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2),
        )
        self.dropout = nn.Dropout(dropout)

    def encode(self, x):
        lengths = lengths_of(x).clamp(min=1).cpu()
        emb = self.dropout(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths, batch_first=True,
                                      enforce_sorted=False)
        _, h = self.gru(packed)          # h: [1, batch, hidden]
        return h.squeeze(0)               # [batch, hidden]

    def forward(self, x1, x2):
        u, v = self.encode(x1), self.encode(x2)
        features = torch.cat([u, v, torch.abs(u - v), u * v], dim=1)
        return self.classifier(features)  # [batch, 2] logits


def make_loader(split, shuffle):
    s1, s2, y = data[split]
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(TensorDataset(s1, s2, y), batch_size=BATCH_SIZE,
                      shuffle=shuffle, generator=g if shuffle else None)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds, probs = [], []
    for x1, x2, _ in loader:
        logits = model(x1.to(DEVICE), x2.to(DEVICE))
        p = torch.softmax(logits, dim=1)[:, 1]
        probs.append(p.cpu())
        preds.append(logits.argmax(dim=1).cpu())
    return torch.cat(preds).numpy(), torch.cat(probs).numpy()


def train_model(name, hidden_size):
    set_seed()
    model = SiameseGRU(len(vocab), EMBED_DIM, hidden_size, DROPOUT, PAD_ID).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader("train", shuffle=True)
    val_loader = make_loader("validation", shuffle=False)

    best_f1, wait, log = -1.0, 0, []
    best_path = MODEL_DIR / f"model_{name}.pt"
    print(f"\n[Model {name}] hidden={hidden_size}, params={n_params:,}")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        start, total_loss = time.time(), 0.0
        for x1, x2, y in train_loader:
            x1, x2, y = x1.to(DEVICE), x2.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x1, x2), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * y.size(0)
        train_loss = total_loss / len(train_loader.dataset)

        pred_va, _ = predict(model, val_loader)
        m = evaluate_preds(y_va, pred_va)
        sec = time.time() - start
        log.append({"epoch": epoch, "train_loss": train_loss,
                    "val_acc": m["accuracy"], "val_macro_f1": m["macro_f1"],
                    "seconds": sec})
        print(f"  epoch {epoch:2d} | loss {train_loss:.4f} | "
              f"val acc {m['accuracy']:.4f} | val macro-F1 {m['macro_f1']:.4f} | {sec:.0f}s")

        if m["macro_f1"] > best_f1:
            best_f1, wait = m["macro_f1"], 0
            torch.save(model.state_dict(), best_path)
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  Early stopping (best val macro-F1={best_f1:.4f})")
                break

    pd.DataFrame(log).to_csv(RESULT_DIR / f"train_log_{name}.csv", index=False)

    # Хамгийн сайн (Validation) жинг ачаалж Test дээр НЭГ удаа үнэлнэ
    model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
    pred_va, _ = predict(model, val_loader)
    pred_te, prob_te = predict(model, make_loader("test", shuffle=False))
    m_va = evaluate_preds(y_va, pred_va)
    m_te = evaluate_preds(y_te, pred_te)
    cm = save_confusion(y_te, pred_te, name)
    print(f"  TEST: acc={m_te['accuracy']:.4f}, macro-F1={m_te['macro_f1']:.4f}")
    print(f"  Confusion matrix (rows=true, cols=pred):\n{cm}")

    # Алдаатай жишээнүүдийг хадгалах (Error analysis-д)
    test_raw = encoded["test"]
    wrong = np.where(pred_te != y_te)[0]
    rows = []
    for i in wrong:
        rows.append({
            "id": test_raw[int(i)]["id"],
            "sentence1": test_raw[int(i)]["sentence1"],
            "sentence2": test_raw[int(i)]["sentence2"],
            "true": int(y_te[i]), "pred": int(pred_te[i]),
            "prob_paraphrase": round(float(prob_te[i]), 4),
            "jaccard": round(float(jac["test"][i]), 3),
            "len1": int(lengths_of(data["test"][0][i:i + 1])[0]),
            "len2": int(lengths_of(data["test"][1][i:i + 1])[0]),
        })
    pd.DataFrame(rows).to_csv(RESULT_DIR / f"errors_{name}.csv",
                              index=False, encoding="utf-8-sig")

    results.append({"model": f"{name} (Siamese GRU h={hidden_size})",
                    "val_acc": m_va["accuracy"], "val_macro_f1": m_va["macro_f1"],
                    "test_acc": m_te["accuracy"], "test_macro_f1": m_te["macro_f1"],
                    "params": n_params,
                    "setting": f"emb={EMBED_DIM}, hidden={hidden_size}, "
                               f"dropout={DROPOUT}, lr={LR}, min_freq={MIN_FREQ}"})
    return model


models = {}
for name, cfg in EXPERIMENTS.items():
    models[name] = train_model(name, cfg["hidden_size"])

summary = pd.DataFrame(results)
summary.to_csv(RESULT_DIR / "results_summary_v1.csv", index=False, encoding="utf-8-sig")
print("\n===== RESULTS SUMMARY =====")
print(summary.round(4).to_string(index=False))

#%%
# ============================================================
# 6. Шинэ өгүүлбэрийн хос таамаглах (Kiwi хэрэгтэй)
#    Өмнөх kiwi_tokenize_normalized()-тэй яг ижил дүрэм.
# ============================================================
MAX_LENGTH = encoded["train"][0]["input_ids1"].__len__()

try:
    import re
    import unicodedata
    from kiwipiepy import Kiwi
    kiwi = Kiwi()

    def kiwi_tokenize_normalized(sentence):
        result = []
        for token in kiwi.tokenize(sentence):
            word = unicodedata.normalize("NFC", token.form)
            if re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)?", word):
                word = word.lower()
            result.append(word)
        return result

    def encode_sentence(sentence):
        ids = [vocab.get(t, UNK_ID) for t in kiwi_tokenize_normalized(sentence)]
        ids = ids[:MAX_LENGTH]
        ids += [PAD_ID] * (MAX_LENGTH - len(ids))
        return remap[torch.tensor(ids, dtype=torch.long)]

    @torch.no_grad()
    def predict_pair(model, s1, s2):
        model.eval()
        x1 = encode_sentence(s1).unsqueeze(0)
        x2 = encode_sentence(s2).unsqueeze(0)
        prob = torch.softmax(model(x1, x2), dim=1)[0, 1].item()
        return int(prob >= 0.5), prob

    # ⚠️ Эдгээрийг ӨӨРСДИЙН зохиосон 5 хосоор солиорой (даалгаврын шаардлага).
    new_pairs = [
        ("나는 어제 엄마랑 저녁을 먹었다.", "어제 나는 엄마랑 저녁을 먹었다.", 1),
        ("민수는 아침에 학교에 갔다.", "민수는 아침에 도서관에 갔다.", 0),
        ("오늘 날씨가 매우 춥다.", "오늘은 기온이 많이 낮다.", 1),
        ("동생은 매일 아침 운동을 한다.", "동생은 매일 저녁 운동을 한다.", 0),
        ("나는 주말에 영화를 보았다.", "주말에 나는 영화를 감상했다.", 1)]
    rows = []
    for s1, s2, gold in new_pairs:
        row = {"sentence1": s1, "sentence2": s2, "expected": gold}
        for name, model in models.items():
            pred, prob = predict_pair(model, s1, s2)
            row[f"pred_{name}"] = pred
            row[f"prob_{name}"] = round(prob, 4)
        rows.append(row)
    new_df = pd.DataFrame(rows)
    new_df.to_csv(RESULT_DIR / "new_pairs_predictions.csv",
                  index=False, encoding="utf-8-sig")
    print("\n===== NEW PAIRS =====")
    print(new_df.to_string(index=False))
except ImportError:
    print("\nkiwipiepy олдсонгүй — шинэ өгүүлбэрийн таамаглалыг алгаслаа.")

print(f"\nБүх үр дүн хадгалагдсан: {RESULT_DIR}")
print(f"Загварууд хадгалагдсан: {MODEL_DIR}")

# %%
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

RESULT_DIR = Path.home() / "OneDrive" / "Desktop" / "Korean_PAWSX_Project" / "results"

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for name, color in [("B", "tab:blue"), ("C", "tab:orange")]:
    log = pd.read_csv(RESULT_DIR / f"train_log_{name}.csv")
    axes[0].plot(log["epoch"], log["train_loss"], marker="o", color=color, label=f"Model {name}")
    axes[1].plot(log["epoch"], log["val_macro_f1"], marker="o", color=color, label=f"Model {name}")
    best = log.loc[log["val_macro_f1"].idxmax()]
    axes[1].scatter(best["epoch"], best["val_macro_f1"], s=150, facecolors="none", edgecolors=color)
axes[0].set_title("Train loss")
axes[1].set_title("Validation macro-F1 (○ = best epoch)")
for ax in axes:
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULT_DIR / "learning_curves.png", dpi=150)
plt.show()
# %%
from IPython.display import Image, display
from pathlib import Path

RESULT_DIR = Path.home() / "OneDrive" / "Desktop" / "Korean_PAWSX_Project" / "results"
display(Image(filename=str(RESULT_DIR / "learning_curves.png")))
# %%
