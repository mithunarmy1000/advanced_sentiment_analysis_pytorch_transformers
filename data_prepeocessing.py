# ===================== IMPORTS =====================

import os
import re
from collections import Counter
import kagglehub
import pandas as pd
import torch
import torch.nn as nn
import math
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torch.utils.data import dataloader,dataset

# ===================== DEVICE =====================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# ===================== HYPERPARAMETERS =====================

MAX_LEN = 200
VOCAB_SIZE = 300
EMBED_DIM = 128
NUM_HEADS = 8
FF_DIM = 512
NUM_LAYERS = 4
DROPOUT = 0.2
BATCH_SIZE = 64
EPOCHS = 10
LR = 2e-4

# ===================== LOAD DATA =====================

path = kagglehub.dataset_download(
    "lakshmi25npathi/imdb-dataset-of-50k-movie-reviews"
)

csv_path = os.path.join(path, "IMDB Dataset.csv")

df = pd.read_csv(csv_path)

print(df.head())
print(df.shape)

# ===================== LABEL ENCODING =====================

df["sentiment"] = df["sentiment"].map(
    {
        "positive": 1,
        "negative": 0
    }
)

# ===================== CLEAN TEXT =====================

def clean_text(text):

    text = text.lower()

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(r"[^a-zA-Z ]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()

df["review"] = df["review"].apply(clean_text)

# ===================== BUILD VOCAB =====================

counter = Counter()

for sentence in df["review"]:
    counter.update(sentence.split())

most_common = counter.most_common(VOCAB_SIZE - 2)

word2idx = {
    "<PAD>": 0,
    "<UNK>": 1
}

for word, _ in most_common:
    word2idx[word] = len(word2idx)

idx2word = {v: k for k, v in word2idx.items()}

print("Vocabulary Size :", len(word2idx))

# ===================== ENCODE =====================

def encode(sentence):

    tokens = sentence.split()

    ids = []

    for word in tokens:
        ids.append(word2idx.get(word, 1))

    return ids

df["encoded"] = df["review"].apply(encode)

# ===================== PAD =====================

def pad(seq):

    if len(seq) >= MAX_LEN:
        return seq[:MAX_LEN]

    return seq + [0] * (MAX_LEN - len(seq))

df["encoded"] = df["encoded"].apply(pad)

# ===================== TRAIN TEST SPLIT =====================

X_train, X_test, y_train, y_test = train_test_split(

    df["encoded"].tolist(),

    df["sentiment"].tolist(),

    test_size=0.2,

    random_state=42,

    stratify=df["sentiment"]

)

print(len(X_train), len(X_test))

# ===================== DATASET =====================

class IMDBDataset(Dataset):

    def __init__(self, X, y):

        self.X = X
        self.y = y

    def __len__(self):

        return len(self.X)

    def __getitem__(self, idx):

        return (

            torch.tensor(self.X[idx], dtype=torch.long),

            torch.tensor(self.y[idx], dtype=torch.float32)

        )

# ===================== DATALOADER =====================

train_dataset = IMDBDataset(X_train, y_train)

test_dataset = IMDBDataset(X_test, y_test)

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True

)

test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False

)

# ===================== CHECK =====================

x_batch, y_batch = next(iter(train_loader))

print("Input Shape :", x_batch.shape)
print("Label Shape :", y_batch.shape)