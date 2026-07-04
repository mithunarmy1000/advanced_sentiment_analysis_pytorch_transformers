
from data_prepeocessing import *

class PositionalEncoding(nn.Module):

    def __init__(self, embed_dim, max_len=5000):

        super().__init__()

        pe = torch.zeros(max_len, embed_dim)

        position = torch.arange(0, max_len).unsqueeze(1).float()

        div_term = torch.exp(
            torch.arange(0, embed_dim, 2).float()
            * (-math.log(10000.0) / embed_dim)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):

        return x + self.pe[:, :x.size(1)]


# ===================== ADVANCED TRANSFORMER =====================

class SentimentTransformer(nn.Module):

    def __init__(self):

        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE,
            EMBED_DIM,
            padding_idx=0
        )

        self.position = PositionalEncoding(
            EMBED_DIM,
            MAX_LEN
        )

        encoder_layer = nn.TransformerEncoderLayer(

            d_model=EMBED_DIM,

            nhead=NUM_HEADS,

            dim_feedforward=FF_DIM,

            dropout=DROPOUT,

            activation="gelu",

            batch_first=True

        )

        self.transformer = nn.TransformerEncoder(

            encoder_layer,

            num_layers=NUM_LAYERS

        )

        self.norm = nn.LayerNorm(EMBED_DIM)

        self.dropout = nn.Dropout(DROPOUT)

        self.classifier = nn.Sequential(

            nn.Linear(EMBED_DIM, 256),

            nn.GELU(),

            nn.Dropout(DROPOUT),

            nn.Linear(256, 64),

            nn.GELU(),

            nn.Dropout(DROPOUT),

            nn.Linear(64, 1)

        )

    def forward(self, x):

        # Padding mask
        mask = (x == 0)

        # Embedding
        x = self.embedding(x)

        # Positional Encoding
        x = self.position(x)

        # Transformer
        x = self.transformer(

            x,

            src_key_padding_mask=mask

        )

        # Layer Normalization
        x = self.norm(x)

        # Mean Pooling
        x = x.mean(dim=1)

        # Dropout
        x = self.dropout(x)

        # Classifier
        x = self.classifier(x)

        return x.squeeze(1)


# ===================== MODEL =====================

model = SentimentTransformer().to(device)

print(model)

# ===================== LOSS =====================

criterion = nn.BCEWithLogitsLoss()

# ===================== OPTIMIZER =====================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LR,

    weight_decay=1e-4

)

# ===================== LEARNING RATE SCHEDULER =====================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="min",

    factor=0.5,

    patience=2

)

# ===================== MODEL CHECK =====================

x_batch, y_batch = next(iter(train_loader))

x_batch = x_batch.to(device)

with torch.no_grad():

    outputs = model(x_batch)

print(outputs.shape)