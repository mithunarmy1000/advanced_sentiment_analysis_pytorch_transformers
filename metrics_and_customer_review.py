
from training_the_model import *

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ---------------- LOAD BEST MODEL ---------------- #

model.load_state_dict(
    torch.load(
        "best_transformer.pth",
        map_location=device
    )
)

model.to(device)

model.eval()

# ---------------- TEST ---------------- #

all_predictions = []

all_labels = []

with torch.no_grad():

    for x_batch, y_batch in test_loader:

        x_batch = x_batch.to(device)

        outputs = model(x_batch)

        predictions = (
            torch.sigmoid(outputs) > 0.5
        ).int()

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            y_batch.numpy()
        )

# ---------------- METRICS ---------------- #

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions
)

recall = recall_score(
    all_labels,
    all_predictions
)

f1 = f1_score(
    all_labels,
    all_predictions
)

print("\n==============================")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)

print("\nConfusion Matrix")
print(confusion_matrix(all_labels,all_predictions))

print("\nClassification Report")
print(classification_report(all_labels, all_predictions))

# ---------------- CUSTOM PREDICTION ---------------- #

def predict_review(review):

    review = clean_text(review)

    tokens = review.split()

    ids = []

    for word in tokens:

        ids.append(
            word2idx.get(word,1)
        )

    if len(ids) >= MAX_LEN:

        ids = ids[:MAX_LEN]

    else:

        ids = ids + [0] * (MAX_LEN-len(ids))

    x = torch.tensor(
        [ids],
        dtype=torch.long
    ).to(device)

    model.eval()

    with torch.no_grad():

        output = model(x)

        probability = torch.sigmoid(output).item()

    print("\nProbability :", probability)

    if probability >= 0.5:

        print("Prediction : Positive Review")

    else:

        print("Prediction : Negative Review")


# ---------------- EXAMPLES ---------------- #

predict_review(
    "This movie is absolutely amazing. I loved every scene."
)

predict_review(
    "Worst movie ever. Waste of time."
)