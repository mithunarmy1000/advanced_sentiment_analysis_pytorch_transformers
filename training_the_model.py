
import data_loader_and_tester
from data_loader_and_tester import *
# ===================== TRAINING =====================

best_loss = float("inf")

patience = 3

counter = 0

train_losses = []

valid_losses = []

for epoch in range(EPOCHS):

    # ---------------- TRAIN ---------------- #

    model.train()

    train_loss = 0

    train_correct = 0

    train_total = 0

    for x_batch, y_batch in train_loader:

        x_batch = x_batch.to(device)

        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(x_batch)

        loss = criterion(outputs, y_batch)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

        predictions = (torch.sigmoid(outputs) > 0.5).float()

        train_correct += (predictions == y_batch).sum().item()

        train_total += y_batch.size(0)

    train_loss /= len(train_loader)

    train_acc = 100 * train_correct / train_total

    # ---------------- VALIDATION ---------------- #

    model.eval()

    valid_loss = 0

    valid_correct = 0

    valid_total = 0

    with torch.no_grad():

        for x_batch, y_batch in test_loader:

            x_batch = x_batch.to(device)

            y_batch = y_batch.to(device)

            outputs = model(x_batch)

            loss = criterion(outputs, y_batch)

            valid_loss += loss.item()

            predictions = (torch.sigmoid(outputs) > 0.5).float()

            valid_correct += (predictions == y_batch).sum().item()

            valid_total += y_batch.size(0)

    valid_loss /= len(test_loader)

    valid_acc = 100 * valid_correct / valid_total

    train_losses.append(train_loss)

    valid_losses.append(valid_loss)

    scheduler.step(valid_loss)

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Train Loss:{train_loss:.4f} | "
        f"Train Acc:{train_acc:.2f}% | "
        f"Valid Loss:{valid_loss:.4f} | "
        f"Valid Acc:{valid_acc:.2f}%"
    )

    # ---------------- SAVE BEST MODEL ---------------- #

    if valid_loss < best_loss:

        best_loss = valid_loss

        counter = 0

        torch.save(
            model.state_dict(),
            "best_transformer.pth"
        )

        print("Best Model Saved")

    else:

        counter += 1

        print(f"EarlyStopping Counter : {counter}/{patience}")

        if counter >= patience:

            print("Early Stopping")

            break

print("Training Completed")