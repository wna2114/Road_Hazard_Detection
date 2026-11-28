"""

CSC211 Machine Learning Training Code for Hazardous Road Conditions

Microsoft Copilot was used to give a template of the code.
"""
import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt

DATA_ROOT = Path("split_data")

# Predicted outputs
LABELS = [
    "pothole",
    "open_manhole",
    "cracks",
    "good_road"
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Hyperparameters
BATCH_SIZE = 50
EPOCHS = 5
# model learns by making tiny careful adjustments to its settings after every mistake
LEARNING_RATE = 0.001
# Stores all the knowledge the model has learned during training.
WEIGHTS_FILE = "fc_weights.pt"


# Makes all input images all the same exact size and format
# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# -----------------------------
# Dataset
# -----------------------------
class RoadDataset(Dataset):

    def __init__(self, split):

        with open(

            DATA_ROOT / f"ground_truth_{split}.csv",
            newline="",
            encoding="utf-8"
        ) as f:

            self.rows = list(csv.DictReader(f))

        self.split = split

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]
        # Image Input
        image = Image.open(
            DATA_ROOT / self.split / "images" / row["filename"]
        ).convert("RGB")

        image = transform(image)

        label = LABELS.index(
            row["ground_truth"]
        )

        return image, label


# -----------------------------
# Create model
# -----------------------------
def create_model():
    # Load pre-trained model resnet18
    # Decided to use resnet because we want the highest possible accuracy for images
    # Feature extraction Backbone
    model = models.resnet18(
        # Use the model's default weights
        weights=models.ResNet18_Weights.DEFAULT
    )

    # Freezes pretrained layers
    for param in model.parameters():
        param.requires_grad = False

    # classification layer
    model.fc = torch.nn.Linear(
        model.fc.in_features,
        len(LABELS)
    )

    return model.to(DEVICE)


# -----------------------------
# Training
# -----------------------------
def train():

    train_loader = DataLoader(
        RoadDataset("train"),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    valid_loader = DataLoader(
        RoadDataset("valid"),
        batch_size=BATCH_SIZE
    )

    model = create_model()

    loss_fn = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.fc.parameters(),
        lr=LEARNING_RATE
    )

    train_losses = []
    valid_losses = []

    best_val_acc = 0

    for epoch in range(EPOCHS):

        train_correct = 0
        train_total = 0
        total_loss = 0

        model.train()

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = loss_fn(outputs, labels)
            predictions = outputs.argmax(dim=1)

            train_correct += (predictions == labels).sum().item()
            train_total += len(labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_losses.append(
            total_loss / len(train_loader)
        )
        train_accuracy = train_correct / train_total
        # Validation
        model.eval()

        correct = 0
        total = 0
        val_loss = 0

        with torch.no_grad():

            for images, labels in valid_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                loss = loss_fn(outputs, labels)
                val_loss += loss.item()


                predictions = outputs.argmax(dim=1)

                correct += (
                    predictions == labels
                ).sum().item()

                total += len(labels)

        accuracy = correct / total

        valid_losses.append(
            val_loss / len(valid_loader)
        )

        print(
            f"Epoch {epoch + 1}: "
            f"Training Accuracy = {train_accuracy:.3f}, "
            f"Validation Accuracy = {accuracy:.3f}"
        )

        if accuracy > best_val_acc:

            best_val_acc = accuracy

            torch.save(
                model.fc.state_dict(),
                WEIGHTS_FILE
            )
    #
    # plt.plot(train_losses, label="Train Loss")
    # plt.plot(valid_losses, label="Validation Loss")
    #
    # plt.xlabel("Epoch")
    # plt.ylabel("Loss")
    # plt.legend()
    #
    # plt.savefig("training_curve.png")
    #
    # print("Training complete")


if __name__ == "__main__":
    train()
