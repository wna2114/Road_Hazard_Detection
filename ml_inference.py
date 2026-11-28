"""

CSC211 Machine Learning Inference Code for Hazardous Road Conditions

Microsoft Copilot was used to give a template of the code.
"""
import csv
import torch
from torchvision import models, transforms
from PIL import Image

LABELS = [
    "pothole",
    "open_manhole",
    "crack",
    "good_road"
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


def load_model():

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    model.fc = torch.nn.Linear(
        model.fc.in_features,
        len(LABELS)
    )

    model.fc.load_state_dict(
        torch.load(
            "fc_weights.pt",
            map_location=DEVICE
        )
    )

    model = model.to(DEVICE)

    model.eval()

    return model


def predict(image_path):

    model = load_model()

    image = Image.open(
        image_path
    ).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(DEVICE)

    with torch.no_grad():

        output = model(image)

        prediction = output.argmax(dim=1).item()

    return LABELS[prediction]

if __name__ == "__main__":

    with open(
            "split_data/ground_truth_test.csv",
            newline="",
            encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))

    sample_image = "C:/Users/wania/Desktop/csc211/split_data/test/images/360_F_916445076_KAGVDE2nuHOIxNARmepMJTgHQqd9Y7y0.jpg"

    predicted = predict(sample_image)

    print("Prediction:", predicted)
