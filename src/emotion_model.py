"""
emotion_model.py
-----------------
A compact CNN (PyTorch) for facial-expression classification, trained in the
style of FER2013 (48x48 grayscale faces, 7 classes). This is the "emotion
branch" of the distress-detection pipeline.

Classes: 0=Angry 1=Disgust 2=Fear 3=Happy 4=Sad 5=Surprise 6=Neutral

DISTRESS_WEIGHTS maps each emotion to how strongly it indicates a person may
be in danger/distress. Fear and Sad dominate; Surprise/Angry contribute
partially (could be alarm or could be a normal reaction); Happy/Neutral/
Disgust contribute ~0.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

DISTRESS_WEIGHTS = torch.tensor([
    0.55,   # Angry
    0.10,   # Disgust
    1.00,   # Fear
    0.00,   # Happy
    0.85,   # Sad
    0.45,   # Surprise
    0.00,   # Neutral
])


class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()

        self.backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        

        self.backbone.fc = nn.Linear(
            self.backbone.fc.in_features,
            num_classes
        )

    def forward(self, x):
        return self.backbone(x)

    @torch.no_grad()
    def distress_score(self, x):
        probs = F.softmax(self(x), dim=1)
        weights = DISTRESS_WEIGHTS.to(x.device)
        return (probs * weights).sum(dim=1)


def load_emotion_model(weights_path: str = None, device: str = "cpu") -> EmotionCNN:
    """Loads the model. If weights_path is None or missing, returns a randomly
    initialised network — the pipeline will detect this and fall back to a
    landmark-based heuristic instead (see distress_pipeline.py)."""
    model = EmotionCNN()
    if weights_path:
        try:
            state = torch.load(weights_path, map_location=device)
            model.load_state_dict(state)
        except FileNotFoundError:
            return None
    model.to(device)
    model.eval()
    return model
