import bentoml
import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from pydantic import BaseModel

class DetectionBox(BaseModel):
    label: str
    confidence: float
    bbox: list[float]  # [x_min, y_min, x_max, y_max]

@bentoml.service(
    resources={"cpu": "2"},
    traffic={"timeout": 10},
)
class VisionInferenceService:
    def __init__(self):
        # Load pretrained model & evaluation mode
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        self.model = fasterrcnn_resnet50_fpn(weights=weights)
        self.model.eval()
        self.preprocess = weights.transforms()
        self.categories = weights.meta["categories"]

    @bentoml.api
    def predict(self, image: Image.Image) -> list[DetectionBox]:
        # Convert to RGB & apply transforms
        img_rgb = image.convert("RGB")
        tensor = self.preprocess(img_rgb).unsqueeze(0)

        with torch.no_grad():
            outputs = self.model(tensor)[0]

        results = []
        for box, label_idx, score in zip(outputs["boxes"], outputs["labels"], outputs["scores"]):
            if score > 0.7:  # Confidence threshold
                results.append(
                    DetectionBox(
                        label=self.categories[label_idx],
                        confidence=round(float(score), 3),
                        bbox=[round(float(coord), 2) for coord in box.tolist()],
                    )
                )
        return results
