# Real-Time Computer Vision Inference Microservice

A production-style ML inference microservice built with **BentoML**, **PyTorch**, and **Pydantic**. This service wraps a pretrained Faster R-CNN object detection model into a low-latency REST API that outputs structured bounding box coordinates ready for frontend canvas rendering (e.g., React.js).

## Architecture Overview
1. **Input Validation:** Accepts image uploads via HTTP `POST /predict` using BentoML's native `PIL.Image` type handling.
2. **Preprocessing & Inference:** Converts images to RGB tensors and runs inference in `torch.no_grad()` evaluation mode using `FasterRCNN_ResNet50_FPN`.
3. **Post-Processing:** Filters low-confidence predictions (`score > 0.7`) and enforces strict JSON output schemas via **Pydantic** (`label`, `confidence`, `bbox`).

## Quickstart

### 1. Clone & Set Up Environment
\`\`\`bash
git clone <your-repo-url>
cd xray-inference-demo
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
\`\`\`

### 2. Install Dependencies
\`\`\`bash
pip install -r requirements.txt
\`\`\`

### 3. Start the Inference Server
\`\`\`bash
bentoml serve service:VisionInferenceService
\`\`\`
Navigate to `http://localhost:3000` to test the interactive Swagger UI and upload sample images.

## Example API Response
\`\`\`json
[
  {
    "label": "person",
    "confidence": 0.991,
    "bbox": [145.2, 62.8, 320.5, 480.1]
  }
]
\`\`\`
