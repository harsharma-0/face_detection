# Drone Face Recognition System

Real-time face recognition system designed for drone-mounted cameras. Built with PyTorch, ArcFace loss, and FAISS for fast nearest-neighbor search, with an edge deployment path via ONNX/TensorRT for embedded platforms like NVIDIA Jetson.

## Features

- **ArcFace-based training** — learns discriminative face embeddings using angular margin loss
- **Flexible backbones** — MobileNetV3-Large or EfficientNet-B0, with ImageNet pretraining
- **Automatic face alignment** — landmark-based affine alignment to 112x112 canonical view
- **FAISS vector database** — inner-product search over L2-normalized embeddings for sub-millisecond lookup
- **Real-time streaming** — webcam, RTSP, and CSI (GStreamer) video sources with configurable FPS target
- **Augmentation pipeline** — Albumentations-based augmentations (flip, blur, dropout, color jitter)
- **Edge deployment** — ONNX export with optional FP16/INT8 quantisation for Jetson Nano/Orin
- **Single YAML config** — one `configs/config.yaml` drives every stage of the pipeline

## Prerequisites

- Python 3.10+
- CUDA-capable GPU recommended for training (CPU fallback supported)
- For edge deployment: NVIDIA Jetson with JetPack 5.x+ or any ONNX Runtime-compatible device

## Installation

```bash
git clone <repo-url> drone-face-recognition
cd drone-face-recognition
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For edge devices only:

```bash
pip install -r requirements_edge.txt
```

## Quick Start

### 1. Prepare Data

Organize face images into person-named subdirectories:

```
data/raw/
├── alice/
│   ├── 001.jpg
│   ├── 002.jpg
│   └── ...
├── bob/
│   ├── 001.jpg
│   └── ...
└── charlie/
    └── ...
```

Aim for at least 10 images per person. Varied angles and lighting improve accuracy.

### 2. Run Preprocessing

Detect, align, and crop faces from the raw images:

```bash
python -m src.data_pipeline --config configs/config.yaml
```

Processed faces are written to `data/processed/<person_name>/`.

### 3. Train

Train the ArcFace embedding model:

```bash
python -m src.train --config configs/config.yaml
```

Checkpoints are saved to `models/weights/`. TensorBoard logs go to `runs/`.

### 4. Build Database

Generate per-person average embeddings and build a FAISS index:

```bash
python -m src.build_db --config configs/config.yaml
```

Outputs:
- `database/embeddings/faiss.index` — FAISS inner-product index
- `database/embeddings/metadata.json` — index ID to person name mapping

### 5. Run Stream

Launch real-time recognition on a video source:

```bash
python -m src.stream --config configs/config.yaml
```

Press `q` to quit the display window.

## Edge Deployment

Export the trained model to ONNX for edge inference:

```bash
python -m edge.export_model --config configs/config.yaml
```

On the target device, run inference with the lightweight edge runtime:

```bash
python -m edge.edge_runner --config configs/config.yaml
```

The edge pipeline uses ONNX Runtime (with optional TensorRT EP) and requires only the packages in `requirements_edge.txt`.

## Configuration

All settings live in `configs/config.yaml`. Key sections:

| Section      | Purpose                                                      |
|-------------|--------------------------------------------------------------|
| `data`      | Raw/processed paths, image size, validation split            |
| `model`     | Backbone choice, embedding dimension, ArcFace hyperparameters|
| `training`  | Epochs, LR, scheduler, batch size, checkpoint directory      |
| `database`  | FAISS index/metadata paths, similarity threshold, top-k      |
| `inference` | Detector model, confidence threshold, max faces per frame    |
| `stream`    | Video source (webcam/RTSP/CSI), FPS target, display toggle   |
| `edge`      | Export format, quantisation, precision                        |
| `logging`   | Log level, TensorBoard toggle                                |

## Project Structure

```
drone-face-recognition/
├── configs/
│   └── config.yaml            # Central configuration
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py       # Preprocessing, alignment, dataset, dataloaders
│   ├── model.py               # FaceEmbedder, ArcFaceLoss, FaceRecognitionModel
│   ├── train.py               # Training loop with validation
│   ├── build_db.py            # FAISS index builder
│   ├── stream.py              # Real-time video stream runner
│   └── utils.py               # Config loader, logging, drawing helpers
├── edge/
│   └── __init__.py            # Edge deployment modules
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py       # Data pipeline and preprocessing tests
│   ├── test_inference.py      # Inference pipeline and FAISS search tests
│   └── test_db.py             # Database building and similarity tests
├── data/
│   ├── raw/                   # Raw images organised by person
│   └── processed/             # Aligned and cropped faces
├── database/
│   └── embeddings/            # FAISS index and metadata
├── models/
│   └── weights/               # Training checkpoints and exported models
├── requirements.txt           # Full dependency list
├── requirements_edge.txt      # Minimal edge device dependencies
└── README.md
```

## Running Tests

```bash
pytest tests/ -v
```

Tests use fixtures with random noise images and mock objects — no GPU or real face data required.

## License

MIT
