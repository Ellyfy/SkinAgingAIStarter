# AGEL | Expression-Aware AI Facial Wrinkle Monitoring

![Version](https://img.shields.io/badge/Version-1.0-blue)
![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![FastAPI](https://img.shields.io/badge/FastAPI-Model%20Serving-green)
![CUDA](https://img.shields.io/badge/CUDA-GPU%20Accelerated-76B900)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-brightgreen)

**An end-to-end AI application integrating computer vision,
deep learning, and expression-aware facial analysis.**

## Overview

AGEL is a facial wrinkle monitoring platform designed to
investigate how facial expressions influence AI-generated
wrinkle measurements.

Rather than relying on a single image-based score, AGEL
combines semantic facial segmentation, learned wrinkle
detection, facial expression representation, and personalized
longitudinal analysis.

The application delivers GPU-backed AI inference through
a modular FastAPI service and a mobile-friendly web interface.

## Key Features

- **AI-powered wrinkle segmentation:** Pixel-level predictions
  using a pretrained Stage-2 U-Net.
- **Regional facial analysis:** Wrinkle-density measurements
  across eight facial regions.
- **Expression-aware monitoring:** Sixteen selectable expression
  labels and expression-specific historical trends.
- **Expression Research Lab:** Paired neutral-versus-expressive
  image analysis using SMIRK expression representations.
- **Guided image acquisition:** Mobile selfie capture with
  positioning and image-quality guidance.
- **Personalized analytics:** Profile-based measurement history
  and interactive result visualization.
- **Remote AI inference:** Private HTTPS access from authorized
  mobile devices.

## Technology Stack

| Layer | Technologies |
|---|---|
| Deep learning | PyTorch, CUDA, TorchVision, TIMM |
| AI models | BiSeNet, FFHQ-Wrinkle U-Net, SMIRK |
| Computer vision | OpenCV, MediaPipe, Pillow, Scikit-image |
| Scientific computing | NumPy, SciPy |
| Backend | Python, FastAPI, Uvicorn, Pydantic |
| Frontend | HTML, CSS, JavaScript, PWA |
| Database | SQLite |
| Deployment | GPU-backed server, Tailscale Serve, HTTPS |
| Version control | Git, GitHub |

## System Architecture

```mermaid
flowchart TD
    A[Web Browser / Mobile Client] --> B[FastAPI Service]
    B --> C[Image Validation and Quality Assessment]
    C --> D[Face Detection and Cropping]

    D --> E[BiSeNet Facial Parsing]
    E --> F[RGB and Texture Map]
    F --> G[FFHQ-Wrinkle U-Net]
    G --> H[Overall and Regional Density]

    D --> I[MediaPipe FaceMesh]
    I --> J[Facial Alignment]
    J --> K[SMIRK Encoder]
    K --> L[Expression Parameters]

    H --> M[Structured Analysis Results]
    L --> M
    M --> N[Dashboard and Visualization]
    M --> O[SQLite Measurement History]
    M --> P[Expression Research Lab]
```

The wrinkle-analysis and expression-analysis components
are logically independent. SMIRK failures do not interrupt
the primary wrinkle-analysis workflow.

## AI Models

| Model | Input | Contribution |
|---|---|---|
| BiSeNet | 512 x 512 RGB | 19-class semantic facial parsing |
| FFHQ-Wrinkle U-Net | 1024 x 1024 RGB + texture | Binary wrinkle segmentation |
| SMIRK Encoder | 224 x 224 aligned RGB | 50 expression coefficients, jaw, eyelid and pose parameters |
| MediaPipe | Facial images | Landmark detection and capture guidance |

AGEL integrates pretrained neural networks through custom
model adapters. The project focuses on inference engineering,
model integration, and application development rather than
training new neural networks.

## Engineering Highlights

- Modular model adapters with checkpoint management.
- GPU-aware inference with CPU device selection.
- Model-specific preprocessing and input normalization.
- Semantic masking to restrict measurements to valid facial skin.
- Gabor-based fallback when learned wrinkle inference fails.
- Structured API responses and experimental comparison safeguards.
- Method-versioned, profile-aware measurement persistence.
- Responsive camera interface and progressive web application support.

## Measurement Methodology

Wrinkle density is calculated from the predicted segmentation
mask within valid facial skin:

```math
D = 100 \times \frac{N_{\mathrm{wrinkle}}}{N_{\mathrm{skin}}}
```

The same calculation is applied to individual facial regions.

For paired expression analysis:

```math
\Delta D = D_{\mathrm{expressive}} - D_{\mathrm{neutral}}
```

SMIRK expression vectors are compared using Euclidean distance:

```math
d = \sqrt{\sum_{i=1}^{50}(e_i^{\mathrm{expressive}}-e_i^{\mathrm{neutral}})^2}
```

These measurements provide descriptive expression-associated
differences, not clinical severity or biological age estimates.

## Experimental Results

Initial evaluation included 14 quality-passing, expression-labeled
measurements associated with a selected profile.

| Expression | Mean wrinkle density | Samples |
|---|---:|---:|
| Neutral | 0.61% | 5 |
| Smiling | 0.59% | 1 |
| Broad smile | 0.85% | 2 |
| Laughing | 1.21% | 1 |
| Frowning | 0.88% | 1 |
| Surprised | 0.33% | 1 |
| Mouth open | 0.71% | 1 |
| Winking | 1.12% | 2 |

### Paired Expression Analysis

A neutral-versus-laughing comparison produced:

| Metric | Observed result |
|---|---:|
| Neutral wrinkle density | 0.65% |
| Laughing wrinkle density | 1.21% |
| Overall difference | +0.56 percentage points |
| SMIRK expression-vector distance | 4.5557 |
| Regions with increased density | 7 of 8 |

These exploratory results illustrate the behavior of the
integrated pipeline. They do not establish clinical accuracy,
causality, or validated segmentation performance.

## Installation

### 1. Clone the repository

```powershell
git clone --recurse-submodules https://github.com/Ellyfy/SkinAgingAIStarter.git
cd SkinAgingAIStarter
```

### 2. Configure the Python environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

For a compatible NVIDIA GPU:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
```

For other hardware, see the
[PyTorch installation guide](https://pytorch.org/get-started/locally/).

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Reference environment: Windows, Python 3.12.10,
NVIDIA Quadro T1000, PyTorch 2.11.0 and CUDA 13.0.

The application was demonstrated in this environment.
Fresh-environment dependency resolution remains unverified;
the reference environment also has known dependency conflicts.

### 3. Configure external models

```powershell
git submodule update --init --recursive

git clone https://github.com/labhai/ffhq-wrinkle-dataset.git external/ffhq-wrinkle-dataset
git -C external/ffhq-wrinkle-dataset checkout aa3c66c819c91034c72b5272caece92de545257f

git clone https://github.com/georgeretsi/smirk.git external/smirk
git -C external/smirk checkout c7de404c4389f073906a6db1adabf62efcea3f35
```

Download pretrained checkpoints from their original repositories,
following the respective licensing and installation instructions.

Required checkpoint paths:

```text
external/
  face-parsing/
    weights/resnet18.pt

  ffhq-wrinkle-dataset/
    pretrained_ckpt/
      stage2_wrinkle_finetune_unet/
        stage2_unet.pth

  smirk/
    pretrained_models/SMIRK_em1.pt
```

Model weights are not distributed with this repository.

### 4. Start the application

```powershell
$env:SMIRK_ENABLED = "1"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- Dashboard: http://127.0.0.1:8000/dashboard
- API documentation: http://127.0.0.1:8000/docs
- Service status: http://127.0.0.1:8000/health

Verify successful inference with a test image.

## API Reference

| Method | Endpoint | Function |
|---|---|---|
| GET | `/health` | Service and model configuration |
| GET | `/dashboard` | Web application |
| POST | `/analyze` | AI-powered facial analysis |
| POST | `/analyze-and-save` | Analysis and persistence |
| GET / POST | `/profiles` | Profile management |
| GET / POST | `/history` | Measurement history |
| PATCH | `/history/{id}/profile` | Profile assignment |
| DELETE | `/history/{id}` | Record removal |
| POST | `/research/expression-compare` | Paired expression analysis |

## Deployment and Privacy

AGEL currently runs as a private, GPU-backed client-server
application with mobile browser access through Tailscale Serve.

After configuring Tailscale on authorized devices:

```powershell
tailscale serve --bg 8000
```

The mobile client handles image acquisition and visualization,
while the server performs AI inference.

Personal photographs are not archived in measurement history.
Local databases, private evaluation data, credentials, and
model checkpoints are excluded from the repository.

Profiles organize measurements but are not independently
authenticated user accounts.

## Roadmap

- Controlled repeatability studies and larger evaluation datasets.
- Ground-truth segmentation evaluation.
- Spatial alignment of expression-dependent wrinkle masks.
- Expression-distance calibration.
- Reproducible installation and automated inference testing.
- Inference optimization and cloud deployment.
- Production-grade authentication and authorization.

AGEL is a research prototype, not a medical diagnostic system.
Formal accuracy, clinical validation, scalability, and reliable
permanent-versus-temporary wrinkle classification remain open
development objectives.

## Research Foundations

- [SMIRK](https://github.com/georgeretsi/smirk) -
  3D Facial Expressions through Analysis-by-Neural-Synthesis.
- [BiSeNet Face Parsing](https://github.com/yakhyo/face-parsing) -
  Semantic facial segmentation.
- [FFHQ-Wrinkle](https://github.com/labhai/ffhq-wrinkle-dataset) -
  Facial wrinkle segmentation with texture-map-based supervision.

External research code, datasets, and pretrained models
remain subject to their respective licenses and usage terms.

---

**AGEL v1.0**

Computer Vision | Deep Learning | AI Engineering | Model Serving

