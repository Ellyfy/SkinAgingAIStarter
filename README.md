# AGEL | Expression-Aware Facial Wrinkle Monitoring

![Version](https://img.shields.io/badge/Version-1.0-teal)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-AI%20Service-green)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-teal)

**University of North Carolina at Charlotte**

Team 4 | Fall 2026 | AI as a Service

---

## 1. Project Overview

AGEL is an expression-aware, AI-powered facial wrinkle
monitoring application that integrates pretrained deep
learning models into a functional client-server system.

Facial wrinkle appearance can change depending on facial
expression, lighting, camera position, and image quality.
Consequently, a single wrinkle measurement may not provide
sufficient information for meaningful longitudinal monitoring.

AGEL addresses this challenge by combining facial parsing,
learned wrinkle segmentation, facial expression encoding,
guided image capture, personalized history, and experimental
expression-aware comparison.

The project transforms existing AI research into an
interactive application accessible through a web browser,
including mobile devices.

AGEL is an academic research prototype and is not intended
for medical diagnosis or clinical assessment.

## 2. Project Objectives

- Integrate multiple pretrained AI models into one application.
- Estimate overall and regional facial wrinkle density.
- Investigate expression-associated changes in wrinkle appearance.
- Improve consistency through guided image acquisition.
- Support personalized longitudinal monitoring.
- Provide an interactive AI service through a client-server architecture.
- Enable mobile access to GPU-backed AI inference.

## 3. Project Development Milestones

### Milestone 1: Code Review and Understanding

The project initially focused on SMIRK, a research model
for expressive 3D facial representation.

During code review, we identified that facial expression
representation alone was insufficient for measuring wrinkles.

We therefore expanded the project to include:

- BiSeNet for semantic facial parsing.
- FFHQ-Wrinkle for learned wrinkle segmentation.
- SMIRK for facial expression representation.

This established the foundation for our integrated
expression-aware monitoring application.

### Milestone 2: Model Inference Replication

We replicated SMIRK research inference in Google Colab
and investigated the model's encoder, facial parameters,
FLAME geometry, rendering, and neural synthesis.

We also investigated facial parsing and learned wrinkle
segmentation before integrating the components locally.

The objective was to understand model behavior, input
requirements, pretrained checkpoints, and output structures.

### Milestone 3: AI as a Service Application

We developed AGEL as a working application using:

- FastAPI backend
- Separate AI model adapters
- Responsive HTML, CSS, and JavaScript interface
- SQLite measurement history
- Progressive Web App configuration
- Private HTTPS mobile access through Tailscale Serve

The current service operates on a local GPU-backed server.
Public cloud deployment remains a future development objective.

## 4. Core Application Features

| Feature | Description |
|---|---|
| Image upload | Analyze an existing facial photograph |
| Guided selfie capture | Full-screen camera interface with capture guidance |
| Overall wrinkle analysis | Estimated wrinkle-pixel coverage |
| Regional measurements | Eight facial measurement regions |
| Expression labeling | Sixteen selectable expression options |
| Personal profiles | Separate histories for different individuals |
| History storage | Persistent SQLite measurement records |
| Longitudinal graphs | Expression-specific measurements over time |
| Expression comparison | Overall and regional comparison charts |
| Expression Research Lab | Experimental neutral-versus-expressive comparison |
| Mobile access | Browser-based access through private HTTPS |

## 5. AI Models and Technologies

### BiSeNet: Facial Parsing

BiSeNet provides semantic facial segmentation.

Its predictions help identify valid facial skin and
anatomical features. AGEL combines these predictions
with application-specific region definitions to calculate
regional wrinkle measurements.

### FFHQ-Wrinkle: Learned Wrinkle Segmentation

AGEL integrates the pretrained FFHQ-Wrinkle Stage-2 U-Net.

The model receives RGB information combined with a
grayscale texture map, producing a four-channel input.

The U-Net predicts pixel-level wrinkle evidence, which
is subsequently converted into overall and regional
wrinkle-density estimates.

A classical Gabor-filter baseline remains available
as a fallback mechanism.

### SMIRK: Facial Expression Representation

AGEL integrates the pretrained SMIRK encoder to obtain:

- 50 facial expression coefficients
- Jaw parameters
- Eyelid parameters
- Head pose parameters

MediaPipe facial landmarks support image alignment
before SMIRK inference.

SMIRK operates separately from the primary wrinkle
analysis pipeline.

The deployed adapter uses the encoder rather than
the complete research rendering and synthesis pipeline.

### MediaPipe

MediaPipe supports facial landmark detection and
browser-based selfie guidance.

It helps improve image positioning and provides
landmark information for facial alignment.

## 6. System Architecture

```text
              Browser / iPad
                     |
           Private HTTPS Access
             Tailscale Serve
                     |
              FastAPI Server
                     |
        Image Decoding and Validation
                     |
        Quality Checks / Face Cropping
                     |
          +----------+----------+
          |                     |
    Wrinkle Analysis      Expression Analysis
          |                     |
    BiSeNet Parsing       MediaPipe FaceMesh
          |                     |
    RGB + Texture Map     Facial Alignment
          |                     |
    FFHQ-Wrinkle U-Net    SMIRK Encoder
          |                     |
    Wrinkle Density       Expression Parameters
          |                     |
          +----------+----------+
                     |
            Structured API Output
                     |
          +----------+----------+
          |                     |
      Dashboard             SQLite History
          |                     |
     Visualization       Personal Monitoring
```

The separate analysis branches improve modularity
and allow the primary wrinkle-analysis workflow
to continue when SMIRK inference is unavailable.

## 7. Mathematical Methodology

### Overall Wrinkle Density

Wrinkle density is calculated as:

```text
D = (N_wrinkle / N_skin) x 100
```

Where:

- D represents wrinkle density as a percentage.
- N_wrinkle represents predicted wrinkle pixels within valid skin.
- N_skin represents the total number of valid-skin pixels.

The resulting value represents estimated wrinkle-pixel
coverage rather than biological age or clinical severity.

### Regional Wrinkle Density

The same calculation is performed independently
within each facial measurement region:

```text
D_region = (N_wrinkle_region / N_skin_region) x 100
```

AGEL evaluates eight facial regions:

- Forehead
- Left eye
- Right eye
- Left cheek
- Right cheek
- Nose
- Nasolabial region
- Chin

### Expression-Specific Average

For an expression with n saved measurements:

```text
Mean density = (D1 + D2 + ... + Dn) / n
```

For example, five neutral measurements produced:

```text
Mean = (0.93 + 0.71 + 0.24 + 0.53 + 0.65) / 5
Mean = approximately 0.61%
```

### Paired Expression Comparison

The difference between an expressive photograph
and a neutral photograph is calculated as:

```text
Delta D = D_expressive - D_neutral
```

Differences are reported in percentage points.

### SMIRK Expression Distance

The Expression Research Lab calculates Euclidean
distance between two 50-dimensional expression vectors:

```text
d = sqrt(sum((e_expressive[i] - e_neutral[i])^2))
```

This measures differences between expression
representations. It is not a calibrated measure
of facial expression intensity.

## 8. Expression Research Lab

The Expression Research Lab is an experimental
feature developed to investigate the relationship
between facial expression and wrinkle measurements.

Users provide:

1. A neutral photograph.
2. An expressive photograph.
3. A selected expression label.
4. Confirmation that both photographs belong to the same person.

Both images are processed independently using
the existing AI inference pipeline.

The system returns:

- Neutral wrinkle density
- Expressive wrinkle density
- Overall density difference
- Regional density differences
- SMIRK expression-vector distance

The current implementation provides descriptive
comparisons and does not establish whether individual
wrinkles are permanent or temporary.

## 9. Experimental Evaluation

The following results were obtained from 14
quality-passing, labeled measurements associated
with a selected personal profile.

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

### Neutral versus Laughing Experiment

| Metric | Result |
|---|---:|
| Neutral wrinkle density | 0.65% |
| Laughing wrinkle density | 1.21% |
| Density difference | +0.56 percentage points |
| SMIRK expression distance | 4.5557 |
| Regions with increased density | 7 of 8 |

### Regional Comparison

| Region | Neutral | Laughing | Difference (pp) |
|---|---:|---:|---:|
| Forehead | 0.17% | 1.44% | +1.27 |
| Chin | 0.00% | 1.17% | +1.17 |
| Left eye | 2.06% | 3.17% | +1.11 |
| Nasolabial | 0.13% | 0.78% | +0.65 |
| Right cheek | 1.97% | 2.58% | +0.61 |
| Left cheek | 1.65% | 2.23% | +0.58 |
| Right eye | 1.95% | 2.36% | +0.41 |
| Nose | 0.45% | 0.35% | -0.10 |

These results demonstrate the feasibility and behavior
of the integrated application.

They should not be interpreted as a formal segmentation
accuracy benchmark, clinical validation, or evidence
of biological skin aging.

## 10. Original Engineering Contributions

AGEL extends existing research models through:

- Integration of three pretrained deep learning models.
- Modular model adapter architecture.
- Failure handling and fallback mechanisms.
- Automated image preprocessing.
- Guided mobile selfie acquisition.
- Sixteen selectable facial expression labels.
- Overall and regional wrinkle measurements.
- Personalized measurement history.
- Expression-specific longitudinal visualization.
- Experimental paired expression comparison.
- Private HTTPS mobile delivery.

The project emphasizes AI application engineering
rather than training a completely new neural network.

## 11. Reference Development Environment

| Component | Version |
|---|---|
| Operating system | Windows |
| Python | 3.12.10 |
| GPU | NVIDIA Quadro T1000 |
| PyTorch | 2.11.0 + cu130 |
| TorchVision | 0.26.0 + cu130 |
| CUDA runtime | 13.0 |
| FastAPI | 0.141.1 |
| Uvicorn | 0.52.4 |
| MediaPipe | 0.10.21 |
| NumPy | 1.26.4 |
| Scikit-image | 0.25.2 |
| TIMM | 0.9.16 |
| Database | SQLite |
| Frontend | HTML, CSS, JavaScript |

The development environment successfully runs AGEL.

Some dependency inconsistencies were identified by
pip check in the working environment. The provided
requirements file is a proposed clean-installation
specification and requires fresh-environment testing.

## 12. Installation Instructions

The following instructions target Windows PowerShell.

### Step 1: Clone AGEL

```powershell
git clone --recurse-submodules https://github.com/Ellyfy/SkinAgingAIStarter.git
cd SkinAgingAIStarter
```

### Step 2: Create a virtual environment

```powershell
py -3.12 -m venv .venv

.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### Step 3: Install PyTorch

For a compatible NVIDIA GPU and CUDA 13.0:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
```

For CPU-only installations, consult the official
PyTorch installation instructions:

https://pytorch.org/get-started/locally/

CPU inference performance has not been formally benchmarked.

### Step 4: Install application dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe -m pip check
```

Resolve any dependency conflicts in a separate
installation environment before running AGEL.

### Step 5: Obtain external model repositories

Initialize the BiSeNet face-parsing submodule:

```powershell
git submodule update --init --recursive
```

Clone FFHQ-Wrinkle:

```powershell
git clone https://github.com/labhai/ffhq-wrinkle-dataset.git external/ffhq-wrinkle-dataset

git -C external/ffhq-wrinkle-dataset checkout aa3c66c819c91034c72b5272caece92de545257f
```

Clone SMIRK:

```powershell
git clone https://github.com/georgeretsi/smirk.git external/smirk

git -C external/smirk checkout c7de404c4389f073906a6db1adabf62efcea3f35
```

### Step 6: Download pretrained checkpoints

Obtain the pretrained model weights from their
original research repositories, following the
provided download instructions and license conditions.

The following paths are required:

```text
external/
    face-parsing/
        weights/
            resnet18.pt

    ffhq-wrinkle-dataset/
        pretrained_ckpt/
            stage2_wrinkle_finetune_unet/
                stage2_unet.pth

    smirk/
        pretrained_models/
            SMIRK_em1.pt
```

The pretrained checkpoints are intentionally not
distributed in the AGEL repository.

## 13. Running the Application

From the AGEL project root:

```powershell
$env:SMIRK_ENABLED = "1"

.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the application:

http://127.0.0.1:8000/dashboard

Interactive API documentation:

http://127.0.0.1:8000/docs

Service status:

http://127.0.0.1:8000/health

Test with an actual facial photograph to verify
successful model inference.

## 14. API Endpoints

| Endpoint | Purpose |
|---|---|
| /health | Service and model configuration |
| /dashboard | Main browser application |
| /analyze | Facial image analysis |
| /analyze-and-save | Analyze and store measurements |
| /profiles | Personal profile management |
| /history | Measurement history management |
| /research/expression-compare | Paired expression analysis |
| /docs | Interactive API documentation |

## 15. Mobile Access

AGEL supports mobile browser access through
Tailscale Serve.

During development, an iPad was used as a client
while AI inference was performed on a Windows
GPU-backed server.

After installing and authenticating Tailscale
on the authorized devices, private HTTPS access
can be configured using:

```powershell
tailscale serve --bg 8000
```

Open the private HTTPS URL reported by Tailscale
on the authorized mobile device.

This architecture separates mobile image acquisition
and visualization from computationally intensive
server-side AI inference.

The current implementation is a private client-server
deployment rather than a public cloud-hosted service.

## 16. Project Structure

```text
SkinAgingAIStarter/
|
|-- app/
|   |-- adapters/
|   |   |-- base.py
|   |   |-- parsing_adapter.py
|   |   |-- ffhq_wrinkle_adapter.py
|   |   |-- smirk_adapter.py
|   |   |-- wrinkle_adapter.py
|   |
|   |-- dashboard.html
|   |-- expression_interpretation.py
|   |-- face.py
|   |-- history_store.py
|   |-- main.py
|   |-- pipeline.py
|   |-- schemas.py
|   |-- scoring.py
|   |-- manifest.webmanifest
|   |-- service-worker.js
|   |-- Application icons
|
|-- external/
|   |-- face-parsing/
|   |-- ffhq-wrinkle-dataset/
|   |-- smirk/
|
|-- data/
|-- scripts/
|-- tests/
|-- DATA_SOURCES.md
|-- EXPERIMENTS.md
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- .gitmodules
```

External repositories and checkpoints require
the separate setup described above.

## 17. Privacy and Security

- Personal history databases are excluded from Git.
- Raw photographs are not archived in saved measurement history.
- Saved histories contain numerical results and metadata.
- Private evaluation files and development backups are excluded.
- Model checkpoints are excluded from the AGEL repository.
- Remote development access uses private HTTPS.
- Personal profiles organize records but are not independently
  authenticated user accounts.

Additional authentication and access controls would
be necessary for a production deployment.

## 18. Limitations

- Limited experimental sample size.
- Unequal sample counts across facial expressions.
- Sensitivity to lighting, pose, distance, and image quality.
- No validated permanent-versus-temporary wrinkle classifier.
- No independently validated segmentation accuracy benchmark.
- No formal latency or scalability evaluation.
- No clinical validation.
- Fresh-environment installation remains unverified.
- Public cloud hosting has not been implemented.

## 19. Future Research and Development

- Collect larger and more diverse evaluation datasets.
- Improve controlled and repeatable image acquisition.
- Investigate wrinkle measurement repeatability.
- Evaluate segmentation using ground-truth annotations.
- Compare aligned wrinkle masks across facial expressions.
- Calibrate SMIRK expression-distance measurements.
- Investigate persistent versus expression-associated wrinkles.
- Optimize inference performance.
- Introduce stronger authentication and authorization.
- Deploy the AI service using public cloud infrastructure.

## 20. Research References and Reproducibility

### SMIRK

3D Facial Expressions through Analysis-by-Neural-Synthesis.

Repository:
https://github.com/georgeretsi/smirk

Reference commit:
c7de404c4389f073906a6db1adabf62efcea3f35

### BiSeNet

BiSeNet: Bilateral Segmentation Network for Real-time
Semantic Segmentation.

Face-parsing implementation:
https://github.com/yakhyo/face-parsing

Reference commit:
8a4729d95118d0e97c44185f9bdef3d6bfeaaf99

### FFHQ-Wrinkle

Facial Wrinkle Segmentation for Cosmetic Dermatology:
Pretraining with Texture Map-Based Weak Supervision.

Repository:
https://github.com/labhai/ffhq-wrinkle-dataset

Reference commit:
aa3c66c819c91034c72b5272caece92de545257f

### Supporting Technologies

- PyTorch: https://pytorch.org/
- FastAPI: https://fastapi.tiangolo.com/
- MediaPipe: https://github.com/google-ai-edge/mediapipe
- OpenCV: https://opencv.org/
- SQLite: https://sqlite.org/
- Tailscale: https://tailscale.com/

External research code, model checkpoints, and datasets
remain subject to their respective licenses and
usage conditions.

## 21. Conclusion

AGEL demonstrates how multiple pretrained AI models
can be integrated into a unified, interactive, and
expression-aware facial analysis application.

By combining computer vision, deep learning, software
engineering, mathematical interpretation, personalized
storage, and mobile accessibility, the project establishes
a functional research platform for further investigation
of facial wrinkle monitoring.

---

**AGEL v1.0**

Expression-Aware Facial Wrinkle Monitoring

UNC Charlotte | Team 4 | Fall 2026

Academic Research Prototype
