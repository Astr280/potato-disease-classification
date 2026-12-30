# Potato Disease Classification

This repository provides an end‑to‑end pipeline for classifying potato leaf diseases using PyTorch and a Streamlit web UI.

**Hackathon:** This project placed in the top 10 at a hackathon.

## Approach and evaluation

The pipeline uses potato images from [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset), fine-tunes a pretrained ResNet-18, and provides CLI and Streamlit inference.

The default data split shuffles the images with seed 42 and reserves 10% for validation; it is not stratified by class. Training logs validation accuracy and saves a checkpoint when it improves. No held-out test result or field evaluation is documented here.

## Project Structure
```
potato-disease-classification/
│   README.md
│   requirements.txt
│   train.py          # training loop, validation, checkpointing
│   predict.py        # inference helper
│   model.py          # model definition / wrapper
│   data.py           # dataset class, transforms
│   utils.py          # common utilities (seed, logger)
│   streamlit_app.py  # Streamlit UI for inference
│   export/           # saved model weights, label map JSON
└── data/
    └── raw/     # downloaded potato images (git-ignored)
```

## Setup
```bash
# Clone the repo
git clone https://github.com/Astr280/potato-disease-classification.git
cd potato-disease-classification

# Install dependencies
pip install torch torchvision -r requirements.txt
```

## Training
```bash
python train.py --epochs 20 --batch-size 32 --lr 0.001
```

## Inference UI
```bash
streamlit run streamlit_app.py
```

## Notes
- The script will download the PlantVillage dataset automatically if not present.
- GPU is used if available; otherwise training runs on CPU.
- No trained checkpoint is included in this repository. Training saves the best checkpoint in `export/`.

## CLI inference

```bash
# Run inference on a single image
python predict.py --image path/to/leaf.jpg
```

## Docker
Build after placing a trained checkpoint at `export/best_model.pth`; the container needs it for inference.

```bash
# Build the image
docker build -t potato-disease .
# Run the container (exposes Streamlit on port 8501)
 docker run -p 8501:8501 potato-disease
```

## CI
The [CI workflow](https://github.com/Astr280/potato-disease-classification/actions/workflows/ci.yml) is configured to run tests on pushes and pull requests to `main`.
