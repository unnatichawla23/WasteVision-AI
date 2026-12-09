# WasteVision AI ♻️

### Intelligent Waste Classification System Using Deep Learning

WasteVision AI is a deep learning-based image classification project designed to automatically identify and categorize waste into six different classes using computer vision.

## Project Overview

The project explores Convolutional Neural Networks (CNNs) and Transfer Learning to classify waste images. It aims to compare different deep learning architectures and evaluate their performance on a multi-class waste classification dataset.

## Waste Categories

The system will classify images into six categories:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

## Planned Models

1. Custom CNN trained from scratch.
2. ResNet18 using transfer learning as a feature extractor.
3. ResNet18 with fine-tuning.

## Evaluation Metrics

The models will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Additional Features

- Grad-CAM-based model explainability.
- Image-based waste prediction interface.

## Technology Stack

- Python
- PyTorch
- TorchVision
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit

## Dataset

The project uses the TrashNet dataset, containing images across six waste categories.

Dataset source: https://github.com/garythung/trashnet

## Project Structure

```text
WasteVision-AI/
├── data/
├── notebooks/
├── src/
│   ├── data_preprocessing/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── explainability/
├── models/
├── results/
├── app/
├── docs/
├── README.md
├── requirements.txt
└── .gitignore
```

## Project Status

Currently under development.

## Author

Unnati Chawla