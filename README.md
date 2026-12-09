# ♻️ WasteVision AI
### Intelligent Waste Classification System Using Deep Learning

WasteVision AI is a deep learning-based waste classification system that automatically identifies and categorizes waste images into six classes using computer vision.

The project explores and compares three deep learning approaches: a custom Convolutional Neural Network (CNN), ResNet18 transfer learning, and ResNet18 fine-tuning. It also incorporates Grad-CAM for visual explainability and a Streamlit-based interface for interactive waste classification.

---

## 🚀 Project Overview

Improper waste segregation is a significant environmental challenge. WasteVision AI explores how deep learning and computer vision can assist in automating waste identification and supporting more efficient waste segregation.

The system accepts an image, processes it using a trained deep learning model, and predicts its waste category along with a confidence score.

### Key Features

- Six-class waste image classification.
- Custom CNN trained from scratch.
- ResNet18 transfer learning.
- ResNet18 fine-tuning.
- Comparative model evaluation.
- Grad-CAM-based visual explainability.
- Interactive Streamlit web application.
- GPU-accelerated training and inference.

---

## ♻️ Waste Categories

The system classifies waste into six categories:

| Category | Description |
|---|---|
| Cardboard | Cardboard boxes and packaging |
| Glass | Glass bottles and containers |
| Metal | Metal cans and objects |
| Paper | Paper sheets and packaging |
| Plastic | Plastic bottles and containers |
| Trash | Other general waste items |

---

## 📂 Dataset

The project uses the **TrashNet dataset**, containing 2,527 images belonging to six waste categories.

**Dataset source:** [Gary Thung's TrashNet Repository](https://github.com/garythung/trashnet)

### Dataset Preprocessing

The following preprocessing steps were performed:

1. Dataset inspection and class distribution analysis.
2. Identification of three groups of exact duplicate images with conflicting labels.
3. Removal of all six images involved in those duplicate groups.
4. Retention of 2,521 unique images.
5. Stratified train-validation-test splitting.
6. Image resizing, normalization, and data augmentation.

### Dataset Split

| Dataset | Number of Images |
|---|---:|
| Training | 1,764 |
| Validation | 378 |
| Testing | 379 |
| **Total** | **2,521** |

The dataset was split using stratified sampling with a fixed random seed of 42.

The test set was kept separate from training and validation and used for final performance evaluation.

---

## 🧠 Deep Learning Models

Three model configurations were implemented and compared.

### 1. Custom CNN

A convolutional neural network developed and trained from scratch.

**Architecture highlights:**

- Four convolutional blocks.
- Batch normalization.
- ReLU activation.
- Max pooling.
- Adaptive average pooling.
- Fully connected classification layers.
- Dropout regularization.

**Total parameters:** 423,046

### 2. ResNet18 Transfer Learning

A pretrained ResNet18 architecture was used as a feature extractor.

**Implementation:**

- Loaded pretrained ImageNet weights.
- Froze the pretrained convolutional backbone.
- Replaced the final fully connected layer with a six-class classifier.
- Trained the new classification layer.

### 3. ResNet18 Fine-Tuning

The transfer learning model was further improved through fine-tuning.

**Implementation:**

- Initialized using the trained transfer learning checkpoint.
- Unfroze the final ResNet18 block (layer4).
- Kept earlier backbone layers frozen.
- Fine-tuned trainable layers using a lower learning rate.

This approach allowed the model to adapt pretrained image features to the waste classification task.

---

## ⚙️ Training Methodology

The following techniques were used during model training:

| Configuration | Value |
|---|---|
| Optimizer | Adam |
| Loss Function | Cross-Entropy Loss |
| Batch Size | 16 |
| Image Size | 224 × 224 |
| Mixed Precision | Automatic Mixed Precision (AMP) |
| Early Stopping | Enabled |
| Evaluation | Training and validation monitoring |

### Data Augmentation

- Random resized cropping.
- Horizontal flipping.
- Random rotation.
- Color jittering.

Image normalization used ImageNet mean and standard deviation values.

---

## 📊 Model Evaluation

All three models were evaluated on the held-out test dataset containing 379 images.

### Performance Comparison

| Evaluation Metric | Custom CNN | ResNet18 Transfer | ResNet18 Fine-Tuning |
|---|---:|---:|---:|
| Accuracy | 70.18% | 79.68% | **85.49%** |
| Precision (Weighted) | 70.69% | 80.12% | **85.86%** |
| Recall (Weighted) | 70.18% | 79.68% | **85.49%** |
| F1-Score (Weighted) | 69.45% | 79.22% | **85.58%** |

### Best Performing Model: ResNet18 Fine-Tuning

- Test Accuracy: **85.49%**
- Weighted Precision: **85.86%**
- Weighted Recall: **85.49%**
- Weighted F1-Score: **85.58%**

The fine-tuned ResNet18 achieved the best overall performance among the three evaluated models.

It correctly classified 324 out of 379 test images.

### Evaluation Visualizations

The project generates:

- Training and validation loss curves.
- Training and validation accuracy curves.
- Confusion matrices for all three models.
- Model accuracy comparison chart.

These visualizations help analyze model performance, generalization, and classification errors.

---

## 🔍 Model Explainability — Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) was implemented to visualize image regions that contribute to the model's predictions.

The implementation:

- Uses the final convolutional layer of ResNet18.
- Computes gradients for the predicted class.
- Generates a class activation heatmap.
- Overlays the heatmap on the original image.

Each visualization includes:

1. Original image.
2. Grad-CAM heatmap.
3. Heatmap overlay.

This provides a visual interpretation of which image regions influence the model's classification.

---

## 🖥️ Streamlit Web Application

WasteVision AI includes an interactive Streamlit application for image-based waste classification.

### Application Features

- Upload waste images.
- Preview uploaded images.
- Classify waste into one of six categories.
- Display the predicted category.
- Display the model confidence score.
- Generate Grad-CAM visualizations.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| TorchVision | Pretrained models and image transformations |
| OpenCV | Image processing and visualization |
| NumPy | Numerical operations |
| Pandas | Dataset management |
| Scikit-learn | Model evaluation metrics |
| Matplotlib | Data visualization |
| Seaborn | Confusion matrix visualization |
| Streamlit | Interactive web application |
| Grad-CAM | Model explainability |

---

## 📁 Project Structure

```text
WasteVision-AI/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
├── models/
├── notebooks/
├── results/
│
├── src/
│   ├── data_preprocessing/
│   │   ├── inspect_dataset.py
│   │   ├── split_dataset.py
│   │   └── dataset.py
│   │
│   ├── models/
│   │   ├── custom_cnn.py
│   │   ├── resnet18_transfer.py
│   │   └── resnet18_finetune.py
│   │
│   ├── training/
│   │   ├── train_custom_cnn.py
│   │   ├── train_resnet18_transfer.py
│   │   └── train_resnet18_finetune.py
│   │
│   ├── evaluation/
│   │   ├── plot_training_history.py
│   │   ├── evaluate_models.py
│   │   └── plot_model_comparison.py
│   │
│   ├── explainability/
│   │   └── gradcam.py
│   │
│   └── prediction.py
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

**Note:** Dataset files, trained model checkpoints, and generated results are excluded from Git tracking.

---

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/unnatichawla23/WasteVision-AI.git

cd WasteVision-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

**GPU support:** If you want CUDA acceleration, install a compatible PyTorch and TorchVision build using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). Perform this installation after installing the requirements so the selected PyTorch build is retained.

Verify CUDA availability:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

### 4. Download the Dataset

Download the TrashNet dataset from:

https://github.com/garythung/trashnet

Extract the dataset so that the directory structure is:

```text
data/
└── raw/
    └── dataset-resized/
        ├── cardboard/
        ├── glass/
        ├── metal/
        ├── paper/
        ├── plastic/
        └── trash/
```

### 5. Generate Dataset Splits

Run:

```bash
python src/data_preprocessing/split_dataset.py
```

This performs duplicate detection and generates stratified training, validation, and testing CSV manifests under `data/processed/`.

### 6. Download Trained Model Checkpoints

The trained checkpoints are available in the official GitHub release:

**[Download WasteVision AI v1.0.0](https://github.com/unnatichawla23/WasteVision-AI/releases/tag/v1.0.0)**

Download the required `.pth` files and place them inside the project's `models/` directory.

Available checkpoints:

| Checkpoint | Purpose |
|---|---|
| `custom_cnn_best.pth` | Custom CNN evaluation |
| `resnet18_transfer_best.pth` | ResNet18 transfer learning evaluation |
| `resnet18_finetune_best.pth` | Fine-tuned model, prediction, and Grad-CAM |

**Important:** The Streamlit application and Grad-CAM require `resnet18_finetune_best.pth`. To evaluate and compare all three models, download all three checkpoints.

### 7. Run the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

The application will open in your browser.

---

## 🔬 Reproducing Experiments

After installing dependencies, preparing the dataset, and downloading the checkpoints, the following scripts can be used.

| Task | Command |
|---|---|
| Inspect dataset | `python src/data_preprocessing/inspect_dataset.py` |
| Generate dataset splits | `python src/data_preprocessing/split_dataset.py` |
| Train Custom CNN | `python src/training/train_custom_cnn.py` |
| Train ResNet18 Transfer Learning | `python src/training/train_resnet18_transfer.py` |
| Train ResNet18 Fine-Tuning | `python src/training/train_resnet18_finetune.py` |
| Evaluate all models | `python src/evaluation/evaluate_models.py` |
| Plot training history | `python src/evaluation/plot_training_history.py` |
| Plot model comparison | `python src/evaluation/plot_model_comparison.py` |
| Generate Grad-CAM | `python src/explainability/gradcam.py` |
| Run prediction | `python src/prediction.py` |

Training scripts generate checkpoints and training histories locally. Evaluation and visualization scripts generate their corresponding output files in `results/`.

---

## ⚠️ Limitations

- The dataset contains a relatively limited number of images.
- Some waste categories have fewer samples than others.
- Performance may vary with real-world images, lighting, backgrounds, and object conditions.
- The model is trained on TrashNet and may not generalize equally well to every waste environment.
- Grad-CAM visualizations indicate influential image regions but do not guarantee that the model uses meaningful object features.
- Model confidence scores should not be interpreted as guaranteed prediction correctness.

---

## 🔮 Future Improvements

- Expand the dataset with more real-world waste images.
- Improve performance on underrepresented categories.
- Experiment with additional CNN architectures.
- Explore object detection for images containing multiple waste objects.
- Deploy the application as a cloud-hosted service.
- Integrate waste segregation recommendations.

---

## 👩‍💻 Author

**Unnati Chawla**

B.Tech Computer Science and Engineering

[GitHub Profile](https://github.com/unnatichawla23)

---

## 📦 Release

**Current Version:** v1.0.0

[View Release and Download Model Checkpoints](https://github.com/unnatichawla23/WasteVision-AI/releases/tag/v1.0.0)

---

### Project Status

**Core implementation completed.**

WasteVision AI includes dataset preprocessing, three deep learning model configurations, model evaluation, Grad-CAM explainability, image prediction, and an interactive Streamlit application.