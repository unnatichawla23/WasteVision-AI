# ♻️ WasteVision AI
### Intelligent Waste Classification System Using Deep Learning

WasteVision AI is a deep learning-based waste classification system that automatically identifies and categorizes waste images into six classes using computer vision.

The project explores and compares multiple deep learning approaches, including a custom Convolutional Neural Network (CNN), ResNet18 transfer learning, and ResNet18 fine-tuning. It also incorporates Grad-CAM for visual explainability and a Streamlit-based interface for interactive waste classification.

---

## 🚀 Project Overview

Improper waste segregation is a significant environmental challenge. WasteVision AI explores how deep learning and computer vision can assist in automating waste identification and supporting more efficient waste segregation.

The system takes an image as input, processes it using a trained deep learning model, and predicts its waste category along with a confidence score.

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

The system classifies waste into the following six categories:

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

The project uses the **TrashNet dataset**, which contains 2,527 images belonging to six waste categories.

Dataset source: Gary Thung's TrashNet repository on GitHub.

### Dataset Preprocessing

The following preprocessing steps were performed:

1. Dataset inspection and class distribution analysis.
2. Identification and removal of six images involved in three duplicate groups with conflicting labels.
3. Retention of 2,521 unique images.
4. Stratified train-validation-test splitting.
5. Image resizing and normalization.
6. Data augmentation to improve training diversity.

### Dataset Split

| Dataset | Number of Images |
|---|---:|
| Training | 1,764 |
| Validation | 378 |
| Testing | 379 |
| **Total** | **2,521** |

The dataset was split using stratified sampling with a fixed random seed of 42.

The test set was kept separate from model training and validation and used for final performance evaluation.

---

## 🧠 Deep Learning Models

Three model configurations were implemented and compared.

### 1. Custom CNN

A convolutional neural network developed and trained from scratch.

Architecture highlights:

- Four convolutional blocks.
- Batch normalization.
- ReLU activation.
- Max pooling.
- Adaptive average pooling.
- Fully connected classification layers.
- Dropout regularization.

Total parameters: **423,046**

### 2. ResNet18 Transfer Learning

A pretrained ResNet18 architecture was used as a feature extractor.

Implementation:

- Loaded pretrained ImageNet weights.
- Froze the pretrained convolutional backbone.
- Replaced the final fully connected layer with a six-class classifier.
- Trained the new classification layer.

### 3. ResNet18 Fine-Tuning

The transfer learning model was further improved through fine-tuning.

Implementation:

- Initialized using the trained transfer learning checkpoint.
- Unfroze the final ResNet18 layer (layer4).
- Kept earlier backbone layers frozen.
- Fine-tuned the trainable layers using a lower learning rate.

This approach allowed the model to adapt pretrained image features to the waste classification task.

---

## ⚙️ Training Methodology

The following techniques were used during model training:

- Optimizer: Adam
- Loss Function: Cross-Entropy Loss
- Batch Size: 16
- Image Size: 224 × 224
- Mixed Precision Training (AMP)
- Early Stopping
- Learning Rate Selection
- Training and validation monitoring

Data augmentation included:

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

### Best Performing Model

**ResNet18 Fine-Tuning**

- Test Accuracy: **85.49%**
- Weighted Precision: **85.86%**
- Weighted Recall: **85.49%**
- Weighted F1-Score: **85.58%**

The fine-tuned ResNet18 achieved the best overall performance among the three evaluated models.

It correctly classified 324 out of 379 test images.

### Evaluation Visualizations

The project generates the following visualizations:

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

This provides a visual interpretation of which image regions influence the model's classification.

The generated visualization includes:

1. Original image.
2. Grad-CAM heatmap.
3. Heatmap overlay.

---

## 🖥️ Streamlit Web Application

WasteVision AI includes an interactive Streamlit application for image-based waste classification.

### Application Features

- Upload waste images.
- Preview the uploaded image.
- Classify waste into one of six categories.
- Display the predicted category.
- Display the model confidence score.
- Generate Grad-CAM visualizations.

### Supported Categories

Cardboard, Glass, Metal, Paper, Plastic, and Trash.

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
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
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
├── models/
├── results/
├── app/
│   └── streamlit_app.py
│
├── docs/
├── README.md
├── requirements.txt
└── .gitignore
```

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

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install --upgrade pip

pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch and TorchVision build compatible with your CUDA environment using the official PyTorch installation selector.

### 4. Prepare the Dataset

Download the TrashNet dataset and place the extracted dataset directory inside:

```text
data/raw/dataset-resized/
```

Generate the processed dataset splits using the preprocessing scripts.

### 5. Run the Streamlit Application

After preparing the dataset and placing the trained model checkpoints in the `models/` directory, run:

```bash
streamlit run app/streamlit_app.py
```

The application will open in your browser.

---

## 📈 Results and Observations

The experiments demonstrate the benefits of transfer learning for waste image classification.

Key observations:

- The custom CNN provides a baseline for comparison.
- ResNet18 transfer learning improves classification performance.
- Fine-tuning the final ResNet18 block further improves test accuracy.
- Grad-CAM provides visual insight into model predictions.
- The Streamlit application successfully performs predictions across all six waste categories.

The final fine-tuned model achieved **85.49% test accuracy**.

---

## ⚠️ Limitations

- The dataset contains a relatively limited number of images.
- Some waste categories have fewer samples than others.
- Performance may vary with real-world images, lighting, backgrounds, and object conditions.
- The model is trained on TrashNet and may not generalize equally well to every waste environment.
- Grad-CAM visualizations indicate influential image regions but do not guarantee that the model uses meaningful object features.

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

GitHub: unnatichawla23

---

### Project Status

**Core implementation completed.**

WasteVision AI includes dataset preprocessing, three deep learning model configurations, model evaluation, Grad-CAM explainability, image prediction, and an interactive Streamlit application.