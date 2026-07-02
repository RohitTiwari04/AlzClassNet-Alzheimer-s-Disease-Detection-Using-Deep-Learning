# AlzClassNet: Alzheimer's Disease Classification using Deep Learning

A comprehensive deep learning project for classifying Alzheimer's disease stages using MRI data. This project implements multiple neural network architectures including CNN, Vision Transformer (ViT), and a fusion model combining both approaches.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Contributing](#contributing)
- [License](#license)

## ✨ Features

- **Multiple Model Architectures**: CNN baseline, Vision Transformer (ViT), and Fusion model
- **MRI Classification**: 4-class classification (Non-demented, Very mild dementia, Mild dementia, Moderate dementia)
- **Data Augmentation**: Comprehensive preprocessing and augmentation pipeline
- **Evaluation Metrics**: Classification reports, confusion matrices, and training curves
- **Modular Design**: Clean separation of concerns with reusable components

## 📁 Project Structure

```
AlzClassNet/
├── deep_learning/
│   ├── phase1_basics/          # PyTorch basics and tensor operations
│   ├── phase2_cnn/             # CNN baseline model
│   ├── phase3_mri/             # CNN for MRI classification (4-class)
│   ├── phase4_vit/             # Vision Transformer model
│   ├── phase5_fusion/          # Fusion model combining CNN + ViT
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── ...
│   └── ...
├── frontend/                   # Streamlit dashboard for predictions
│   ├── app.py
│   ├── app_pro.py
│   └── ...
├── backend/                    # Backend API (optional)
├── dataset_mri/               # MRI datasets (git-ignored)
│   ├── non_demented/
│   ├── very_mild_dementia/
│   ├── mild_dementia/
│   └── moderate_dementia/
├── config.py                  # Configuration loader
├── .env.example              # Environment variables template
├── .gitignore                # Git ignore patterns
└── README.md

```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA 11.0+ (optional, for GPU acceleration)
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/AlzClassNet.git
cd AlzClassNet
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### Step 4: Configure Environment

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env with your settings
# Windows
notepad .env
# macOS/Linux
nano .env
```

## ⚙️ Configuration

Create a `.env` file in the project root (see `.env.example` for template):

```env
# Dataset Paths (use relative paths or full paths)
DATASET_PATH=./dataset_mri

# Model Configuration
BATCH_SIZE=8
EPOCHS=10
LEARNING_RATE=0.001

# Device: cuda or cpu
DEVICE=cuda

# Data Split Ratios
TRAIN_SPLIT=0.8
VAL_SPLIT=0.1
TEST_SPLIT=0.1

# Random Seed for reproducibility
RANDOM_SEED=42
```

**Important**: The `.env` file is ignored by git for security. Each developer/user must create their own based on `.env.example`.

## 💻 Usage

### Training Phase 3 MRI Model (CNN)

```bash
cd deep_learning/phase3_mri
python train.py
```

### Training Phase 4 ViT Model

```bash
cd deep_learning/phase4_vit
python train.py
```

### Training Phase 5 Fusion Model

```bash
cd deep_learning/phase5_fusion
python train.py
```

### Evaluation

```bash
cd deep_learning/phase5_fusion  # or another phase directory
python evaluate.py
```

### Run Web Dashboard

```bash
cd frontend
streamlit run app.py
```

## 🧠 Model Architecture

### Phase 3: CNN Baseline
- ResNet-inspired architecture
- 4 classification outputs (Non-demented, Very mild, Mild, Moderate dementia)
- Trained on OASIS MRI dataset

### Phase 4: Vision Transformer (ViT)
- Transformer-based architecture for image classification
- Better at capturing global image relationships
- Lower memory footprint than standard ViT implementations

### Phase 5: Fusion Model
- Combines CNN and ViT predictions
- Ensemble approach for improved accuracy
- Combines strengths of both architectures

## 📊 Results

Classification results are saved in each phase directory:
- `classification_report.txt` - Precision, recall, F1-score
- Confusion matrices and ROC curves
- Training and validation loss curves

## 🔐 Security Note

**Important**: This repository does not contain:
- ✅ Dataset files (too large)
- ✅ Pre-trained model weights (available in Releases)
- ✅ Personal file paths or system configurations
- ✅ API keys or sensitive credentials

Users must download datasets separately and configure `.env` for their environment.

## 📦 Downloading Datasets and Models

### OASIS MRI Dataset
1. Download from: [OASIS Brains](https://www.oasis-brains.org/)
2. Extract to `dataset_mri/` directory
3. Organize into subdirectories: `non_demented/`, `very_mild_dementia/`, `mild_dementia/`, `moderate_dementia/`

### Pre-trained Models
1. Visit [Releases](https://github.com/yourusername/AlzClassNet/releases)
2. Download `.pth` files and place in respective phase directories:
   - `phase3_mri/cnn_mri_4class_baseline.pth`
   - `phase4_vit/vit_mri_4class_baseline.pth`
   - `phase5_fusion/fusion_model.pth`

## 🐛 Troubleshooting

### "Config file not found" Error
- Ensure you've created `.env` file from `.env.example`

### CUDA Out of Memory
- Reduce `BATCH_SIZE` in `.env`
- Or switch to CPU: `DEVICE=cpu`

### Dataset Not Found
- Ensure `DATASET_PATH` in `.env` points to correct location
- Use absolute path if relative path doesn't work

## 📝 Contributing

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes and commit: `git commit -am 'Add feature'`
3. Push to branch: `git push origin feature/your-feature`
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- **Your Name** - Initial work

## 🙏 Acknowledgments

- OASIS-3 dataset for MRI data
- PyTorch community for excellent deep learning framework
- Vision Transformer paper authors

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Last Updated**: 2026-07-02
