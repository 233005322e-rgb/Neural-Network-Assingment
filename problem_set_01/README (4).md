# Chest X-Ray Pneumonia Detection

A Convolutional Neural Network (CNN) model that classifies chest X-ray images as **NORMAL** or **PNEUMONIA**.

---

## Dataset

- Source: [Chest X-Ray Images (Pneumonia) – Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- The dataset is stored as `Archive.zip` in Google Drive
- After extraction, it contains three folders:

```
xray_dataset/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

---

## Requirements

```
tensorflow
numpy
matplotlib
seaborn
scikit-learn
```

> Run on **Google Colab** (GPU recommended)

---

## How to Run

1. Upload `Archive.zip` to your Google Drive under `My Drive/Assingment/`
2. Open the `.py` file in Google Colab
3. Run all cells — the dataset will be extracted automatically
4. Training starts with data augmentation and early stopping
5. After training, results and plots are saved automatically

---

## Model Architecture

| Layer | Details |
|---|---|
| Conv2D + BN + MaxPool | 32 filters |
| Conv2D + BN + MaxPool | 64 filters |
| Conv2D + BN + MaxPool | 128 filters |
| Conv2D + BN + MaxPool | 256 filters |
| Dense | 256 units, ReLU |
| Dropout | 0.5 |
| Output | 1 unit, Sigmoid |

- **Optimizer:** Adam (lr = 0.0001)
- **Loss:** Binary Crossentropy
- **Input size:** 150 × 150 × 3

---

## Training Details

| Parameter | Value |
|---|---|
| Batch Size | 32 |
| Max Epochs | 20 |
| Early Stopping | patience = 5 |
| LR Reduction | factor = 0.5, patience = 3 |

---

## Output Files

| File | Description |
|---|---|
| `chest_xray_model.h5` | Saved trained model |
| `training_curves.png` | Accuracy & Loss plots |
| `confusion_matrix.png` | Confusion matrix on test set |

---

## Results

After training, the model prints:
- Test Accuracy & Loss
- Full Classification Report (Precision, Recall, F1-score)
- Confusion Matrix heatmap
