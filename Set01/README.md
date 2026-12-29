# Problem Set 01: Chest X-Ray Pneumonia Classification Using CNN

## 1. Project Overview

This project focuses on developing a Convolutional Neural Network (CNN) to classify chest X-ray images into two categories:

- **NORMAL:** Chest X-ray images without pneumonia.
- **PNEUMONIA:** Chest X-ray images showing pneumonia.

The dataset contains paediatric chest X-ray images from patients aged one to five years. The objective is to build a deep learning model capable of identifying pneumonia-related patterns from X-ray images through image classification.

A custom CNN architecture was implemented using TensorFlow and Keras. The model was trained and evaluated using the provided dataset.

## 2. Dataset Description

The dataset consists of JPEG chest X-ray images organized into three directories:

- `train/`
- `test/`
- `val/`

Each directory contains two class folders: `NORMAL` and `PNEUMONIA`.

### Dataset Distribution

| Dataset | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Training | 1,341 | 3,875 | 5,216 |
| Validation | 8 | 8 | 16 |
| Testing | 234 | 390 | 624 |
| **Total** | **1,583** | **4,273** | **5,856** |

The dataset inspection identified different image dimensions, but all inspected images were JPEG files and no corrupted images were detected.

## 3. Technologies and Libraries

The following technologies and libraries were used:

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Pillow (PIL)
- Scikit-learn
- Google Colab

## 4. Methodology

### 4.1 Dataset Loading and Exploration

The dataset was extracted from a ZIP archive and inspected to understand its directory structure, class distribution, image formats, and image dimensions.

Sample chest X-ray images from both classes were visualized to understand the differences in the input data.

### 4.2 Image Preprocessing

The following preprocessing operations were applied:

- Resized all images to 224 × 224 pixels.
- Converted images into grayscale format.
- Used a batch size of 32.
- Applied binary labels for classification.
- Normalized pixel values by dividing them by 255.
- Used TensorFlow data prefetching to improve data-loading efficiency.

### 4.3 Handling Class Imbalance

The training dataset contained significantly more PNEUMONIA images than NORMAL images.

To address this imbalance, balanced class weights were calculated using Scikit-learn's `compute_class_weight()` function.

| Class | Class Weight |
|---|---:|
| NORMAL | 1.9448 |
| PNEUMONIA | 0.6730 |

These weights were passed to the model during training to give greater importance to the underrepresented NORMAL class.

### 4.4 CNN Model Architecture

A custom CNN architecture was developed using four convolutional blocks.

The architecture consists of:

1. **Convolutional Block 1:** 32 filters, Batch Normalization, and Max Pooling.
2. **Convolutional Block 2:** 64 filters, Batch Normalization, and Max Pooling.
3. **Convolutional Block 3:** 128 filters, Batch Normalization, and Max Pooling.
4. **Convolutional Block 4:** 256 filters, Batch Normalization, and Max Pooling.
5. **Global Average Pooling:** Reduces the spatial feature dimensions.
6. **Dense Layer:** 128 neurons with ReLU activation.
7. **Dropout:** 0.5 to reduce overfitting.
8. **Output Layer:** One neuron with Sigmoid activation for binary classification.

### 4.5 Model Training

The model was trained using the following configuration:

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Loss Function | Binary Crossentropy |
| Maximum Epochs | 20 |
| Batch Size | 32 |
| Input Shape | 224 × 224 × 1 |
| Output Activation | Sigmoid |

Three callbacks were used during training:

- **EarlyStopping:** Stops training when validation loss stops improving and restores the best weights.
- **ReduceLROnPlateau:** Reduces the learning rate when validation loss stops improving.
- **ModelCheckpoint:** Saves the model with the best validation loss.

Training stopped after 19 epochs through early stopping.

## 5. Model Evaluation and Findings

The trained CNN was evaluated using the independent test dataset containing 624 images.

### 5.1 Test Performance

The standard Keras evaluation produced the following results:

| Evaluation Metric | Result |
|---|---:|
| Test Loss | 0.5463 |
| Test Accuracy | 79.97% |
| Test Precision | 75.93% |
| Test Recall | 99.49% |
| Test AUC | 94.05% |

### 5.2 Classification Report

An optimal classification threshold of 0.74 was selected using macro F1-score on the validation dataset.

The resulting test classification report was:

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| NORMAL | 94.84% | 62.82% | 75.58% |
| PNEUMONIA | 81.45% | 97.95% | 88.94% |
| Macro Average | 88.14% | 80.38% | 82.26% |
| Weighted Average | 86.47% | 84.78% | 83.93% |

The threshold-based test accuracy was 84.78%.

### 5.3 Confusion Matrix

| Actual / Predicted | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 147 | 87 |
| PNEUMONIA | 8 | 382 |

### 5.4 Findings

The model achieved a high recall of 97.95% for the PNEUMONIA class, correctly identifying most pneumonia images in the test dataset.

However, 87 NORMAL images were incorrectly classified as PNEUMONIA. This indicates that the model still has difficulty distinguishing some normal chest X-rays from pneumonia cases.

The results show that the model learned useful visual patterns from the dataset, although improvements are necessary to reduce false-positive predictions.

**Note:** The standard Keras accuracy (79.97%) and threshold-based classification accuracy (84.78%) are different because they were calculated using different classification thresholds.

## 6. Limitations

- The validation dataset contains only 16 images, which limits the reliability of validation metrics and threshold selection.
- The dataset contains an imbalance between NORMAL and PNEUMONIA classes.
- The model produces false-positive predictions for some NORMAL images.
- The model has not been evaluated on external datasets from other hospitals or medical imaging systems.
- The experiment does not establish clinical reliability or suitability for real-world diagnosis.

## 7. Conclusion

This project demonstrates the development of a custom CNN for binary classification of chest X-ray images.

The model achieved 79.97% standard test accuracy and 94.05% AUC. After selecting a classification threshold of 0.74, it achieved 84.78% accuracy and 97.95% recall for pneumonia detection.

The results demonstrate the potential of CNN-based deep learning for medical image classification. However, the small validation dataset and false-positive predictions highlight areas that require further improvement.

Future improvements could include increasing the validation dataset size, experimenting with transfer-learning architectures such as DenseNet121, tuning the classification threshold using more representative validation data, and evaluating performance on independent external datasets.

This project is an educational deep learning experiment and is not intended to replace professional medical diagnosis.

---


