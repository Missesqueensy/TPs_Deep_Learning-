# Deep Learning Labs: Optimization, Segmentation & Image Captioning

This repository contains the complete implementation, optimization protocols, and comprehensive analysis for three major milestones in Deep Learning: Feedforward Neural Networks Optimization, Semantic Image Segmentation, and Multimodal Image Captioning with Visual Attention.

 📌 Repository Overview

 Part 1: Optimization of Deep Feedforward Networks (FFN)
Focused on building, regularizing, and tuning a Multi-Layer Preceptron (MLP) for regression using the California Housing Dataset.
* Architecture & Regularization: Implemented a robust MLP incorporating Batch Normalization, Dropout, and L2 Regularization (Weight Decay) to mitigate overfitting.
* Gradient Clipping: Applied gradient clipping boundaries to stabilize neural network weight updates during backpropagation.
* Hyperparameter Tuning: Conducted rigorous optimization campaigns comparing Grid Search and Random Search methodologies evaluated across MSE, MAE, and $R^2$ metrics.

 Part 2: Semantic Image Segmentation (U-Net)
Focused on pixel-level classification using the Oxford-IIIT Pet Dataset to segment images into three categories: Animal Interior, Background, and Boundary/Contour.
* SimpleUNet: Developed a lightweight encoder-decoder architecture from scratch (~7.8M parameters).
* Transfer Learning (TransferUNet): Leveraged a pre-trained backbone, evaluating both a Frozen Encoder setup (fast training, decoder-only optimization) and Full Fine-Tuning with differential learning rates.
* Class Imbalance Handling: Implemented a custom pixel-weighting strategy in the Cross-Entropy loss to tackle severe background-to-contour imbalances.

### Part 3: Multimodal Image Captioning (CNN + LSTM with Attention)
Focused on generating natural language descriptions from images by bridging Computer Vision and Natural Language Processing (NLP).
* Encoder-Decoder Architecture: Paired a CNN feature extractor with an LSTM network textual sequence generator.
* Visual Attention Mechanism: Implemented a dynamic Bahdanau (soft) attention layer allowing the LSTM to focus on specific spatial regions of the image at each token generation step.
* Evaluation Metrics: Quantitatively evaluated text generation performance using BLEU-1/4, METEOR, and CIDEr metrics.


 📊 Key Results & Syntheses
 1. Segmentation Architecture Benchmarks
| Model / Scenario | Parameter Count | Target mIoU | Key Characteristics |
| :--- | :---: | :---: | :--- |
| SimpleUNet | ~7.8M | 55% – 65% | Lightweight, ideal for embedded deployment. |
| TransferUNet (Frozen)** | ~25M | 70% – 78% | Rapid prototyping, fast convergence. |
| TransferUNet (Fine-Tuned)** | ~25M | 75% – 82% | Best performance, highly refined boundary definitions. |

 2. Segmentation Error Analysis
The Animal Interior class achieved excellent stability ($\text{Dice} = 0.9042$) due to strong internal visual coherence. However, the high contour loss penalty successfully captured fine silhouettes but introduced a strict transition trade-off, causing slight over-segmentation along background borders and dropping the Background $\text{IoU}$ to $0.5194$.

 3. FFN Optimization Insights
* Integration of Batch Normalization and Dropout successfully bridged the generalization gap between training and validation loss curves.
* Random Search proved more resource-efficient than standard Grid Search, identifying higher-performing hyperparameter spaces in significantly less computation time.



 🛠️ Tech Stack & Libraries
* Framework: PyTorch
* Data Pipelines: Torchvision `v2` transforms (synchronized geometric augmentations) & Scikit-Learn pipelines.
* Visualization: Matplotlib, Seaborn, OpenCV
* Environment: Kaggle / Google Colab (CUDA Accelerated)
