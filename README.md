# GTZAN Quality Impact: Analyzing the Effect of Dataset Flaws on Music Genre Classification

This repository contains the experimental notebooks accompanying the paper:

> **"Analyzing the Impact of Flawed Datasets: A Case Study on GTZAN"**  
> Moritz Köhn, Technische Hochschule Ulm

## Overview

The GTZAN dataset is widely used for music genre recognition but contains documented issues such as duplicates, mislabeling, and artist overlap. This repository provides reproducible experiments demonstrating how these flaws affect model evaluation.

We compare model performance under two data regimes:
1. **Original Split**: Standard stratified random split (no artist filtering)
2. **Cleaned Split**: Artist-filtered split following [Flexer & Grill (2016)](https://doi.org/10.1109/ICASSP.2016.7472170) and grounded in Sturm's dataset analysis

## Key Findings

| Model | Original Split | Cleaned Split | Δ |
|-------|---------------|---------------|---|
| MLP (Tabular Features) | 73.65% | 49.52% | -24.13% |
| VGG-19 (Transfer Learning) | 59% | 53% | -6% |
| ResNet-50 (Head Only) | 63% | 57% | -6% |
| ResNet-50 (Fine-Tuned) | 67% | 60% | -7% |

## Repository Structure

```
notebooks/
├── Experiment 1/                    # MLP on Tabular Audio Features
│   ├── experiment_1_mlp_optuna_30sec.ipynb      # Optuna hyperparameter optimization
│   └── comparison_mlp_optuna_vs_corrected.ipynb # Original vs. cleaned split comparison
│
├── Experiment 2/                    # Transfer Learning (VGG-19)
│   ├── experiment_2_transfer_learning_final_layer.ipynb    # Original split
│   └── experiment_2_transfer_learning_corrected_images.ipynb # Cleaned split
│
└── ResNet-50/                       # Optimized ResNet-50 Fine-Tuning
    ├── experiment_3_resnet_optimized.ipynb      # Original split
    └── experiment_4_resnet_corrected_data.ipynb # Cleaned split
```

## Experiments

### Experiment 1: MLP on Tabular Features
- **Model**: Optuna-optimized MLP (1 hidden layer, 450 units, dropout 0.28)
- **Features**: 30-second aggregated audio descriptors (MFCCs, spectral features, etc.)
- **Result**: Accuracy drops from 73.65% to 49.52% when using the cleaned split

### Experiment 2: Transfer Learning with VGG-19
- **Model**: VGG-19 pretrained on ImageNet, head-only training
- **Input**: Mel-spectrogram images
- **Result**: Accuracy drops from 59% to 53%

### Experiment 3 & 4: Optimized ResNet-50
- **Model**: ResNet-50 with custom head and two-stage training (warmup + fine-tuning)
- **Techniques**: Differential learning rates, AdamW, early stopping
- **Result**: Accuracy drops from 67% to 60%

## Data Sources

- **GTZAN Dataset**: [Kaggle Distribution](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)
- **Cleaned Splits**: Based on [Flexer & Grill (2016)](https://doi.org/10.1109/ICASSP.2016.7472170) fault-filtered folds

## Requirements

```
torch
torchvision
scikit-learn
pandas
numpy
matplotlib
seaborn
optuna
```

## Citation

If you use this code, please cite:

```bibtex
@misc{koehn2026gtzan,
  author = {K{\"o}hn, Moritz},
  title = {Analyzing the Impact of Flawed Datasets: A Case Study on GTZAN},
  year = {2026},
  institution = {Technische Hochschule Ulm}
}
```

## License

MIT License
