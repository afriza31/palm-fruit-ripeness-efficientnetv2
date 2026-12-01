# Palm Fruit Ripeness Classification with EfficientNetV2

> **Work in progress.** This is the code for my undergraduate thesis (skripsi). Experiments are ongoing and the results below are not final.

Image classification of oil palm fresh fruit bunches into six ripeness / condition classes using EfficientNetV2-S, -M and -L with progressive learning, adapted from the paper *EfficientNetV2: Smaller Models and Faster Training* (Tan & Le, 2021).

> **Ringkasan (ID):** Kode skripsi klasifikasi tingkat kematangan tandan buah segar kelapa sawit (6 kelas) menggunakan EfficientNetV2-S/M/L dengan *progressive learning*. Masih dalam pengerjaan; hasil belum final.

## Goal
Automatically classify palm fruit bunch images by ripeness so that grading can be faster and more consistent than manual visual sorting.

## Dataset
Image dataset in `train / valid / test` folders, six classes. The images are **not included** in this repository.

| Class | Description | Train | Valid | Test | Total |
|---|---|---|---|---|---|
| empty_bunch | Empty bunch, or most fruit detached | 161 | 42 | 21 | 224 |
| overripe | Overripe fruit | 303 | 86 | 34 | 423 |
| ripe | Ripe fruit | 789 | 233 | 124 | 1,146 |
| rotten | Rotten or physically damaged fruit | 54 | 22 | 10 | 86 |
| underripe | Underripe fruit | 695 | 193 | 100 | 988 |
| unripe | Unripe fruit | 114 | 29 | 14 | 157 |
| **Total** | | **2,116** | **605** | **303** | **3,024** |

Expected folder layout:
```
palm-fruit.folder/
  train/<class_name>/*.jpg
  valid/<class_name>/*.jpg
  test/<class_name>/*.jpg
```

## Method
1. **`01_generate_dataset_fixed_augmentation.ipynb`**: builds `palm-fruit-fixed`. Each training image is kept and gets 2 fixed augmented copies (random rotation 10°, random resized crop 240, horizontal flip), giving 6,348 training images. Validation and test images are copied without augmentation. Seed 42.
2. **`02` / `03` / `04` EfficientNetV2-S / M / L** (PyTorch, ImageNet-pretrained `torchvision` weights):
   - Phase 1: train the classifier head with **progressive learning** in 4 stages, increasing image size, RandAugment magnitude and dropout (and mixup for M and L), following the paper's settings.
   - Phase 2: unfreeze all layers and fine-tune at the final image size.
   - RMSprop optimizer, cosine learning-rate schedule, early stopping, mixed precision (AMP). Class weighting is used in M and L.
   - Trained on Google Colab (NVIDIA A100).

## Current results (test set, 303 images)

| Model | Test accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| EfficientNetV2-S | 95.05% | 0.9381 | 0.9499 |
| EfficientNetV2-M | 96.70% | 0.9176 | 0.9651 |
| EfficientNetV2-L | 91.42% | 0.8721 | 0.9124 |

Observations so far:
- EfficientNetV2-M has the highest test accuracy; EfficientNetV2-S has the best macro F1.
- `rotten` is the hardest class (only 10 test images): recall 0.70 for S and 0.50 for M and L.
- The larger L model did not perform better on this dataset size.

These numbers come from the executed notebooks and may change as the thesis is finalised.

## How to run
1. Put the dataset in `palm-fruit.folder/` next to the notebooks.
2. Run `01_generate_dataset_fixed_augmentation.ipynb` to create `palm-fruit-fixed/`.
3. Run any of the training notebooks (a GPU is strongly recommended; they were written for Google Colab).

```bash
pip install -r requirements.txt
```

## Tech
Python, PyTorch, torchvision, EfficientNetV2, scikit-learn, Matplotlib, Google Colab.

## Author
Muhammad Naufal Afriza, Informatics, Universitas Ahmad Dahlan
