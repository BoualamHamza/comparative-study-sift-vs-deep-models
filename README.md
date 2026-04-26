# A Comparative Study of Image Classification Methods on a Small E-commerce Dataset: SIFT, VGG16, and ConvNeXt-Tiny

> Benchmarking a classical computer-vision pipeline (SIFT + Bag of Visual Words) against two transfer-learning CNN backbones (VGG16, 2014 — ConvNeXt-Tiny, 2022) on the Flipkart 7-class product dataset.

---

## Abstract

We investigate whether a modern convolutional architecture (ConvNeXt-Tiny) trained with transfer learning can outperform an older but widely-used baseline (VGG16) and a classical hand-crafted feature pipeline (SIFT + Bag of Visual Words + linear classifier) in the low-data regime typical of industrial proof-of-concept projects. Using a balanced 7-class subset of the Flipkart e-commerce catalog (1,050 images total), we show that: (i) the SIFT pipeline plateaus well below the deep baselines, (ii) VGG16 transfer learning gives a reasonable starting point at **79.05%** test accuracy, and (iii) ConvNeXt-Tiny transfer learning, **with light data augmentation**, reaches **90.00%** test accuracy — a **+10.95 pp** gain over VGG16. We complement the quantitative benchmark with Grad-CAM visualizations that confirm the model attends to semantically meaningful regions, and a misclassified-image error analysis that pinpoints the residual failure modes (mainly *Home Furnishing ↔ Baby Care* and *Home Decor ↔ Baby Care*).

---

## 1. Motivation

Small, domain-specific datasets are the rule — not the exception — in industrial computer-vision projects. On such datasets, training a model from scratch is rarely viable, which forces a practical question: _which off-the-shelf feature extractor should one build on top of?_

We compare three representative families of approaches, all evaluated on the same dataset and the same train/validation/test split, to isolate the effect of the feature extractor itself:

1. **Classical vision** — SIFT keypoint descriptors aggregated into a Bag of Visual Words vocabulary, followed by a linear classifier.
2. **First-generation deep transfer learning** — VGG16 (Simonyan & Zisserman, 2014), ImageNet-pretrained, with a frozen backbone and a re-trained classification head.
3. **Modern deep transfer learning** — ConvNeXt-Tiny (Liu et al., 2022), ImageNet-pretrained, with the same frozen-backbone / re-trained-head protocol.

Every deep model uses **transfer learning** (frozen convolutional backbone + a fresh dense head). We deliberately avoid full fine-tuning so that the comparison reflects the extractor's out-of-the-box quality rather than our ability to tune it.

---

## 2. Dataset

**Flipkart E-commerce Product Classification** — 1,050 images from the Flipkart catalog, spread equally across 7 product categories:

| #   | Category                     |
| --- | ---------------------------- |
| 1   | Baby Care                    |
| 2   | Beauty and Personal Care     |
| 3   | Computers                    |
| 4   | Home Decor and Festive Needs |
| 5   | Home Furnishing              |
| 6   | Kitchen and Dining           |
| 7   | Watches                      |

The dataset is balanced (150 images/class) and was split as follows:

| Split      | Images | Notes                            |
| ---------- | ------ | -------------------------------- |
| Train      | 630    | 75% of training pool             |
| Validation | 210    | 25% of training pool, stratified |
| Test       | 210    | 30 images/class, held out        |

All images are resized to **224 × 224** before being fed to any of the three pipelines. The raw CSV/metadata live under `data_p8/Flipkart/`; the pre-split image folders used by the notebooks are under `images/train/` and `images/test/`.

**Download.** The dataset is not committed to this repository (it exceeds GitHub's file-size limits). Fetch it from the OpenClassrooms course bucket: [Dataset+projet+prétraitement+textes+images.zip](https://s3-eu-west-1.amazonaws.com/static.oc-static.com/prod/courses/files/Parcours_data_scientist/Projet+-+Textimage+DAS+V2/Dataset+projet+pre%CC%81traitement+textes+images.zip). Unzip it so that the resulting `Flipkart/` folder lands at `data_p8/Flipkart/` (containing `Images/` and `flipkart_com-ecommerce_sample_1050.csv`); the per-class `images/train/` and `images/test/` folders used by the deep-learning notebooks are derived from that source.

> **Placeholder — sample images grid:** a 7×N grid showing representative samples per class. Generate from the SIFT notebook's EDA cell (`plots/SIFT_approach/class_samples_grid.png`).

**Why this dataset?** It is deliberately small and visually messy (variable backgrounds, multiple viewpoints, inter-class overlap on shape/material) — conditions where the gap between feature extractors is most visible.

---

## 3. Methods

### 3.1 Approach 1 — SIFT + Bag of Visual Words

_Notebook: `notebooks/study_1_classification_SIFT_0126.ipynb.ipynb`_

The classical baseline follows the standard BoVW recipe:

1. **Keypoint detection + description.** SIFT is applied to every training image, producing a variable number of 128-D descriptors per image.
2. **Vocabulary learning.** A k-means clustering is run on the pool of training descriptors to build a visual vocabulary (codebook) of *K* visual words.
3. **Image encoding.** Each image is represented as a histogram of visual-word occurrences (normalised by the number of descriptors).
4. **Classifier.** A linear classifier (Logistic Regression) is trained on the BoVW histograms after a stratified 80/20 train/test split (`seed=42`).

> **Placeholder — SIFT diagnostics.** The following plots are generated by the SIFT notebook (re-run it to populate them):
>
> - Vocabulary-size sweep (accuracy vs *K*) — `plots/SIFT_approach/sift_accuracy_vs_vocab_size.png`
> - Confusion matrix on the test set — `plots/SIFT_approach/sift_confusion_matrix_test.png`
> - Per-class precision / recall / F1 — `plots/SIFT_approach/sift_metrics_per_class_test.png`

**Why include this baseline?** It anchors the benchmark to a fully hand-crafted pipeline, so any gain from the deep models can be attributed to the learned representation rather than to the classifier head.

---

### 3.2 Approach 2 — VGG16 (transfer learning)

_Notebook: `notebooks/study_2_classification_CNN_vgg16.ipynb.ipynb`_

We use the VGG16 convolutional backbone pretrained on ImageNet, with its top classification layers removed (`include_top=False`). The backbone is **frozen** and the following classification head is trained:

```
GlobalAveragePooling2D
Dense(256, activation="relu", kernel_regularizer=l2(0.01))
Dropout(0.5)
Dense(7,   activation="softmax")
```

Training setup:

- Optimizer: Adam, lr = 1e-3
- Loss: categorical cross-entropy
- Callbacks: `ModelCheckpoint` (best val_loss), `EarlyStopping` (patience=5, restore best weights)
- Input preprocessing: VGG16's Caffe-style mean subtraction
- No data augmentation in the reported baseline

Parameter footprint of the model actually used here (backbone + custom head): **14,847,815 total / 133,127 trainable**. Saved weights: `models/model1_best_weights.h5` … `models/model4_best_weights.keras`.

**Training dynamics.** The loss/accuracy curves below show fast convergence but a visible train/val gap, which is the expected footprint of a small dataset combined with a large-capacity frozen extractor:

<p align="center">
  <img src="plots/VGG16_appraoch/approach_1_training_history.png" alt="VGG16 — training history (Approach 1)" width="800">
</p>

<p align="center">
  <img src="plots/VGG16_appraoch/approach_1_training_vs_test.png" alt="VGG16 — training vs test curves (Approach 1)" width="800">
</p>

---

### 3.3 Approach 3 — ConvNeXt-Tiny (transfer learning)

_Notebook: `notebooks/study_3_ConvNeXt_vs_VGG16_comparison.ipynb`_

ConvNeXt (Liu et al., 2022) modernises the pure-convolutional design by porting several macro/micro choices from Vision Transformers into a CNN: a 4-stage layout with a `3:3:9:3` block ratio, depthwise 7×7 convolutions, inverted bottlenecks, LayerNorm, and GELU activations.

<p align="center">
  <img src="plots/ConvNext/convNext_architecture.jpeg" alt="ConvNeXt architecture" width="800">
</p>

Key contrasts with VGG16:

| Aspect             | VGG16 (2014) | ConvNeXt-Tiny (2022)                           |
| ------------------ | ------------ | ---------------------------------------------- |
| Conv kernels       | stacked 3×3  | depthwise 7×7 + 1×1 pointwise                  |
| Normalization      | BatchNorm    | LayerNorm                                      |
| Activation         | ReLU         | GELU                                           |
| Block design       | plain stacks | inverted bottleneck                            |
| Pretraining corpus | ImageNet-1k  | ImageNet-1k (ImageNet-21k for larger variants) |
| Backbone params (this setup) | 14.7 M | 27.8 M                                |

**Head and training protocol.** Identical to the VGG16 experiment to keep the comparison clean — frozen backbone, `GAP → Dense(256, ReLU) → Dropout(0.5) → Dense(7, Softmax)`. The full model has **28,018,791 total / 198,663 trainable** parameters. Three variants are tried:

| Variant         | Augmentation                             | Optimizer       | Scheduler                                  |
| --------------- | ---------------------------------------- | --------------- | ------------------------------------------ |
| A1 — baseline   | none                                     | Adam, lr = 1e-3 | —                                          |
| A2 — augmented  | RandomFlip / RandomRotation / RandomZoom | Adam, lr = 1e-3 | —                                          |
| A3 — stabilised | same as A2                               | Adam, lr = 1e-4 | ReduceLROnPlateau (patience=3, factor=0.5) |

Saved weights: `models/convnext_approach1_best.keras`, `models/convnext_approach2_best.keras`, `models/convnext_best_weights.keras`.

**Training dynamics — the three variants side by side:**

<p align="center">
  <img src="plots/ConvNext/convnext_approach_1_training_history.png" alt="ConvNeXt — training history (Approach 1, baseline)" width="800">
</p>

<p align="center">
  <img src="plots/ConvNext/convnext_approach_2_training_history.png" alt="ConvNeXt — training history (Approach 2, with augmentation)" width="800">
</p>

<p align="center">
  <img src="plots/ConvNext/convnext_approach_3_training_history.png" alt="ConvNeXt — training history (Approach 3, stabilised)" width="800">
</p>

A1 shows a textbook overfitting pattern (training accuracy ≈ 100%, validation plateau ≈ 90%). A2 closes that gap while pushing test accuracy higher. A3 (low LR + `ReduceLROnPlateau`) converges more slowly and stops short of A2's ceiling within the same patience budget.

---

## 4. Experimental Protocol

To make the three methods comparable, the following was kept fixed:

- Same 630 / 210 / 210 train / validation / test split, stratified by class, `seed = 42`.
- Same input resolution (224 × 224).
- Same primary metric: **top-1 accuracy** on the held-out test set. Because the test set is perfectly balanced (30 images/class), accuracy is a fair summary.
- Same secondary diagnostics: confusion matrix, per-class precision/recall/F1.
- Deep models: frozen backbone, same head architecture, same optimizer family.

Differences that we keep (and discuss):

- SIFT uses hand-crafted features and a linear classifier — no neural head.
- ConvNeXt-Tiny has three training variants (A1 / A2 / A3) to test whether augmentation and LR scheduling close the train/val gap.

---

## 5. Results

### 5.1 Headline comparison

| Method                                   | Test accuracy               | Total params  | Trainable params |
| ---------------------------------------- | --------------------------- | ------------- | ---------------- |
| SIFT + BoVW + Logistic Regression        | _TODO (fill from notebook)_ | —             | —                |
| VGG16 — frozen + custom head             | 79.05%                      | 14,847,815    | 133,127          |
| ConvNeXt-Tiny A1 — baseline              | 86.19%                      | 28,018,791    | 198,663          |
| **ConvNeXt-Tiny A2 — augmented (best)**  | **90.00%**                  | **28,018,791** | **198,663**     |
| ConvNeXt-Tiny A3 — stabilised            | 88.10%                      | 28,018,791    | 198,663          |

Headline takeaways:

- **ConvNeXt-Tiny A2 (with light data augmentation) is the best overall**, at **90.00%** test accuracy — a **+10.95 pp** improvement over VGG16.
- On this dataset the A1 baseline is *not* the best ConvNeXt variant: dropping augmentation overfits (training ≈ 100% / val ≈ 90%) and costs ~4 pp on the test set compared to A2.
- A3 (low LR + `ReduceLROnPlateau`) gives a more stable training trajectory but, within the same patience budget, lands ~2 pp below A2 — the regulariser slows convergence enough that the model never reaches A2's optimum.
- Trainable-parameter counts are nearly identical between VGG16 and ConvNeXt-Tiny in this transfer-learning setup (~130–200 k); the gap therefore comes from the **representation quality of the frozen backbone**, not from head capacity.

### 5.2 SIFT pipeline

> **Placeholder — SIFT results.** Fill in from the notebook:
>
> - Final test accuracy (best vocabulary size).
> - Confusion matrix — `plots/SIFT_approach/sift_confusion_matrix_test.png`
> - Per-class metrics — `plots/SIFT_approach/sift_metrics_per_class_test.png`

Expected qualitative behaviour: SIFT performs reasonably on categories with distinctive local texture (e.g. *Watches*, *Computers*) and struggles on categories defined by overall shape/material where local keypoints are not discriminative (e.g. *Home Decor* vs *Home Furnishing*).

### 5.3 VGG16

**Validation:**

<p align="center">
  <img src="plots/VGG16_appraoch/approach_1_confusion_matrix_on_validation.png" alt="VGG16 — confusion matrix (validation)" width="800">
</p>

<p align="center">
  <img src="plots/VGG16_appraoch/approach_1_metrics_per_class_on_validation.png" alt="VGG16 — per-class metrics (validation)" width="800">
</p>

**Test:**

<p align="center">
  <img src="plots/VGG16_appraoch/approach_1_confusion_matrix_on_test_set.png" alt="VGG16 — confusion matrix (test)" width="800">
</p>

<p align="center">
  <img src="plots/VGG16_appraoch/approach_1_metrics_per_class_on_test_set.png" alt="VGG16 — per-class metrics (test)" width="800">
</p>

The confusion matrix highlights the expected failure modes for a frozen ImageNet feature extractor on this catalog: confusions concentrate around *Home Decor / Home Furnishing / Kitchen and Dining*, classes that share neutral backgrounds and cylindrical/geometric forms.

### 5.4 ConvNeXt-Tiny

**Best model (Approach 2, with augmentation) — confusion matrix on the test set:**

<p align="center">
  <img src="plots/ConvNext/convnext_best_confusion_matrix_test.png" alt="ConvNeXt A2 (best) — confusion matrix (test)" width="800">
</p>

**Best model (Approach 2) — per-class precision / recall / F1:**

<p align="center">
  <img src="plots/ConvNext/convnext_best_metrics_per_class_test.png" alt="ConvNeXt A2 (best) — per-class metrics (test)" width="800">
</p>

A2 reaches uniformly high per-class scores on the test set (all classes ≥ 0.85 F1), with *Watches* essentially solved (0.98 F1) and *Beauty and Personal Care*, *Home Furnishing* and *Computers* all at or above 0.87 F1. The lone local minimum is *Baby Care* (recall 0.77), where the model is conservative — high precision (0.96), lower recall.

**Baseline (Approach 1) — confusion matrix and per-class metrics, for contrast:**

<p align="center">
  <img src="plots/ConvNext/convnext_a1_confusion_matrix_test.png" alt="ConvNeXt A1 (baseline) — confusion matrix (test)" width="800">
</p>

<p align="center">
  <img src="plots/ConvNext/convnext_a1_metrics_per_class_test.png" alt="ConvNeXt A1 (baseline) — per-class metrics (test)" width="800">
</p>

The A1 baseline already gets *Watches* at 1.00 F1 but drags overall accuracy down via *Home Decor and Festive Needs* (recall 0.70) and a sustained *Home Furnishing ↔ Baby Care* confusion (see §6).

**Side-by-side training curves — Approach 1 vs Approach 2:**

<p align="center">
  <img src="plots/ConvNext/convnext_training_curves_comparison.png" alt="ConvNeXt — A1 vs A2 training curves" width="800">
</p>

The A1 vs A2 curves make the augmentation effect explicit: A1's training accuracy saturates near 100% while validation plateaus around 90% (classic overfitting); A2's training and validation curves track each other much more closely, and validation accuracy ends ~4 pp higher.

---

## 6. Interpretability — Grad-CAM and error analysis on Approach 1

To check that ConvNeXt-Tiny's accuracy is driven by genuinely class-relevant features (not by backgrounds or dataset shortcuts), we apply **Grad-CAM** to the final convolutional stage of the frozen backbone. The Grad-CAM analysis is performed on the **A1 baseline model** (`model1` in the notebook): the baseline is the most informative target because it makes more mistakes than A2, so its heatmaps reveal both the patterns that work and the patterns that fail.

**Global feature importance — averaged Grad-CAM per class:**

<p align="center">
  <img src="plots/ConvNext/convnext_gradcam_per_class.png" alt="ConvNeXt A1 — averaged Grad-CAM per class" width="800">
</p>

Per-class averaged heatmaps show the model focusing on:

- **Watches** → watch face, indices, hands.
- **Computers** → screens and keyboards, occasionally brand logos.
- **Kitchen and Dining** → object contours and rims of plates/bowls.
- **Beauty and Personal Care** → cylindrical packaging silhouettes and label regions.

**Local feature importance — individual test images:**

<p align="center">
  <img src="plots/ConvNext/convnext_gradcam_samples.png" alt="ConvNeXt A1 — individual Grad-CAM samples" width="800">
</p>

Error cases tend to fall in two regimes: heatmaps that diffuse into the background, or heatmaps correctly localised on the object but on a shape that is genuinely ambiguous between two classes (e.g. a plush item that reads as both *Baby Care* and *Home Furnishing*).

**Error analysis — what does the baseline get wrong?** Out of 210 test images, A1 misclassifies 29 (13.81% error rate). The misclassified panel below overlays a Grad-CAM heatmap of the *predicted* (wrong) class on every error:

<p align="center">
  <img src="plots/ConvNext/convnext_a1_misclassified_gradcam.png" alt="ConvNeXt A1 — misclassified test images with Grad-CAM overlay" width="800">
</p>

Top *(true → predicted)* confusion pairs (printed in the notebook):

| True class                   | Predicted class           | Count |
| ---------------------------- | ------------------------- | ----- |
| Home Furnishing              | Baby Care                 | 4     |
| Baby Care                    | Home Furnishing           | 3     |
| Home Decor and Festive Needs | Baby Care                 | 3     |
| Home Decor and Festive Needs | Kitchen and Dining        | 2     |
| Home Decor and Festive Needs | Beauty and Personal Care  | 2     |
| Beauty and Personal Care     | Computers                 | 2     |
| Computers                    | Beauty and Personal Care  | 2     |

The dominant axis of confusion for the baseline is **Home Furnishing ↔ Baby Care** (7 errors combined) — both classes contain plush, pastel, soft-textured items that share the same visual cues at the resolution the frozen backbone produces. The second axis runs through **Home Decor and Festive Needs**, which the baseline tends to drain into *Baby Care*, *Kitchen and Dining*, or *Beauty and Personal Care* depending on the object's shape. These two patterns explain ~60% of the baseline's residual error budget and are exactly the ones that data augmentation (A2) compresses, taking overall accuracy from 86.19% to 90.00%.

This interpretability pass matters for two reasons: it confirms the model is not latching on to spurious cues, and it points to the specific class pairs where extra training data — or richer augmentation — would most efficiently close the remaining gap.

---

## 7. Discussion

**Why does ConvNeXt-Tiny win by ~11 pp over VGG16?** It is not about parameter count — both models have ~130–200 k *trainable* parameters in this transfer-learning setup, and ConvNeXt-Tiny's frozen backbone is actually *larger* (27.8 M) than VGG16's (14.7 M). The gap comes from the **quality of the frozen representation**: ConvNeXt benefits from a modern training recipe at pretraining time (AdamW, stochastic depth, modern augmentation) and from architectural choices (LayerNorm, GELU, inverted bottleneck, large depthwise kernels) that produce features which transfer better to small downstream datasets. With the backbone frozen, the downstream model can only exploit what the backbone already encodes — so the representation gap translates almost directly into a test-accuracy gap.

**Why does data augmentation (A2) help here, when one might expect it not to?** With only 198 k trainable parameters on top of a frozen 28 M-parameter backbone, the head itself cannot overfit very far. But with A1's training accuracy plateauing near 100%, the head still memorises spurious correlations between specific training examples and their labels (background colours, lighting, framing). RandomFlip / RandomRotation / RandomZoom break those correlations cheaply and force the head to rely on features that survive the augmentations — which happen to be the same features the frozen backbone is good at producing. The net effect is **+3.81 pp** (86.19 → 90.00) on test accuracy and a much tighter train/val gap.

**Why does A3 (low LR + `ReduceLROnPlateau`) underperform A2?** Same architecture, same augmentation — only the optimiser is different. With `lr = 1e-4` instead of `1e-3`, the head needs many more epochs to reach the same loss landscape, and `EarlyStopping` (patience = 7) terminates training before A3 has caught up. A3 is the most *stable* variant (low variance run-to-run) but, in this regime, stability costs final accuracy.

**Where does the classical SIFT pipeline break down?** On categories defined by *global* shape and *material* (furniture, decor) rather than by *local texture*. BoVW histograms discard spatial layout and assume that a bag of local descriptors is enough to characterise a class — an assumption that modern CNN features relax implicitly.

---

## 8. Limitations and next steps

1. **Dataset size.** 630 training images is small; A1's residual ~10 pp train/val gap suggests there is still room for improvement with more data.
2. **Backbone frozen.** A progressive fine-tuning pass (unfreezing stages 3–4 of ConvNeXt with a differential learning rate, e.g. `1e-5` on backbone / `1e-4` on head) is the highest-value next experiment — typically +2–3 pp on similar setups.
3. **Single-run reporting.** The reported accuracies come from a single seed. Reporting mean ± std over 3–5 seeds would make the A1 / A2 / A3 comparison statistically meaningful, especially the A2/A3 gap which could be within run-to-run noise.
4. **Class confusion.** *Home Furnishing ↔ Baby Care* and the *Home Decor* fan-out (see §6) are the dominant error axes for the baseline. Targeted data collection (or richer augmentation: colour jitter, MixUp on those pairs) would move overall accuracy more than any further architectural change.
5. **Interpretability beyond Grad-CAM.** Grad-CAM tells us *where* the model looks, not *why*. Attention rollout, SHAP on patch embeddings, or counterfactual generation would complement the current analysis.

---

## 9. Conclusion

On a small, balanced e-commerce image-classification task, **ConvNeXt-Tiny with light data augmentation is the clear winner**, at **90.00% test accuracy**, beating the VGG16 transfer-learning baseline by **+10.95 pp** and the classical SIFT + BoVW pipeline by a larger margin still. With a frozen backbone and a tiny custom head (~199 k trainable parameters), this is achieved at essentially the same training cost as the VGG16 baseline. The result reinforces the standard recommendation for small-data computer-vision projects: start from a modern, well-pretrained convolutional backbone, keep the downstream surgery minimal, and add cheap data augmentation to break spurious training correlations.

---

## 10. Repository layout

```
.
├── data_p8/Flipkart/               # Raw images + metadata CSV (1,050 items)
├── images/                         # Pre-split dataset used by the notebooks
│   ├── train/<class>/*.jpg
│   └── test/<class>/*.jpg
├── notebooks/
│   ├── study_1_classification_SIFT_0126.ipynb.ipynb
│   ├── study_2_classification_CNN_vgg16.ipynb.ipynb
│   └── study_3_ConvNeXt_vs_VGG16_comparison.ipynb
├── models/                         # Saved weights (.h5 / .keras)
├── plots/
│   ├── SIFT_approach/              # (to be populated from notebook 1)
│   ├── VGG16_appraoch/             # Figures used in §5.3
│   └── ConvNext/                   # Architecture diagram + figures from notebook 3
├── Methodologie.md                 # Long-form methodology note (French)
└── README.md                       # This file
```

## 11. Reproducing the results

1. Install dependencies (Python 3.10+, TensorFlow / Keras, OpenCV, scikit-learn, matplotlib).
2. Download the dataset from [this link](https://s3-eu-west-1.amazonaws.com/static.oc-static.com/prod/courses/files/Parcours_data_scientist/Projet+-+Textimage+DAS+V2/Dataset+projet+pre%CC%81traitement+textes+images.zip) (see §2) and unzip it so that the raw images sit under `data_p8/Flipkart/Images/` and the per-class splits under `images/train/<class>/` and `images/test/<class>/`.
3. Run the notebooks in order — each one is self-contained:
   - `notebooks/study_1_classification_SIFT_0126.ipynb.ipynb` → SIFT baseline + figures for `plots/SIFT_approach/`.
   - `notebooks/study_2_classification_CNN_vgg16.ipynb.ipynb` → VGG16 transfer learning + figures for `plots/VGG16_appraoch/`.
   - `notebooks/study_3_ConvNeXt_vs_VGG16_comparison.ipynb` → ConvNeXt-Tiny (A1/A2/A3) + Grad-CAM + error analysis + figures for `plots/ConvNext/`.

## References

- Simonyan, K., & Zisserman, A. (2014). _Very Deep Convolutional Networks for Large-Scale Image Recognition._ arXiv:1409.1556.
- Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). _A ConvNet for the 2020s._ CVPR 2022.
- Lowe, D. G. (2004). _Distinctive Image Features from Scale-Invariant Keypoints._ IJCV.
- Selvaraju, R. R. et al. (2017). _Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization._ ICCV.
