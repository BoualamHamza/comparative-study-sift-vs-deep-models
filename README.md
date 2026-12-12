# SIFT vs VGG16 vs ConvNeXt-Tiny on a small product-image dataset

How much does the feature extractor matter when you only have about a thousand images? I took 1,050 product photos from the Flipkart catalog (7 categories, 150 images each) and compared three ways of classifying them:

1. **SIFT + bag of visual words**: hand-crafted keypoint descriptors, a k-means vocabulary, then logistic regression.
2. **VGG16** (2014), pretrained on ImageNet, backbone frozen, small classification head trained on top.
3. **ConvNeXt-Tiny** (2022), same recipe as VGG16.

For both CNNs only the head is trained (about 130k to 200k parameters). The backbone stays frozen, so the comparison is mostly about how good each network's pretrained features are out of the box.

## Results

Top-1 accuracy on the same held-out test set for every model (210 images, 30 per class). With so few test images, one image is worth about half a point, so I've added 95% confidence intervals (Wilson).

| Model | Test accuracy | 95% CI |
| --- | --- | --- |
| ConvNeXt-Tiny, with augmentation (A2) | **90.0%** | 85.2 – 93.4 |
| ConvNeXt-Tiny, lower learning rate (A3) | 88.1% | 83.0 – 91.8 |
| ConvNeXt-Tiny, no augmentation (A1) | 86.2% | 80.9 – 90.2 |
| VGG16, best of 4 runs | 79.0% | 73.0 – 84.0 |
| SIFT + BoVW + logistic regression | 39.5% | 33.2 – 46.3 |
| *Random guessing* | *14.3%* | |

What I take away from this:

- **Hand-crafted features are far behind.** SIFT + bag of visual words gets 39.5%. That's almost three times chance, but only half of what a frozen VGG16 gets with no tuning at all.
- **ConvNeXt-Tiny is clearly better than VGG16**, by about 11 points, and the intervals don't overlap. Both use the same head, a similar number of trainable parameters and the same data, so the gap comes from the pretrained features.
- **The three ConvNeXt variants are basically tied.** They're 8 images apart at most, the intervals overlap heavily, and all three sit at about 90% on the validation set. I wouldn't claim that augmentation "won" on the strength of one run.
- **Most remaining errors come from the data, not the model.** Every CNN confuses the same three classes (Baby Care, Home Furnishing, Home Decor), and many of those products really are ambiguous. More on that below.

### Per-class F1 on the test set

| Class | SIFT | VGG16 | ConvNeXt A1 | ConvNeXt A2 |
| --- | --- | --- | --- | --- |
| Baby Care | 0.27 | 0.64 | 0.81 | 0.85 |
| Beauty and Personal Care | 0.54 | 0.77 | 0.84 | 0.92 |
| Computers | 0.40 | 0.74 | 0.87 | 0.87 |
| Home Decor and Festive Needs | 0.38 | 0.71 | 0.78 | 0.86 |
| Home Furnishing | 0.38 | 0.71 | 0.85 | 0.92 |
| Kitchen and Dining | 0.34 | 0.80 | 0.89 | 0.90 |
| Watches | 0.39 | 0.95 | 1.00 | 0.98 |
| **Macro average** | **0.39** | **0.76** | **0.86** | **0.90** |

The VGG16 column comes from the last (correctly labelled) evaluation in notebook 02. That evaluation gives 75.7% overall instead of 79.0%; see [caveats](#caveats).

Watches is easy for every CNN: a watch dial on a white background is hard to mistake. SIFT, on the other hand, gets only 9 of the 30 watches right (more on why below). ConvNeXt improves on VGG16 for every class. The biggest gains are on Baby Care and Home Furnishing (+0.21 F1 each), which are exactly the classes VGG16 mixes up.

### Where the CNNs go wrong

<p align="center">
  <img src="plots/vgg16/vgg16_confusion_matrix_test.png" alt="VGG16 confusion matrix on the test set" width="49%">
  <img src="plots/convnext/convnext_best_confusion_matrix_test.png" alt="ConvNeXt-Tiny A2 confusion matrix on the test set" width="49%">
</p>
<p align="center"><em>Left: VGG16. Right: ConvNeXt-Tiny A2. Rows are true classes, columns are predictions.</em></p>

The same pattern shows up for every CNN:

- VGG16 predicts *Baby Care* for 10 of the 30 Home Furnishing images and 7 of the 30 Home Decor images. Almost half of its errors land in that one column.
- ConvNeXt A1's most common mistake is Home Furnishing ↔ Baby Care (7 of its 29 errors), followed by Home Decor leaking into Baby Care, Kitchen and Beauty.
- ConvNeXt A2 cleans most of that up, but 4 Baby Care images still go to Home Furnishing, which is a fifth of its 21 errors.

The category breakdown in the CSV explains it. **56% of "Baby Care" is infant clothing and another 10% is baby bedding**, while close to 90% of "Home Furnishing" is bed linen, bath linen, curtains, table linen and cushions. So both classes are mostly *printed fabric photographed flat or folded*. Some test images are honestly ambiguous: one of the "errors" is a kids' Angry Birds bedsheet labelled Baby Care that the model calls Home Furnishing, and two are stacks of towels labelled Home Furnishing that it calls Baby Care.

Going from A1 to A2 (adding augmentation) gained 8 test images in total: +6 on Home Decor and +4 on Home Furnishing, but −3 on Baby Care and −1 on Watches. Those numbers are small, but they fit the idea that augmentation mostly helps the visually messy home categories.

### What the model looks at (Grad-CAM, ConvNeXt A1)

<p align="center">
  <img src="plots/convnext/convnext_gradcam_samples.png" alt="Grad-CAM on correctly classified test images" width="100%">
</p>

On correctly classified images the heatmaps mostly sit on the product itself (the pot, the bib, the router, the bottles) rather than on the white background, which is what you'd hope for. They don't always land on the part a human would point to, though: on the mug, for example, the heat is on the edge of the image.

<p align="center">
  <img src="plots/convnext/convnext_a1_misclassified_gradcam.png" alt="Grad-CAM on misclassified test images" width="100%">
</p>

The misclassified images (8 of A1's 29 errors) are more revealing. On the towels and the bedsheet the model is looking at the right object; it's the object that's ambiguous. Several of the other mistakes are about shape: a glass vase on a metal stand reads as kitchenware, and a dark wooden shelf gets called Kitchen and Dining. I don't think a better backbone fixes these. Cleaner labels, or merging the textile categories, would help more.

The notebook also computes an average Grad-CAM per class ([`convnext_gradcam_per_class.png`](plots/convnext/convnext_gradcam_per_class.png)). Apart from Watches, those averages are too blurred to say much, because averaging heatmaps over images with different framings mostly produces a blob in the middle.

### Training curves

<p align="center">
  <img src="plots/convnext/convnext_training_curves_comparison.png" alt="ConvNeXt-Tiny A1 vs A2 training curves" width="85%">
</p>

Both A1 and A2 reach about 98% training accuracy while validation levels off around 90% after only 4 to 5 epochs. The frozen features are good enough that the head separates the classes almost immediately, and what's left is mostly the hard 10%. A1's loss sits higher than A2's because A1 adds an L2 penalty on the head, so the two loss curves aren't directly comparable.

<p align="center">
  <img src="plots/convnext/convnext_approach_3_training_history.png" alt="ConvNeXt-Tiny A3 training curves" width="85%">
</p>

A3 uses a 10× smaller learning rate. It learns slowly but steadily, and its validation loss was still going down when training hit the 50-epoch limit. `ReduceLROnPlateau` never triggered. So 88.1% is an under-trained result, not a ceiling.

<p align="center">
  <img src="plots/vgg16/vgg16_training_history.png" alt="VGG16 training curves (best run)" width="70%">
</p>

The best VGG16 run plateaus at about 75 to 78% validation accuracy within 5 epochs. (The plotting library labels the validation curve "Test".)

### SIFT + bag of visual words

<p align="center">
  <img src="plots/sift/sift_confusion_matrix_test.png" alt="SIFT + BoVW confusion matrix on the test set" width="60%">
</p>

SIFT reaches 39.5% on the test set with a 400-word vocabulary picked on the validation set. Validation accuracy is flat between 200 and 800 words (37 to 38%, see [`sift_accuracy_vs_vocab_size.png`](plots/sift/sift_accuracy_vs_vocab_size.png)), so the vocabulary size isn't what's holding it back.

The confusion matrix shows what a bag of keypoints can't see:

- **Watches**, which every CNN gets right 29 or 30 times out of 30, is right only 9 times. A bag of visual words throws away where each keypoint is, so the global shape ("a round thing with a strap") is gone. What's left (local gradients around digits, logos and edges) looks a lot like any other product.
- **Computers** works as a default answer: 64 test images are predicted as Computers, but only 19 of them are.
- **Beauty and Personal Care** does best (17 of 30). My guess is that bottles and boxes covered in printed text and logos give SIFT exactly the kind of local detail it's good at.

The unsupervised view agrees: clustering a t-SNE projection of the SIFT histograms gives an adjusted Rand index of 0.06 against the true classes, compared with 0.40 for VGG16 features in notebook 02.

*Note:* an earlier version of notebook 01 computed the features in `os.listdir()` order but took the labels in CSV order. Each image's histogram got paired with another image's label, and accuracy dropped to about chance level (16%). That's fixed now. SIFT also uses the same train/validation/test split as the CNNs, and its vocabulary is learned on training images only.

## Setup

### Data

The [Flipkart e-commerce sample](https://s3-eu-west-1.amazonaws.com/static.oc-static.com/prod/courses/files/Parcours_data_scientist/Projet+-+Textimage+DAS+V2/Dataset+projet+pre%CC%81traitement+textes+images.zip) used in the OpenClassrooms data science course: 1,050 products with one photo each, and the top level of the category tree as the label.

<p align="center">
  <img src="plots/sift/class_samples_grid.png" alt="Four random samples per class" width="520">
</p>

The 7 classes are Baby Care, Beauty and Personal Care, Computers, Home Decor and Festive Needs, Home Furnishing, Kitchen and Dining, and Watches. Backgrounds are mostly white, but framing, scale and the number of items per photo vary a lot, and a few images are very large (one is over 90 megapixels).

Split used by all three notebooks (same split code, so the 210 test images are identical):

| Split | Images | How |
| --- | --- | --- |
| Train | 630 | the other 75% of the 840 non-test images |
| Validation | 210 | 25% of the 840 non-test images, seed 42 (Keras' `validation_split` for the CNNs, a stratified `train_test_split` for SIFT) |
| Test | 210 | stratified 20% of the full set (seed 42), 30 per class |

All images are resized to 224 × 224.

### Models

All CNN models use the same head on top of the frozen backbone: `GlobalAveragePooling2D → Dense(256, ReLU) → Dropout(0.5) → Dense(7, softmax)`, trained with categorical cross-entropy and early stopping on validation loss.

**SIFT + BoVW** (notebook 01): up to 500 SIFT keypoints per histogram-equalized grayscale image, a `MiniBatchKMeans` vocabulary learned on the training images only, normalized visual-word histograms, and logistic regression trained on the 630 training images. The vocabulary size K ∈ {50, 100, 200, 400, 800} is picked on validation (K = 400).

**VGG16** (notebook 02): four runs with different input pipelines. All four are reported here because the setup clearly mattered:

| Run | Input pipeline | Preprocessing | Augmentation | Optimizer | Test acc. |
| --- | --- | --- | --- | --- | --- |
| 1 | NumPy arrays | VGG16 `preprocess_input` | none | RMSprop | 73.3% |
| 2 | `ImageDataGenerator` | VGG16 `preprocess_input` | rotation, shifts, flip | RMSprop | 77.1% |
| 3 | `tf.data` | none (raw 0–255 pixels) | none | RMSprop | 72.9% |
| 4 | `tf.data` | rescale to [−1, 1] | flip, ±20° rotation, 10% zoom | Adam | **79.0%** |

14.8M parameters in total, 133k trainable.

**ConvNeXt-Tiny** (notebook 03): Keras' `ConvNeXtTiny` with ImageNet weights. It does its own input preprocessing, so it takes raw pixels. 28.0M parameters in total, 199k trainable.

| Variant | Augmentation | Head regularization | Optimizer | Epochs run (best) | Test acc. |
| --- | --- | --- | --- | --- | --- |
| A1 | none | L2 (0.01) on both dense layers | Adam, 1e-3 | 33 (28) | 86.2% |
| A2 | flip, ±18° rotation, 10% zoom | dropout only | Adam, 1e-3 | 17 (12) | **90.0%** |
| A3 | same as A2 | dropout only | Adam, 1e-4 + `ReduceLROnPlateau` | 50 (50) | 88.1% |

On a Colab GPU, A1, A2 and A3 took 9, 4 and 13 minutes to train.

How the two backbones differ:

| | VGG16 (2014) | ConvNeXt-Tiny (2022) |
| --- | --- | --- |
| Convolutions | stacked 3×3 | 7×7 depthwise + 1×1 pointwise |
| Normalization | none in the original model | LayerNorm |
| Activation | ReLU | GELU |
| Block design | plain conv stacks | inverted bottleneck with residuals |
| ImageNet training | SGD, basic augmentation | AdamW, heavy augmentation, stochastic depth |

ConvNeXt is a ResNet modernised step by step with design choices borrowed from vision transformers ([Liu et al., 2022](https://arxiv.org/abs/2201.03545)). A good part of its advantage probably comes from that much stronger ImageNet training recipe, not just the architecture.

<p align="center">
  <img src="plots/convnext/convnext_architecture.jpeg" alt="ConvNeXt architecture" width="360">
</p>

## Caveats

These are the things I'd fix before trusting the numbers to the last point:

- **The VGG16 number isn't stable.** `model.evaluate()` on the best run gives 79.0%, but re-predicting the same model at the end of notebook 02 gives 75.7%, and I haven't tracked down what changed between the two cells. Either way, ConvNeXt leads by 11 to 14 points.
- **VGG16 may be slightly handicapped.** Its best run feeds it inputs scaled to [−1, 1] instead of the mean-subtracted BGR input it was trained on. A run with the correct `preprocess_input`, augmentation and Adam is missing.
- **Model selection used the test set.** Both the "best of 4" VGG16 run and the "best" ConvNeXt variant were picked by test accuracy. On validation the three ConvNeXt variants are tied at about 90%.
- **One seed per run.** The A1/A2/A3 differences in particular are within run-to-run noise.
- **A1 vs A2 changes two things at once** (augmentation added and L2 removed), so the 3.8-point difference can't be credited to augmentation alone.

## Next steps

- Re-run VGG16 with its proper preprocessing plus augmentation and Adam.
- Repeat the ConvNeXt runs over 3 to 5 seeds and select on validation, not test.
- Fine-tune the last ConvNeXt stage with a small learning rate. That's the experiment most likely to move the number, now that the frozen-backbone ceiling looks like about 90%.
- Look at the Baby Care / Home Furnishing labels directly. Some of the "errors" are arguably correct.

## Repository layout

```
.
├── notebooks/
│   ├── 01_sift_bovw.ipynb                 SIFT + bag of visual words
│   ├── 02_vgg16_transfer_learning.ipynb   VGG16, four training setups
│   └── 03_convnext_tiny_vs_vgg16.ipynb    ConvNeXt-Tiny A1/A2/A3, Grad-CAM, final comparison
├── plots/
│   ├── sift/
│   ├── vgg16/
│   └── convnext/
├── requirements.txt
└── README.md
```

The dataset (`data/`), the per-class image folders (`images/`) and the trained weights (`models/`) are not committed.

## Running it

1. Install the dependencies (Python 3.12+):

   ```bash
   pip install -r requirements.txt
   ```

2. Download the dataset from the link above and unzip it so you have `data/Flipkart/Images/` and `data/Flipkart/flipkart_com-ecommerce_sample_1050.csv`.
3. Build the `images/train/<class>/` and `images/test/<class>/` folders used by notebooks 02 and 03. Notebook 02 makes the 840/210 split and has two commented-out cells (under "Approche nouvelle par Dataset") that copy the images into those folders. Run them once, adjusting the paths in those cells to where you put the data.
4. Check the path cell at the top of each notebook. Notebook 01 works both on Google Colab and locally (from `notebooks/`). Notebook 03 was run on Colab and reads from `drive/MyDrive/comparative-study-sift-vs-deep-models/...`. Notebook 02 was run locally with paths relative to `notebooks/`.
5. Run the notebooks in order. A GPU is recommended for 02 and 03; notebook 01 runs on CPU in about 10 minutes.

## References

- D. G. Lowe. *Distinctive Image Features from Scale-Invariant Keypoints.* IJCV, 2004.
- K. Simonyan, A. Zisserman. *Very Deep Convolutional Networks for Large-Scale Image Recognition.* [arXiv:1409.1556](https://arxiv.org/abs/1409.1556), 2014.
- R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV, 2017.
- Z. Liu et al. *A ConvNet for the 2020s.* CVPR, 2022. [arXiv:2201.03545](https://arxiv.org/abs/2201.03545)
