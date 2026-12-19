# Visual inspection of mineral wool pipe insulation

A small gap between layers of mineral wool can leave the outer edge perfectly round. This project combines local CNN predictions with measurements of shape, texture and material coverage to flag defective pipe insulation from a single end-view image.

**47 of 50 defects detected** in five-fold cross-validation, with 18 false alarms among 450 good samples. The complete classifier runs on CPU as a single **96.47 MB ONNX model**.

![Three synthetic rings showing how an edge dent and an internal gap affect the contour and dark-pixel measurements](docs/demo.png)

The [demo](demo.py) generates these synthetic examples and runs two of the model's measurement layers. The internal gap leaves the maximum dent at 0.7 pixels but increases the dark area in the most affected sector from 0.3% to 22.0%.

## Try it without the dataset

Tested on Linux x86-64 with Python 3.14. Run the following commands from the repository root.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

The demo prints measurements. To regenerate the figure, install Matplotlib and run `python demo.py --plot`. The demo and tests require no trained weights.

## How the inspection works

Each image passes through four checks. Any one of them can flag a defect.

| Check | What it measures | Decision |
| --- | --- | --- |
| Local CNN ensemble | Each network averages its five highest spatial logits so a small defect can affect the whole image. | Mean probability above 0.35 |
| Outer contour | A robust circle fit across 720 directions gives seven features describing dents, protrusions and roughness. | ExtraTrees score above 0.35 |
| Texture | Unwrapping the ring into a strip lets eight Gabor filters measure changes in fiber orientation at two scales. | ExtraTrees score above 0.35 |
| Material coverage | The ring is divided into 24 sectors. Each sector is scored by its fraction of dark pixels. | Maximum fraction above the 99th percentile learned from good samples |

The ensemble combines ResNet-18, ResNet-34, EfficientNet-B0 and a second ResNet-18 trained with guided CutMix. An autoencoder trained on good samples locates unusually high reconstruction errors in defective images. These locations guide patch selection between samples of the same dimensions during training.

The contour and texture classifiers also account for product dimensions. When the five closest training samples in inner and outer radius agree on the size, each classifier averages the general forest's score with a size-specific forest's score. At inference time the model needs only pixels.

## Evaluation

The Rockwool dataset contains 500 images from an industrial inspection station. Each outer fold held out 100 images, including 10 defects. The CNNs used 320 images for training and 80 for checkpoint selection. The table pools one held-out prediction per image. Each row builds on the previous one.

| Configuration | Defects found | False alarms | Validation F1 | Private test F1 |
| --- | ---: | ---: | ---: | ---: |
| Three CNNs at 0.50 | 36 | 4 | 0.8000 | 0.7215 |
| Lower threshold to 0.35 | 40 | 15 | 0.7619 | 0.8187 |
| Add contour features | 44 | 15 | 0.8073 | 0.8391 |
| Add Gabor features | 45 | 16 | 0.8108 | 0.8523 |
| Add size-specific forests | 46 | 16 | 0.8214 | 0.8603 |
| Add sector coverage | 47 | 19 | 0.8103 | 0.8852 |
| Add guided CutMix CNN | **47** | **18** | **0.8174** | **0.8852** |

The contour check recovered four missed defects without adding false alarms. The sector check recovered one more defect at the cost of three false alarms. The final model achieved **94.0% recall** and **72.3% precision** on the validation folds.

The private benchmark contained 200 images with a different class balance. Repeated benchmark feedback informed model selection, and two near-duplicate pairs crossed validation folds. A fresh production batch would be needed to estimate performance on new material.

## Train and export

The original images, checkpoints and exported model are excluded from this repository. Training requires the Rockwool dataset and access to ImageNet weights on the first run. Keep the original filenames because they encode product dimensions used during training.

```text
wool_pipes_dataset/
├── good/
│   └── <original filename>.jpg
└── defect/
    └── <original filename>.jpg
```

```bash
python train.py
python export.py
python predict.py --model model.onnx sample.jpg
```

[Training](train.py) writes checkpoints and fold predictions under `results/`. Rerunning training overwrites those files. [Export](export.py) computes features from the original images, fits the forests, calibrates the sector threshold and writes `results/validation.csv` and `model.onnx`. The exported model averages scores across five folds and includes preprocessing and decision logic.

The ONNX input is a raw RGB `float32` tensor of shape `(N, 3, 256, 256)` in the range 0–255. The output is an `int64` vector of shape `(N,)`. Each label is either `0` for good or `1` for defective.

## Project background

Developed for the Advanced Image Processing course at Poznań University of Technology using images provided by Rockwool. The illustration above uses synthetic data generated entirely in this repository.
