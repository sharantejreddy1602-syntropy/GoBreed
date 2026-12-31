# GoBreed research

[Back to the web app](../README.md) · [Detector notebook](detector.ipynb) · [Experiment source](Blackwell/Experiments/) · [Split counts](../Working%20Split/breed_counts.csv)

## Two model pipelines

The [YOLOv8n notebook](detector.ipynb) documents how the four-class detector was trained on Kaggle. Its class order is Banni, Kankrej, Jaffrabadi and Gir. It uses bounding boxes, a separate 80/20 split and 75 epochs at 640 pixels. The web app loads [the resulting weights](../Backend/app/best.pt) directly.

The newer study asks whether a model can classify **Bargur, Gir, Hallikar, Ongole and Tharparkar** on held-out groups. A frozen DINOv2 Large with Registers encoder supplies image features to a five-class linear classifier. Later runs explore whole-animal masking, cropping and partial fine-tuning.

## Validation findings

Experiment 23.c achieved the highest macro F1 among the completed runs below. It identified **33 of 39 Ongole photos**, up from 22 for Experiment 22. The trade-off was 28 false Ongole predictions, up from nine. Of those 28 mistakes, 23 came from the same Gir group.

| Experiment | Input or training change | Accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| [21](Blackwell/Experiments/dinov2_reg_large_4164/experiment21.json) | Full image, frozen encoder | 93.55% | 83.71% |
| [22](Blackwell/Experiments/experiment22/experiment22.json) | Online augmentation | **94.71%** | 89.27% |
| [23.a](Blackwell/Experiments/experiment23/experiment23a.json) | Inverse frequency raised to 0.5 | 93.06% | 87.08% |
| [23.b](Blackwell/Experiments/experiment23/experiment23b.json) | Full inverse frequency | 93.22% | 90.25% |
| [23.c](Blackwell/Experiments/experiment23/experiment23c.json) | Inverse frequency raised to 0.75 | 94.05% | **90.90%** |
| [24.a](Blackwell/Experiments/experiment24/) | Masked full frame | 91.57% | 85.07% |
| [24.b](Blackwell/Experiments/experiment24/) | Mixed training views | 92.73% | 88.40% |
| [25](Blackwell/Experiments/experiment25/) | Masked crop with 10% margin | 88.76% | 82.98% |

Each run used seed 42 and the same 605 validation photos. Macro F1 gives every breed equal weight. Accuracy counts each photo equally. All 39 Ongole validation photos came from Ashwin v3, which limits conclusions about other sources. The [Experiment 26 pilot](Blackwell/Experiments/experiment26/screen26.json) selected a backbone learning rate of 0.00001. Full training and final test evaluation remain pending.

## Data and split integrity

The working set combines [Mendeley V1](https://doi.org/10.17632/xc3j9v382w.1) and Ashwin v3. The grouping process keeps linked views together. Animal identities and breed labels are provisional.

| Partition | Photos | Groups | Use |
| --- | ---: | ---: | --- |
| Training | 2,928 | 265 | Fit parameters and apply augmentation |
| Validation | 605 | 69 | Compare methods and select checkpoints |
| Test | 631 | 59 | Reserved for final evaluation |
| **Total** | **4,164** | **393** | |

Use the [working manifest](../Working%20Split/manifest.csv) for new comparisons. The [historical manifest](../Dataset%20Split/manifest.csv) supports the split audit. The revision followed a label review that excluded 61 views of Ongole 2 and reassigned other groups. The old and new scores are unsuitable for direct comparison.

The repository includes split metadata and the [orientation table](working/orientation.csv). Source photos, private annotations, individual predictions, training logs, GPU caches and research checkpoints stay outside Git.

### Inspect the inputs

With the web app dependencies installed, run this from the repository root to inspect the split without reading images.

```sh
python -m unittest discover -s tests -p test_split.py -v
```

If you have the authorized photos, place each file at its manifest `relative_path` under `Working Split/`. Run `python Training/working/verify_split.py` to check the assignments and file hashes. The [loader](working/input_pipeline.py) applies orientation corrections, preserves aspect ratio and pads each image to 224 × 224 pixels.

```python
from Training.working.input_pipeline import make_loader

images, labels = next(iter(make_loader("train", batch_size=8)))
print(images.shape, labels.shape)
```

### Follow an experiment

- [Experiment 22](Blackwell/Experiments/experiment22/augmentation_parameters.py) samples flips, rotation, brightness, contrast, zoom and translation during training.
- [Experiment 23.c](Blackwell/Experiments/experiment23/train_23c.py) derives class weights from training counts. Validation scoring stays unweighted.
- [Segmentation](Blackwell/Experiments/rfseg250/) explores whole-animal masks. The [CVAT schema](segmentation/cvat-labels.json) also defines face, horn and ear labels.
- [Experiment 26](Blackwell/Experiments/experiment26/partial26.py) updates the last two encoder blocks, final layer normalization and classifier.

The [GPU environment](Blackwell/Environment/requirements.in) and [lock file](Blackwell/Environment/requirements.lock) describe the original Linux and CUDA baseline. The workstation scripts preserve their original path and input checks. Full reruns require that layout, the pinned pretrained models, additional segmentation dependencies and prior run artifacts. The web app and tests run independently of that setup.
