# Rail Fastener Defect Detection

Deep learning model that looks at a close-up photo of a railway joint and decides whether it needs a human inspector: **defective** (missing fastener, damaged fishplate) or **non-defective**.

- **Model:** Xception, fine-tuned with PyTorch + timm
- **Explainability:** Grad-CAM heatmaps show which part of the photo drove the decision
- **Interface:** Streamlit demo app

> 🚧 Work in progress. See [Project status](#project-status).

## Where this model fits

The project started during my internship at a railway inspection company, as part of a drone-based inspection concept. It follows a **detect-then-classify** pipeline:

1. An acoustic resonance system on the track flags the location of a possible fault.
2. A drone flies to that location, and a far-view detection model confirms the spot.
3. **This model (stage 2)** looks at the close-up photo and confirms whether the joint is defective.

Stage 2 is a yes/no decision, so it is built as an image classifier. The model is meant to flag photos for human review, so the goal is to catch almost every defect (target: **≥95% recall on defective**), accepting some false alarms.

## Data

| Split | Source | Photos | Defective | Non-defective |
|---|---|---|---|---|
| train | 2022 photos | 1,333 | 857 | 476 |
| val | 2022 photos | 263 | 168 | 95 |
| test | 2022 photos | 266 | 169 | 97 |
| external test | 2020 photos | 338 | 147 | 191 |

- **2022 photos:** [RF100-VL `defect-detection`](https://huggingface.co/datasets/gatilin/rf100-vl-datasets/tree/main/defect-detection) (MIT license). The dataset has bounding boxes; a photo is labeled defective if it has at least one *defective fishplate* or *missing fastener* box.
- **2020 photos:** phone photos from [Railway Track Fault Detection](https://www.kaggle.com/datasets/salmaneunus/railway-track-fault-detection) on Kaggle. Only the `IMG_*` field photos are used; the images collected from the internet are left out. One label was corrected (`IMG_20201114_102410`, a fishplate with a missing bolt, was marked non-defective).

**Why two datasets?** The 2022 set is split into train/val/test the standard way, which measures performance on photos like the ones the model learned from. The 2020 set is never used for training or tuning. It comes from a different year, different track sections and a different camera distance (tight close-ups instead of standing-height shots), so it measures how well the model holds up when conditions change, which is what happens in the field.

**Avoiding leakage.** Photos are taken in quick bursts, so neighbouring photos are near-duplicates. The 2022 photos are grouped into bursts (a gap of more than 20 s starts a new burst) and whole bursts are assigned to one split, with the class ratio kept equal across splits. The 14 photos that appear in both datasets are removed from the 2022 side.

### Lessons from the original internship data

The dataset I was given during the internship turned out to be built from the same 2020 Kaggle photos, and an audit showed problems that made its test score meaningless:

- Augmented copies of test photos were in the training set (data leakage).
- About 98% of the augmented images had red and blue channels swapped (an OpenCV BGR/RGB bug).
- All photos from one shooting day were defective, so a model could learn the day's lighting instead of the defect.

This rebuild keeps those photos only as an untouched external test set.

## Project status

- [x] Data preparation: resize, strip EXIF/GPS, remove duplicates, burst-aware split
- [ ] Training
- [ ] Evaluation on test and external test
- [ ] Grad-CAM
- [ ] Streamlit app

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# install torch + torchvision for your GPU: https://pytorch.org/get-started/locally/
pip install pillow scikit-learn

# download the two datasets (links above), then:
python prepare_data.py <path to defect-detection folder> <path to "Railway Track fault Detection Updated" folder>
```

`prepare_data.py` writes `data/{train,val,test,external_test}/{defective,non_defective}/` with 400×400 images.
