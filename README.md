# dance-motion-text

Learning a shared space for **dance movement and words**: type a description like
*"sharp, explosive, grounded"* and find the dance clips that match it, or go the
other way and describe a clip in words.

Built on 3D keypoints from the [AIST++ dataset](https://google.github.io/aistplusplus_dataset/):
1,408 sequences (5.2 hours) across 10 street and jazz dance genres.

> Work in progress. Steps 1-3 (data, skeleton graph, motion encoder) are done.

![Krump stick-figure animation](docs/krump.gif)

## Plan

1. **Data** - load AIST++ keypoints, normalise for position and body size, cut into clips. ✅
2. **Skeleton graph** - 17 joints as nodes, bones as edges. ✅
3. **Motion encoder** - a spatio-temporal graph network (ST-GCN style) that turns a clip into one vector.
   Sanity check: genre classification on unseen dancers. ✅ (see Results)
4. **Text encoder** - a frozen pretrained sentence encoder for movement descriptions.
5. **Alignment** - contrastive (CLIP-style) training so matching clips and descriptions end up close together.
6. **Demo** - type words, see the best-matching clips as animated stick figures.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py      # 834 MB, saved to data/ (not committed)
```

Before downloading, read and agree to the
[AIST Dance Video Database Terms of Use](https://aistdancedb.ongaaccel.jp/terms_of_use/).
The data is free for research use, and is downloaded rather than included in this repo.

## Usage

```bash
python scripts/explore.py                          # dataset summary + outputs/genres.png
python scripts/animate.py --genre Krump            # random Krump clip -> outputs/<name>.gif
python scripts/animate.py --name gBR_sBM_cAll_d04_mBR0_ch01 --seconds 6
python scripts/train_genre.py                      # ST-GCN genre classifier (~15-30 min on CPU)
```

## Results so far

**Genre recognition on unseen dancers.** A small ST-GCN (474k parameters) learns to tell the
10 genres apart from 2-second clips (20 fps, positions + velocities). Each genre is danced by
three people in AIST++, so one dancer per genre is held out: every test clip comes from someone
the model never saw during training.

| Model | Per 2 s clip | Per full sequence |
| --- | --- | --- |
| Chance | 10.0% | 10.0% |
| Logistic regression on joint statistics | 72.6% | - |
| ST-GCN, 15 epochs | **81.3%** | **91.9%** |

![Genre confusion matrix](docs/genre_confusion.png)

The mistakes make sense to a dancer: Pop is most often confused with LA-style Hip-hop, Middle
Hip-hop with LA-style Hip-hop, and Ballet Jazz with Street Jazz. Training accuracy reaches 98%
against 81% on test, so the model still overfits to the 20 training dancers; more
augmentation or more dancers would help.

## Data notes

- Each sequence is `(frames, 17, 3)`: 17 COCO joints, centimetres, y axis up, 60 fps.
- Sequence names encode metadata, e.g. `gKR_sFM_cAll_d29_mKR5_ch14` =
  genre Krump (`gKR`), advanced/freestyle (`sFM`), dancer 29, music `mKR5`, choreography 14.
- 10 genres, ~141 sequences each: Break, Pop, Lock, Middle Hip-hop, LA-style Hip-hop,
  House, Waack, Krump, Street Jazz, Ballet Jazz.
- 1,199 basic and 209 advanced (freestyle) dances, by 30 dancers.

## Acknowledgements

This project uses the AIST Dance Video Database (https://aistdancedb.ongaaccel.jp) and the
AIST++ annotations:

- S. Tsuchida, S. Fukayama, M. Hamasaki and M. Goto. *AIST Dance Video Database: Multi-genre,
  Multi-dancer, and Multi-camera Database for Dance Information Processing.* ISMIR 2019.
- R. Li, S. Yang, D. A. Ross and A. Kanazawa. *AI Choreographer: Music Conditioned 3D Dance
  Generation with AIST++.* ICCV 2021.
