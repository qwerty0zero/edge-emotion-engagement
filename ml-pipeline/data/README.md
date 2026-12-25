# RAF-DB Dataset Setup

Raw dataset files are ignored by git (`ml-pipeline/data/raw/` in root `.gitignore`).

## Where to Download

- Kaggle mirror (aligned face crops + CSV labels): <https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset>
- Official RAF-DB project page: <http://www.whdeng.cn/RAF/model1.html>

## Expected Directory Layout

Extract the dataset into `ml-pipeline/data/raw/raf-db/` with the following structure:

```text
ml-pipeline/data/raw/raf-db/
├── DATASET/
│   ├── train/
│   │   ├── 1/   # Surprise (1290 images)
│   │   ├── 2/   # Fear (281 images)
│   │   ├── 3/   # Disgust (717 images)
│   │   ├── 4/   # Happiness (4772 images)
│   │   ├── 5/   # Sadness (1982 images)
│   │   ├── 6/   # Anger (705 images)
│   │   └── 7/   # Neutral (2524 images)
│   └── test/
│       ├── 1/   # Surprise (329 images)
│       ├── 2/   # Fear (74 images)
│       ├── 3/   # Disgust (160 images)
│       ├── 4/   # Happiness (1185 images)
│       ├── 5/   # Sadness (478 images)
│       ├── 6/   # Anger (162 images)
│       └── 7/   # Neutral (680 images)
├── train_labels.csv   # columns: image,label (1..7)
└── test_labels.csv    # columns: image,label (1..7)
```

- Original `train` split: `12 271` aligned RGB images (`100x100`).
- Original `test` split: `3 068` aligned RGB images (`100x100`), kept strictly isolated.

## Label Mapping (`1..7` -> `0..6`)

| Raw Label | Class Index | English | Polish |
| :---: | :---: | :--- | :--- |
| 1 | 0 | Surprise | Zaskoczenie |
| 2 | 1 | Fear | Strach |
| 3 | 2 | Disgust | Wstręt |
| 4 | 3 | Happiness | Szczęście |
| 5 | 4 | Sadness | Smutek |
| 6 | 5 | Anger | Złość |
| 7 | 6 | Neutral | Neutralny |

## Run EDA

From `ml-pipeline/`:

```powershell
uv run python src/eda.py
```
