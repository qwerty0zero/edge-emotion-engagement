# Dataset Setup (RAF-DB + AffectNet HQ)

Raw dataset files are ignored by git (`ml-pipeline/data/raw/` in root `.gitignore`).

## 1. RAF-DB

- Kaggle mirror (aligned face crops + CSV labels): <https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset>
- Official RAF-DB project page: <http://www.whdeng.cn/RAF/model1.html>

```text
ml-pipeline/data/raw/raf-db/
├── DATASET/
│   ├── train/{1..7}/   # 12 271 aligned RGB images (100x100)
│   └── test/{1..7}/    #  3 068 aligned RGB images (100x100)
├── train_labels.csv    # columns: image,label (1..7)
└── test_labels.csv     # columns: image,label (1..7)
```

For the 5-class pipeline we keep `1` (Surprise), `4` (Happiness), `5` (Sadness), `6` (Anger), `7` (Neutral) and drop rare/noisy `2` (Fear) and `3` (Disgust):
- Filtered `train` pool: `11 273` images (split 85/15 stratified into `train`/`val` with `seed = 42`).
- Filtered `test` split: `2 834` images (kept strictly isolated).

## 2. AffectNet HQ (YOLO Format)

- Source: AffectNet HQ (8-class YOLO format, pre-cropped `96x96` RGB aligned faces).

```text
ml-pipeline/data/raw/affectnet-hq/
├── data.yaml           # nc: 8, names: [Anger, Contempt, Disgust, Fear, Happy, Neutral, Sad, Surprise]
├── train/
│   ├── images/         # 17 101 images (.png / .jpg)
│   └── labels/         # 17 101 YOLO .txt files (1 line per file, full-frame bbox)
├── valid/
│   ├── images/         #  5 406 images (.png / .jpg)
│   └── labels/         #  5 406 YOLO .txt files
└── test/
    ├── images/         #  2 755 images (.png / .jpg)
    └── labels/         #  2 755 YOLO .txt files
```

For the 5-class pipeline we keep `0` (Anger), `4` (Happy), `5` (Neutral), `6` (Sad), `7` (Surprise) and drop `1` (Contempt), `2` (Disgust), `3` (Fear):
- Filtered `train` pool: `10 842` images.
- Filtered `valid` pool: `3 494` images.
- Filtered `test` split: `1 778` images.

**Note on duplicate filenames:** AffectNet HQ contains identical stems across splits (e.g., `ffhq_1002.png` in both `valid` and `test` with different labels). Records are uniquely identified by their resolved full path, never by bare filename.

## Unified 5-Class Mapping (`0..4`)

| Class Index | English | Polish | RAF-DB Raw | AffectNet HQ YOLO |
| :---: | :--- | :--- | :---: | :---: |
| 0 | Surprise | Zaskoczenie | 1 | 7 |
| 1 | Happiness | Szczęście | 4 | 4 |
| 2 | Sadness | Smutek | 5 | 6 |
| 3 | Anger | Złość | 6 | 0 |
| 4 | Neutral | Neutralny | 7 | 5 |

## Deduplication & Leakage Prevention

Before constructing the final combined splits, exact **SHA-256** and near-duplicate **64-bit dHash** (Hamming distance `<= 4`) checks run in strict priority order:

1. **RAF-DB test** (5 classes) is kept intact as the primary isolated benchmark.
2. **AffectNet HQ test** (5 classes) is deduplicated against RAF-DB test and internally.
3. **Combined val** (`RAF-DB val 15%` + `AffectNet HQ valid`) is deduplicated against all `test` images and internally.
4. **Combined train** (`RAF-DB train 85%` + `AffectNet HQ train`) is deduplicated against all `test` + `val` images and internally.

Final evaluation reports metrics separately on **RAF-DB test**, **AffectNet HQ test**, and **Combined test**.

## Run EDA & Leakage Audit

From `ml-pipeline/`:

```powershell
uv run python src/eda.py
```
