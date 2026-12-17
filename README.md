# Deepfake voice detection in Kazakh and Russian

**KBTU · Artificial Intelligence · SIS Endterm**  
Adilet Torebek and Galymzhan Beketay

[Download the presentation (12 slides)](./SIS_Endterm.pptx)

Can replacing one Kazakh training voice change how a bilingual classifier ranks Russian speech? We replaced 16 of 320 training clips, kept the prompts and the other 304 clips fixed, and evaluated both versions on the same 1,536 Russian clips.

## Run the demo

From this directory, use Python 3.9 or newer. No packages, downloads or GPU are needed for the default demo.

```sh
python demo.py
python demo.py XTTS
python demo.py "Fish Speech"
```

The default demo recalculates the results on slides 8–9 from two full-precision aggregate tables. The generator argument filters the second table only. The first compares all 15 pairs.

1. For each pair, subtract the absolute AUC shift under same-voice resynthesis from the absolute shift under voice substitution.
2. Average within each group. The five pairs that introduce code 5 give **0.03889**. The ten that keep it give **0.00763**. The difference is **0.03126 AUC**.
3. Check direction separately with `after - before`. On the same XTTS clips, the change is **+0.02322** against RuLS and **−0.05533** against SOVA. Changing the human reference changed the ranking comparison.

## Live classifier demo on the experiment computer

Russian audio → 16 kHz, 2 s, Opus 12 kb/s → frozen XLS-R → 2,048 features → standardized logistic regression → scores → ROC-AUC.

```sh
python demo.py --live ../runs
```

This optional mode starts at the cached XLS-R features. It applies all 600 fitted classifiers on the CPU, computes 921,600 scores and 9,600 elementary AUCs, then checks the results against both CSVs. It does not train models, run the encoder or resample confidence intervals.

It requires the original local `r16/models.csv`, `r16/weights/`, `r18/features.npy` and `r18/manifest.csv` under the supplied directory. These files, audio and individual scores are excluded from this repository. Tested with Python 3.13.7, NumPy 2.4.4, SciPy 1.17.1, scikit-learn 1.8.0, joblib 1.5.3 and threadpoolctl.

The two CSVs contain only the pair and ranking values used by the demo, extracted from the SIS submission. Findings apply to the tested voices, sources and classifiers. An AUC increase alone does not guarantee fewer missed fakes at a fixed threshold.
