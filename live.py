"""Optional live CPU inference on the original, local-only experiment files."""

from hashlib import sha256
from io import BytesIO
from itertools import combinations, product


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected file: {path.name}")
    return data


def evaluate(root):
    import csv
    import joblib
    import numpy as np
    from scipy.stats import rankdata
    from threadpoolctl import threadpool_limits

    train, test = root / "r16", root / "r18"
    print("1/3  Loading frozen XLS-R features (1,536 clips x 2,048 features)", flush=True)
    features = checked(test / "features.npy", "f531d6ee7ec719e9982df5c84e5eed9eaf007c7f42cfb7a42b52147a38526cd0")
    x = np.load(BytesIO(features), allow_pickle=False)
    manifest = checked(test / "manifest.csv", "93465bda2b0c63a3f3ae2ad367fad2ba0bb3a4d79cd9e1c3859af4988010af42")
    source = np.array([r["subset"] for r in csv.DictReader(manifest.decode("utf-8-sig").splitlines())])
    # Only load the original models whose hashes are in this pinned index.
    index = checked(train / "models.csv", "8d8364907511d5d4619c4bd6ef8710318f21c6dd7e3a80b2c38efde9ebdc2a21")
    models = list(csv.DictReader(index.decode("utf-8-sig").splitlines()))
    scores = []
    with threadpool_limits(limits=2):
        for i, row in enumerate(models, 1):
            data = checked(train / "weights" / row["name"], row["sha"])
            scaler, classifier, _ = joblib.load(BytesIO(data))
            scores.append(classifier.decision_function(scaler.transform(x)))
            if i % 100 == 0:
                print(f"2/3  Logistic regression  {i:3d}/600 models", flush=True)
    scores = np.stack(scores)
    if scores.shape != (600, 1536) or not np.isfinite(scores).all():
        raise ValueError("Invalid model scores.")
    print("3/3  Computing 9,600 ROC-AUC values from 921,600 fresh scores")

    def auc(fake, human):
        a, b = scores[:, source == fake], scores[:, source == human]
        n, m = a.shape[1], b.shape[1]
        ranks = rankdata(np.column_stack((a, b)), axis=1, method="average")
        return (ranks[:, :n].sum(axis=1) - n*(n+1)/2) / (n*m)

    families = {"XTTS": ["coquiTTS", "ruxTTS", "xtts_ru_ipa"], "Fish Speech": ["fishsTTS"]}
    humans = {"RuLS": ["RuLS"], "SOVA": ["SOVA-AB", "SOVA-D", "SOVA-YT"]}
    pairs = list(combinations(range(6), 2))
    enters = [5 in pair for pair in pairs]
    changes, ranking = [], {}
    for family, human in product(families, humans):
        cells = [auc(f, h) for f, h in product(families[family], humans[human])]
        # Each row of the model index follows assignment, pair, voice, synthesis bank.
        a = np.mean(cells, axis=0).reshape(10, 15, 2, 2)
        swap = np.abs(a[:, :, 1, :] - a[:, :, 0, :]).mean(axis=(0, 2))
        repeat = np.abs(a[:, :, :, 1] - a[:, :, :, 0]).mean(axis=(0, 2))
        changes.append(np.column_stack((swap, repeat)))
        ranking[family, human] = a[:, enters].mean(axis=(0, 1, 3))
    return dict(zip(pairs, np.mean(changes, axis=0))), ranking
