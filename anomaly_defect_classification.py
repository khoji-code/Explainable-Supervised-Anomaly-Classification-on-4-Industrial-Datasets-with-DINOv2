import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn", "scipy", "shap",
                "seaborn", "tabulate", "kaggle"], check=False)

import os, gc, json, time, glob, shutil, hashlib, tarfile, traceback, warnings, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import seaborn as sns
from scipy.ndimage import label as ndi_label, gaussian_filter
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import (roc_auc_score, roc_curve, average_precision_score,
                             matthews_corrcoef, confusion_matrix, precision_recall_curve)
from sklearn.manifold import TSNE

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42

QUICK_TEST = False
USE_DRIVE = True

DATA_DIR = "./industrial_datasets"
WORK_DIR = "./revision_work"
if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        WORK_DIR = "/content/drive/MyDrive/anomaly_revision"
    except Exception as e:
        pass
if QUICK_TEST:
    WORK_DIR += "_quicktest"
OUT = os.path.join(WORK_DIR, "output")
CACHE = os.path.join(WORK_DIR, "cache")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")
for d in (OUT, CACHE, TAB, FIG, DATA_DIR):
    os.makedirs(d, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"
IMG, RESIZE = 336, 384
PRIMARY_BACKBONE = "dinov2_vitl14"
PRIMARY_PREP = "resize"
PRIMARY_FEAT = "cls"
N_FOLDS, INNER_FOLDS = 5, 4
SEEDS = [42, 1, 2, 3, 4]
SHOTS = [1, 5, 10, 20]
BOOT = 1000
XAI_PER_CATEGORY = 30
XAI_STEPS = 20
XAI_BATCH = 48
RUN_FINETUNE_BASELINE = True
if QUICK_TEST:
    SEEDS, SHOTS, BOOT, XAI_PER_CATEGORY, XAI_STEPS = [42], [5], 50, 2, 5

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
GOOD_NAMES = ("good", "ok", "normal")

DATASETS = {
    "mvtec_ad": dict(name="MVTec AD", root="MVTec_AD", kaggle="ipythonx/mvtec-ad", n_cat=15, n_paper=5354),
    "mvtec_loco": dict(name="MVTec LOCO AD", root="MVTec_LOCO_AD", n_cat=5, n_paper=3346,
                       url="https://mvtec-datasets.com/datasets/mvtec_loco_anomaly_detection/"
                           "mvtec_loco_anomaly_detection.tar.xz"),
    "mpdd": dict(name="MPDD", root="MPDD", kaggle="lephonghao/metal-parts-defect-detection-dataset-mpdd",
                 n_cat=6, n_paper=1346),
    "btad": dict(name="BTAD", root="BTAD", kaggle="thtuan/btad-beantech-anomaly-detection", n_cat=3, n_paper=2540),
}

LOG = open(os.path.join(OUT, "run_log.txt"), "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    LOG.write(s + "\n")
    LOG.flush()


def save_table(df, name):
    df.to_csv(os.path.join(TAB, name + ".csv"), index=False)
    try:
        with open(os.path.join(TAB, name + ".md"), "w") as f:
            f.write(df.to_markdown(index=False))
    except ImportError:
        pass
    log(f"  table {name}: {len(df)} rows")
    return df


def savefig(fig, name):
    for ext in ("svg", "pdf", "png"):
        try:
            fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
        except Exception as ex:
            log(f"  WARNING: {name}.{ext} not written ({ex})")
    plt.close(fig)
    log(f"  figure {name}")


def category_dirs(root):
    found = {}
    for dp, dn, _ in os.walk(root):
        if "train" in dn and "test" in dn:
            sub = [d.lower() for d in os.listdir(os.path.join(dp, "train"))]
            if any(s in GOOD_NAMES for s in sub):
                found.setdefault(os.path.basename(dp), dp)
    return [found[k] for k in sorted(found)]


def ensure_kaggle():
    p = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.exists(p) or os.environ.get("KAGGLE_KEY"):
        return
    from google.colab import files
    files.upload()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    shutil.copy("kaggle.json", p)
    os.chmod(p, 0o600)


def download(key):
    cfg = DATASETS[key]
    root = os.path.join(DATA_DIR, cfg["root"])
    if len(category_dirs(root)) >= cfg["n_cat"]:
        return root
    os.makedirs(root, exist_ok=True)
    log(f"Downloading {cfg['name']} ...")
    if "kaggle" in cfg:
        ensure_kaggle()
        subprocess.run(["kaggle", "datasets", "download", "-d", cfg["kaggle"], "-p", root, "--unzip"], check=True)
    else:
        arc = os.path.join(root, "loco.tar.xz")
        subprocess.run(["wget", "-q", "-O", arc, cfg["url"]], check=True)
        with tarfile.open(arc) as t:
            t.extractall(root)
        os.remove(arc)
    if not category_dirs(root):
        raise RuntimeError(f"{cfg['name']}: no train/good + test folders under {root}")
    return root


def list_images(d):
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(IMG_EXTS)]


def find_masks(cat_dir, defect, img_path):
    stem = os.path.splitext(os.path.basename(img_path))[0]
    base = os.path.join(cat_dir, "ground_truth", defect)
    if os.path.isdir(os.path.join(base, stem)):
        return list_images(os.path.join(base, stem))
    for cand in (stem + "_mask", stem):
        for ext in IMG_EXTS:
            p = os.path.join(base, cand + ext)
            if os.path.exists(p):
                return [p]
    return []


def build_index():
    rows = []
    for key, cfg in DATASETS.items():
        root = download(key)
        cats = category_dirs(root)
        if QUICK_TEST:
            cats = cats[:2]
        for cd in cats:
            cat = os.path.basename(cd)
            for split in ("train", "test", "validation"):
                sd = os.path.join(cd, split)
                if not os.path.isdir(sd):
                    continue
                for dt in sorted(os.listdir(sd)):
                    d = os.path.join(sd, dt)
                    if not os.path.isdir(d):
                        continue
                    good = dt.lower() in GOOD_NAMES
                    for p in list_images(d):
                        masks = [] if good else find_masks(cd, dt, p)
                        rows.append(dict(dataset=key, category=cat, split=split,
                                         defect="good" if good else dt, y=int(not good),
                                         path=p, masks="|".join(masks)))
    df = pd.DataFrame(rows)
    n_val = int((df.split == "validation").sum())
    log(f"Official validation images found and NOT used: {n_val}")
    df = df[df.split != "validation"].reset_index(drop=True)
    for key, cfg in DATASETS.items():
        s = df[df.dataset == key]
        log(f"{cfg['name']}: {s.category.nunique()} categories, {len(s)} train+test images "
            f"(manuscript: {cfg['n_paper']})")
        if not QUICK_TEST and s.category.nunique() != cfg["n_cat"]:
            raise RuntimeError(f"{cfg['name']}: expected {cfg['n_cat']} categories")
    ov = df.groupby(["dataset", "category", "split", "defect"]).size().reset_index(name="n")
    save_table(ov, "T01_dataset_overview")
    d = df[df.y == 1]
    save_table(d.assign(has_mask=d.masks != "").groupby("dataset").has_mask.agg(["sum", "count"]).reset_index()
               .rename(columns={"sum": "defect_images_with_mask", "count": "defect_images"}), "T01b_mask_coverage")
    return df


def image_signature(path):
    with open(path, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    g = Image.open(path).convert("L")
    h = np.asarray(g.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    bits = (h[:, 1:] > h[:, :-1]).ravel()
    small = np.asarray(g.resize((128, 128), Image.BILINEAR), dtype=np.float32)
    return md5, bits, small


def find_duplicates(df):
    cache = os.path.join(CACHE, "groups.csv")
    if os.path.exists(cache):
        g = pd.read_csv(cache)
        if len(g) == len(df) and (g.path.values == df.path.values).all():
            return g.group.values
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    for (ds, cat), s in df.groupby(["dataset", "category"]):
        idx = s.index.values
        sig = [image_signature(p) for p in s.path]
        bits = np.stack([x[1] for x in sig]).astype(np.float32)
        ham = bits @ (1 - bits).T + (1 - bits) @ bits.T
        md5 = np.array([x[0] for x in sig])
        cand = np.argwhere(np.triu((ham <= 6) | (md5[:, None] == md5[None, :]), 1))
        for a, b in cand:
            exact = md5[a] == md5[b]
            mae = float(np.abs(sig[a][2] - sig[b][2]).mean())
            if exact or mae < 1.5:
                i, j = idx[a], idx[b]
                parent[find(i)] = find(j)
                pairs.append(dict(dataset=ds, category=cat, a=df.path[i], b=df.path[j], exact=bool(exact),
                                  grey_mae=round(mae, 3), a_split=df.split[i], b_split=df.split[j]))
    groups = np.array([find(i) for i in range(len(df))])
    pd.DataFrame(pairs, columns=["dataset", "category", "a", "b", "exact", "grey_mae", "a_split", "b_split"]) \
        .to_csv(os.path.join(TAB, "T02_duplicate_pairs.csv"), index=False)
    rows = []
    for (ds, cat), s in df.groupby(["dataset", "category"]):
        sizes = pd.Series(groups[s.index]).value_counts()
        p = [x for x in pairs if x["dataset"] == ds and x["category"] == cat]
        rows.append(dict(dataset=ds, category=cat, images=len(s), exact_pairs=sum(x["exact"] for x in p),
                         near_pairs=sum(not x["exact"] for x in p),
                         train_test_pairs=sum(x["a_split"] != x["b_split"] for x in p),
                         groups=len(sizes), largest_group=int(sizes.max())))
    save_table(pd.DataFrame(rows), "T02b_duplicate_summary")
    pd.DataFrame(dict(path=df.path, group=groups)).to_csv(cache, index=False)
    return groups


def crop_audit(df):
    rows = []
    for r in df[(df.y == 1) & (df.masks != "")].itertuples():
        m = None
        for p in r.masks.split("|"):
            a = np.asarray(Image.open(p).convert("L")) > 0
            m = a if m is None else (m | a)
        total = int(m.sum())
        if total == 0:
            continue
        pil = Image.fromarray(m.astype(np.uint8) * 255)
        kept = np.asarray(TF.center_crop(TF.resize(pil, RESIZE, InterpolationMode.NEAREST), IMG)) > 0
        full = np.asarray(TF.resize(pil, RESIZE, InterpolationMode.NEAREST)) > 0
        lost = 1 - kept.sum() / max(full.sum(), 1)
        rows.append(dict(dataset=r.dataset, category=r.category, defect=r.defect, path=r.path,
                         lost_fraction=float(np.clip(lost, 0, 1))))
    a = pd.DataFrame(rows)
    a.to_csv(os.path.join(TAB, "T03_crop_audit_per_image.csv"), index=False)
    s = a.groupby(["dataset", "category"]).lost_fraction.agg(
        images="count", lose_any=lambda x: int((x > 0.001).sum()),
        lose_over_half=lambda x: int((x > 0.5).sum()), lose_all=lambda x: int((x > 0.999).sum()),
        mean_lost="mean").reset_index()
    save_table(s, "T03b_crop_audit_summary")


def preprocess(img, prep, size=IMG):
    if prep == "crop":
        img = TF.center_crop(TF.resize(img, int(round(size * RESIZE / IMG)), InterpolationMode.BICUBIC,
                                       antialias=True), size)
    else:
        img = TF.resize(img, [size, size], InterpolationMode.BICUBIC, antialias=True)
    return TF.normalize(TF.to_tensor(img), MEAN, STD)


class Images(Dataset):
    def __init__(self, paths, prep, size):
        self.paths, self.prep, self.size = list(paths), prep, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return preprocess(Image.open(self.paths[i]).convert("RGB"), self.prep, self.size)


def loader(paths, prep, size=IMG, bs=32):
    return DataLoader(Images(paths, prep, size), batch_size=bs, num_workers=2, pin_memory=AMP)


_MODELS = {}


def get_model(name):
    if name in _MODELS:
        return _MODELS[name]
    if name.startswith("dinov2"):
        m = torch.hub.load("facebookresearch/dinov2", name)
    elif name == "wide_resnet50_2":
        m = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V1")
    elif name == "resnet18":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    elif name == "vit_b_16_in1k":
        m = torchvision.models.vit_b_16(weights="IMAGENET1K_V1")
    m = m.to(DEVICE).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    _MODELS[name] = m
    return m


def free_models():
    _MODELS.clear()
    gc.collect()
    torch.cuda.empty_cache()


def forward_features(name, x):
    m = get_model(name)
    with torch.no_grad(), torch.autocast("cuda", enabled=AMP):
        if name.startswith("dinov2"):
            patch, cls = m.get_intermediate_layers(x, n=1, return_class_token=True)[0]
            patch, cls = patch.float(), cls.float()
            out = dict(cls=cls, patch_mean=patch.mean(1), patch_max=patch.amax(1))
            out["cls_patch_mean"] = torch.cat([cls, patch.mean(1)], 1)
        elif name == "vit_b_16_in1k":
            x = F.interpolate(x, size=224, mode="bicubic", align_corners=False, antialias=True)
            t = m._process_input(x)
            t = torch.cat([m.class_token.expand(len(t), -1, -1), t], 1)
            out = dict(cls=m.encoder(t)[:, 0].float())
        else:
            h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
            h = m.layer4(m.layer3(m.layer2(m.layer1(h))))
            out = dict(cls=h.float().mean((2, 3)))
    return {k: v.cpu().numpy() for k, v in out.items()}


def features(df, name, prep):
    tag = hashlib.md5("|".join(df.path).encode()).hexdigest()[:8]
    f = os.path.join(CACHE, f"feat_{name}_{prep}_{tag}.npz")
    if os.path.exists(f):
        return dict(np.load(f))
    log(f"Extracting features: {name} / {prep}")
    acc = {}
    for x in loader(df.path, prep):
        for k, v in forward_features(name, x.to(DEVICE)).items():
            acc.setdefault(k, []).append(v)
    out = {k: np.concatenate(v).astype(np.float32) for k, v in acc.items()}
    np.savez(f + ".tmp.npz", **out)
    os.replace(f + ".tmp.npz", f)
    return out


class DeviationHead:

    def __init__(self, epochs=40, seed=0):
        self.epochs, self.seed = epochs, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        rng = np.random.RandomState(self.seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32, device=DEVICE)
        self.net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Linear(128, 1)).to(DEVICE)
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-4, weight_decay=1e-2)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        ref = torch.randn(5000, device=DEVICE)
        for _ in range(self.epochs):
            for _ in range(10):
                idx = np.r_[rng.choice(neg, 32), rng.choice(pos, 32)]
                t = torch.tensor(np.r_[np.zeros(32), np.ones(32)], dtype=torch.float32, device=DEVICE)
                dev = (self.net(Xt[idx]).squeeze(1) - ref.mean()) / ref.std()
                loss = ((1 - t) * dev.abs() + t * F.relu(5 - dev)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def decision_function(self, X):
        with torch.no_grad():
            Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32, device=DEVICE)
            return self.net(Xt).squeeze(1).cpu().numpy()


def make_clf(name):
    lr = LogisticRegression(max_iter=3000, class_weight="balanced")
    return {
        "logreg_balanced": lambda: lr,
        "logreg_unweighted": lambda: LogisticRegression(max_iter=3000),
        "logreg_tunedC": lambda: GridSearchCV(lr, {"C": [0.01, 0.1, 1, 10]}, scoring="roc_auc",
                                              cv=StratifiedKFold(3, shuffle=True, random_state=0)),
        "linear_svm": lambda: make_pipeline(StandardScaler(), LinearSVC(C=0.01, class_weight="balanced",
                                                                        max_iter=10000)),
        "rbf_svm": lambda: make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
        "knn5": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "random_forest": lambda: RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=0),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier((256,), max_iter=300, random_state=0)),
        "deviation_head": lambda: DeviationHead(),
    }[name]()


def scores(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


def group_folds(strata, groups, n, seed):
    k = min(n, len(np.unique(groups)))
    if len(np.unique(groups)) == len(groups):
        sp = StratifiedKFold(k, shuffle=True, random_state=seed).split(strata, strata)
    else:
        sp = StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(strata, strata, groups)
    return list(sp)


def youden(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    j = tpr - fpr
    j[~np.isfinite(thr)] = -np.inf
    return float(thr[np.argmax(j)])


def inner_threshold(name, X, y, groups, seed):
    k = min(INNER_FOLDS, int(y.sum()), int((1 - y).sum()))
    if k < 2:
        return np.nan
    oof = np.full(len(y), np.nan)
    for tr, te in group_folds(y, groups, k, seed):
        if len(np.unique(y[tr])) < 2:
            return np.nan
        oof[te] = scores(make_clf(name).fit(X[tr], y[tr]), X[te])
    return youden(y, oof)


def threshold_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    div = lambda a, b: a / b if b else np.nan
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return dict(accuracy=(tp + tn) / len(y), precision=prec, recall=rec, specificity=div(tn, tn + fp),
                balanced_accuracy=np.nanmean([rec, div(tn, tn + fp)]),
                f1=div(2 * tp, 2 * tp + fp + fn), mcc=matthews_corrcoef(y, pred),
                TP=tp, FP=fp, TN=tn, FN=fn)


def auc(y, s):
    return 100 * roc_auc_score(y, s) if len(np.unique(y)) > 1 else np.nan


def run_cv(X, meta, clf_name, seed, with_threshold=True):
    y = meta.y.values
    te_all = np.where(meta.split.values == "test")[0]
    tr_off = np.where(meta.split.values == "train")[0]
    strata = (meta.category + "|" + meta.defect).values[te_all]
    groups = meta.group.values
    s = np.full(len(meta), np.nan)
    pred = np.full(len(meta), np.nan)
    fold = np.full(len(meta), -1)
    models = []
    for f, (a, b) in enumerate(group_folds(strata, groups[te_all], N_FOLDS, seed)):
        te = te_all[b]
        tr = np.r_[tr_off, te_all[a]]
        tr = tr[~np.isin(groups[tr], groups[te])]
        clf = make_clf(clf_name).fit(X[tr], y[tr])
        s[te] = scores(clf, X[te])
        fold[te] = f
        if with_threshold:
            t = inner_threshold(clf_name, X[tr], y[tr], groups[tr], seed)
            if np.isfinite(t):
                pred[te] = (s[te] >= t).astype(int)
        models.append(clf)
    return dict(idx=te_all, score=s[te_all], pred=pred[te_all], fold=fold[te_all], models=models)


def summarise_cv(meta, r):
    m = meta.iloc[r["idx"]]
    y = m.y.values
    fa = [auc(y[r["fold"] == f], r["score"][r["fold"] == f]) for f in np.unique(r["fold"])]
    row = dict(auroc=auc(y, r["score"]), auprc=average_precision_score(y, r["score"]),
               fold_auroc_mean=np.nanmean(fa), fold_auroc_std=np.nanstd(fa),
               n_test=len(y), n_defect=int(y.sum()))
    ok = np.isfinite(r["pred"])
    if ok.all():
        row.update(threshold_metrics(y, r["pred"].astype(int)))
    return row


def categories(df):
    for (ds, cat), s in df.groupby(["dataset", "category"], sort=True):
        yield ds, cat, s.index.values


def done(name):
    p = os.path.join(TAB, name + ".csv")
    return os.path.exists(p)


def exp_main_cv(df, X):
    if done("T04_cv_per_category"):
        return
    rows, preds = [], []
    for ds, cat, ix in categories(df):
        meta = df.loc[ix].reset_index(drop=True)
        for seed in SEEDS:
            r = run_cv(X[ix], meta, "logreg_balanced", seed)
            rows.append(dict(dataset=ds, category=cat, seed=seed, **summarise_cv(meta, r)))
            m = meta.iloc[r["idx"]]
            preds.append(m[["dataset", "category", "defect", "y", "path"]].assign(
                seed=seed, fold=r["fold"], score=r["score"], pred=r["pred"]))
        log(f"  CV {ds}/{cat}: AUROC {np.mean([x['auroc'] for x in rows[-len(SEEDS):]]):.2f}")
    allp = pd.concat(preds)
    allp.to_csv(os.path.join(TAB, "T04b_cv_predictions.csv"), index=False)
    comp = allp[allp.seed == SEEDS[0]].groupby(["dataset", "category", "fold", "defect"]).size()
    save_table(comp.reset_index(name="n"), "T04c_fold_composition")
    rng = np.random.RandomState(0)
    ci = []
    for (ds, cat), s in allp[allp.seed == SEEDS[0]].groupby(["dataset", "category"]):
        y, p = s.y.values, s.score.values
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        b = [auc(y[i], p[i]) for i in (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
                                       for _ in range(BOOT))]
        ci.append(dict(dataset=ds, category=cat, ci_low=np.percentile(b, 2.5), ci_high=np.percentile(b, 97.5)))
    save_table(pd.DataFrame(ci), "T04d_bootstrap_ci")
    res = pd.DataFrame(rows)
    save_table(res.groupby(["dataset", "category"]).mean(numeric_only=True).drop(columns="seed").reset_index(),
               "T04_cv_per_category")
    per_seed = res.groupby(["dataset", "seed"]).mean(numeric_only=True)
    save_table(per_seed.groupby("dataset").agg(["mean", "std"]).pipe(
        lambda t: t.set_axis(["_".join(c) for c in t.columns], axis=1)).reset_index(), "T05_cv_per_dataset")
    old = []
    for ds, cat, ix in categories(df):
        y, x = df.y.values[ix], X_ORIG[ix]
        s = np.zeros(len(y))
        for tr, te in StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(x, y):
            s[te] = scores(make_clf("logreg_balanced").fit(x[tr], y[tr]), x[te])
        old.append(dict(dataset=ds, category=cat, auroc_original_pooled_crop=auc(y, s)))
    save_table(pd.DataFrame(old), "T05b_original_protocol_for_reference")


def pick_shots(meta, k, seed):
    rng = np.random.RandomState(seed)
    pools = {d: list(rng.permutation(s.index.values))
             for d, s in meta[(meta.split == "test") & (meta.y == 1)].groupby("defect")}
    order = list(rng.permutation(sorted(pools)))
    chosen = []
    while len(chosen) < k and any(pools.values()):
        for d in order:
            if pools[d] and len(chosen) < k:
                chosen.append(pools[d].pop())
    return np.array(chosen)


def exp_few_shot(df, feats):
    if done("T06_few_shot_per_category"):
        return
    rows = []
    for ds, cat, ix in categories(df):
        meta = df.loc[ix].reset_index(drop=True)
        y, g = meta.y.values, meta.group.values
        for k in SHOTS:
            if y[meta.split == "test"].sum() < k + 5:
                log(f"  few-shot k={k} skipped for {ds}/{cat}: too few defects")
                continue
            for seed in SEEDS:
                sh = pick_shots(meta, k, seed)
                tr = np.r_[np.where(meta.split == "train")[0], sh]
                te = np.where(meta.split == "test")[0]
                te = te[~np.isin(g[te], g[tr])]
                for clf_name in ("logreg_balanced", "deviation_head"):
                    X = feats[PRIMARY_FEAT][ix]
                    clf = make_clf(clf_name).fit(X[tr], y[tr])
                    s = scores(clf, X[te])
                    row = dict(dataset=ds, category=cat, k=k, seed=seed, method=clf_name, auroc=auc(y[te], s),
                               auprc=average_precision_score(y[te], s))
                    if clf_name == "logreg_balanced":
                        t = inner_threshold(clf_name, X[tr], y[tr], g[tr], seed)
                        if np.isfinite(t):
                            row.update(threshold_metrics(y[te], (s >= t).astype(int)))
                    rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(TAB, "T06b_few_shot_all_runs.csv"), index=False)
    c = r.groupby(["dataset", "category", "method", "k"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    save_table(c, "T06_few_shot_per_category")
    d = c.groupby(["dataset", "method", "k"]).agg(auroc=("auroc", "mean"), auprc=("auprc", "mean"),
                                                  categories=("category", "count")).reset_index()
    save_table(d, "T06c_few_shot_per_dataset")


def exp_unseen_type(df, X):
    if done("T07_unseen_defect_type"):
        return
    rows = []
    for ds, cat, ix in categories(df):
        meta = df.loc[ix].reset_index(drop=True)
        x, y, g = X[ix], meta.y.values, meta.group.values
        types = sorted(meta[meta.y == 1].defect.unique())
        if len(types) < 2:
            rows.append(dict(dataset=ds, category=cat, held_out="(only one defect type: not testable)"))
            continue
        good_te = np.where((meta.split == "test") & (meta.y == 0))[0]
        base = np.where(meta.split == "train")[0]
        folds = group_folds(np.zeros(len(good_te), int), g[good_te], N_FOLDS, 42)
        for t in types:
            held = np.where(meta.defect == t)[0]
            seen = np.where((meta.y == 1) & (meta.defect != t))[0]
            res = {"unseen": [], "seen": []}
            for a, b in folds:
                for mode in res:
                    if mode == "unseen":
                        pos_tr, pos_te = seen, held
                    else:
                        perm = np.random.RandomState(len(b)).permutation(held)
                        pos_tr, pos_te = np.r_[seen, perm[: len(perm) // 2]], perm[len(perm) // 2:]
                    tr = np.r_[base, good_te[a], pos_tr].astype(int)
                    te = np.r_[good_te[b], pos_te].astype(int)
                    tr = tr[~np.isin(g[tr], g[te])]
                    clf = make_clf("logreg_balanced").fit(x[tr], y[tr])
                    res[mode].append(auc(y[te], scores(clf, x[te])))
            rows.append(dict(dataset=ds, category=cat, held_out=t, n=len(held),
                             auroc_unseen=np.nanmean(res["unseen"]), auroc_seen=np.nanmean(res["seen"])))
    save_table(pd.DataFrame(rows), "T07_unseen_defect_type")


def exp_scope(df, X):
    if done("T08_classifier_scope"):
        return
    rows, summary = [], []
    for ds, s in df.groupby("dataset"):
        ix = s.index.values
        meta = s.reset_index(drop=True)
        r = run_cv(X[ix], meta, "logreg_balanced", 42)
        m = meta.iloc[r["idx"]].assign(score=r["score"], pred=r["pred"])
        for cat, c in m.groupby("category"):
            rows.append(dict(dataset=ds, category=cat, scope="one_per_dataset", auroc=auc(c.y, c.score),
                             **threshold_metrics(c.y, c.pred.astype(int))))
        summary.append(dict(dataset=ds, scope="one_per_dataset", classifiers_per_fold=1,
                            pooled_auroc=auc(m.y, m.score), **threshold_metrics(m.y, m.pred.astype(int))))
        if meta.category.nunique() > 1:
            for cat in sorted(meta.category.unique()):
                tr = np.where(meta.category != cat)[0]
                te = np.where((meta.category == cat) & (meta.split == "test"))[0]
                clf = make_clf("logreg_balanced").fit(X[ix][tr], meta.y.values[tr])
                rows.append(dict(dataset=ds, category=cat, scope="unseen_category",
                                 auroc=auc(meta.y.values[te], scores(clf, X[ix][te]))))
    save_table(pd.DataFrame(rows), "T08_classifier_scope")
    pc = pd.read_csv(os.path.join(TAB, "T04b_cv_predictions.csv"))
    for ds, c in pc[pc.seed == 42].groupby("dataset"):
        summary.append(dict(dataset=ds, scope="one_per_category",
                            classifiers_per_fold=c.category.nunique(), pooled_auroc=np.nan,
                            **threshold_metrics(c.y, c.pred.astype(int))))
    save_table(pd.DataFrame(summary), "T08b_classifier_scope_summary")


def cv_table(df, X, clf_name):
    out = []
    for ds, cat, ix in categories(df):
        meta = df.loc[ix].reset_index(drop=True)
        t0 = time.time()
        r = run_cv(X[ix], meta, clf_name, 42, with_threshold=False)
        sec = time.time() - t0
        m = meta.iloc[r["idx"]]
        out.append(dict(dataset=ds, category=cat, auroc=auc(m.y, r["score"]),
                        auprc=average_precision_score(m.y, r["score"]), seconds_5fold=sec))
    return pd.DataFrame(out)


def paired_tests(t, key, reference):
    piv = t.pivot_table(index=["dataset", "category"], columns=key, values="auroc")
    rows = []
    for c in piv.columns:
        d = (piv[reference] - piv[c]).dropna()
        p = wilcoxon(d).pvalue if c != reference and (d != 0).sum() > 5 else np.nan
        rows.append({key: c, "mean_auroc_all_categories": piv[c].mean(), "reference_minus_this": d.mean(),
                     "wilcoxon_p_vs_reference": p})
    return pd.DataFrame(rows)


def exp_classifiers(df, X):
    if done("T09_classifier_comparison"):
        return
    res = []
    for n in ["logreg_balanced", "logreg_unweighted", "logreg_tunedC", "linear_svm", "rbf_svm", "knn5",
              "random_forest", "mlp", "deviation_head"]:
        log("  classifier", n)
        res.append(cv_table(df, X, n).assign(classifier=n))
    t = pd.concat(res)
    t.to_csv(os.path.join(TAB, "T09b_classifier_per_category.csv"), index=False)
    save_table(paired_tests(t, "classifier", "logreg_balanced"), "T09c_classifier_wilcoxon")
    save_table(t.groupby(["classifier", "dataset"]).mean(numeric_only=True).reset_index(),
               "T09_classifier_comparison")


def exp_ablation(df):
    if done("T10_ablation"):
        return
    configs = [("dinov2_vitl14", p, f) for p in ("resize", "crop")
               for f in ("cls", "patch_mean", "patch_max", "cls_patch_mean")]
    configs += [(b, "resize", "cls") for b in ("dinov2_vits14", "dinov2_vitb14", "vit_b_16_in1k",
                                               "wide_resnet50_2")]
    res = []
    for b, p, f in configs:
        X = features(df, b, p)[f]
        log("  ablation", b, p, f)
        res.append(cv_table(df, X, "logreg_balanced").assign(config=f"{b}|{p}|{f}"))
    free_models()
    t = pd.concat(res)
    t.to_csv(os.path.join(TAB, "T10b_ablation_per_category.csv"), index=False)
    save_table(paired_tests(t, "config", f"{PRIMARY_BACKBONE}|{PRIMARY_PREP}|{PRIMARY_FEAT}"),
               "T10c_ablation_wilcoxon")
    save_table(t.groupby(["config", "dataset"]).mean(numeric_only=True).reset_index(), "T10_ablation")


def cnn_patches(name, x, layers):
    m = get_model(name)
    h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    out = []
    for i in range(1, 4):
        h = getattr(m, f"layer{i}")(h)
        if i in layers:
            out.append(h.float())
    return out


@torch.no_grad()
def patchcore_embed(x):
    f = [F.avg_pool2d(t, 3, 1, 1) for t in cnn_patches("wide_resnet50_2", x, (2, 3))]
    f[1] = F.interpolate(f[1], size=f[0].shape[-2:], mode="bilinear", align_corners=False)
    f = torch.cat(f, 1).permute(0, 2, 3, 1)
    return F.adaptive_avg_pool1d(f.flatten(0, 2).unsqueeze(1), 1024).squeeze(1).view(len(x), -1, 1024)


@torch.no_grad()
def dino_patch_embed(x):
    with torch.autocast("cuda", enabled=AMP):
        t = get_model("dinov2_vits14").get_intermediate_layers(x, n=1)[0]
    return F.normalize(t.float(), dim=-1)


def subsample(bank, n, seed=0):
    if len(bank) <= n:
        return bank
    g = torch.Generator().manual_seed(seed)
    return bank[torch.randperm(len(bank), generator=g)[:n]]


def greedy_coreset(pool, n):
    proj = pool @ (torch.randn(pool.shape[1], 128, device=pool.device) / 128 ** 0.5)
    sel = [0]
    d = torch.cdist(proj, proj[:1]).squeeze(1)
    for _ in range(n - 1):
        i = int(torch.argmax(d))
        sel.append(i)
        d = torch.minimum(d, torch.linalg.vector_norm(proj - proj[i], dim=1))
    return pool[sel]


def nn_dist(q, bank, chunk=2048):
    return torch.cat([torch.cdist(q[i:i + chunk], bank).amin(1) for i in range(0, len(q), chunk)])


def memory_method(train_paths, test_paths, embed, size, kind):
    banks = []
    per_img = max(1, 200000 // len(train_paths))
    for x in loader(train_paths, "resize", size, 16):
        for e in embed(x.to(DEVICE)):
            banks.append(subsample(e, per_img, len(banks)).cpu())
    bank = torch.cat(banks)
    if kind == "patchcore":
        bank = subsample(bank, 100000).to(DEVICE)
        bank = greedy_coreset(bank, min(len(bank), max(1000, len(bank) // 10)))
    else:
        bank = subsample(bank, 200000).to(DEVICE)
    out = []
    for x in loader(test_paths, "resize", size, 16):
        for e in embed(x.to(DEVICE)):
            d = nn_dist(e, bank)
            if kind == "patchcore":
                out.append(float(d.max()))
            else:
                out.append(float(d.topk(max(1, len(d) // 100)).values.mean()))
    return np.array(out)


@torch.no_grad()
def padim(train_paths, test_paths):
    idx = torch.randperm(448, generator=torch.Generator().manual_seed(0))[:100]

    def embed(x):
        f = cnn_patches("resnet18", x, (1, 2, 3))
        f = [F.interpolate(t, size=f[0].shape[-2:], mode="nearest") for t in f]
        return torch.cat(f, 1)[:, idx.to(DEVICE)].flatten(2)

    n, s1, s2 = 0, 0, 0
    for x in loader(train_paths, "resize", 224, 16):
        e = embed(x.to(DEVICE)).double()
        n += len(e)
        s1 = s1 + e.sum(0)
        s2 = s2 + torch.einsum("bdp,bep->pde", e, e)
    mean = s1 / n
    cov = (s2 - n * torch.einsum("dp,ep->pde", mean, mean)) / max(n - 1, 1)
    icov = torch.linalg.inv(cov.cpu() + 0.01 * torch.eye(100, dtype=torch.double)).to(DEVICE)
    out = []
    for x in loader(test_paths, "resize", 224, 8):
        for e in embed(x.to(DEVICE)).double():
            d = (e - mean).T
            m = torch.einsum("pd,pde,pe->p", d, icov, d).clamp(min=0).sqrt()
            side = int(round(len(m) ** 0.5))
            amap = F.interpolate(m.view(1, 1, side, side).float(), size=224, mode="bilinear", align_corners=False)
            out.append(float(TF.gaussian_blur(amap, 33, 4.0).max()))
    return np.array(out)


def exp_unsupervised(df):
    rows = []
    for ds, cat, ix in categories(df):
        f = os.path.join(CACHE, f"unsup_{ds}_{cat}.pkl")
        if os.path.exists(f):
            rows.append(pd.read_pickle(f))
            continue
        m = df.loc[ix]
        tr, te = m[m.split == "train"], m[m.split == "test"]
        res = te[["dataset", "category", "defect", "y", "path"]].copy()
        res["PaDiM-style (R18, d=100)"] = padim(list(tr.path), list(te.path))
        res["PatchCore-style (WRN50)"] = memory_method(list(tr.path), list(te.path), patchcore_embed, IMG,
                                                       "patchcore")
        res["AnomalyDINO-style (ViT-S/14, 448)"] = memory_method(list(tr.path), list(te.path),
                                                                 dino_patch_embed, 448, "dino")
        res.to_pickle(f)
        rows.append(res)
        torch.cuda.empty_cache()
        log(f"  unsupervised baselines {ds}/{cat} done")
    free_models()
    return pd.concat(rows)


def finetune_scores(tr_paths, tr_y, te_paths, seed):
    torch.manual_seed(seed)
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    m.fc = nn.Linear(512, 1)
    m.to(DEVICE).train()
    X = torch.stack([preprocess(Image.open(p).convert("RGB"), "resize", 256) for p in tr_paths])
    y = torch.tensor(tr_y, dtype=torch.float32)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=((y == 0).sum() / (y == 1).sum()).to(DEVICE))
    for _ in range(2 if QUICK_TEST else 10):
        for b in torch.randperm(len(y)).split(32):
            if len(b) < 2:
                continue
            xb = X[b].to(DEVICE)
            if torch.rand(1) < 0.5:
                xb = xb.flip(-1)
            loss = loss_fn(m(xb).squeeze(1), y[b].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        return np.concatenate([m(x.to(DEVICE)).squeeze(1).cpu().numpy()
                               for x in loader(te_paths, "resize", 256, 32)])


def exp_finetune(df):
    rows = []
    for ds, cat, ix in categories(df):
        f = os.path.join(CACHE, f"finetune_{ds}_{cat}.pkl")
        if os.path.exists(f):
            rows.append(pd.read_pickle(f))
            continue
        meta = df.loc[ix].reset_index(drop=True)
        te_all = np.where(meta.split == "test")[0]
        base = np.where(meta.split == "train")[0]
        g = meta.group.values
        s = np.full(len(meta), np.nan)
        strata = (meta.category + "|" + meta.defect).values[te_all]
        for a, b in group_folds(strata, g[te_all], N_FOLDS, 42):
            te = te_all[b]
            tr = np.r_[base, te_all[a]]
            tr = tr[~np.isin(g[tr], g[te])]
            s[te] = finetune_scores(list(meta.path.values[tr]), meta.y.values[tr], list(meta.path.values[te]), 42)
        res = meta.iloc[te_all][["dataset", "category", "defect", "y", "path"]].copy()
        res["Fine-tuned ResNet18 (supervised)"] = s[te_all]
        res.to_pickle(f)
        rows.append(res)
        log(f"  fine-tune baseline {ds}/{cat}: {auc(res.y, s[te_all]):.2f}")
    return pd.concat(rows)


def exp_comparison(df):
    if done("T11_same_images_comparison"):
        return
    allp = exp_unsupervised(df)
    ours = pd.read_csv(os.path.join(TAB, "T04b_cv_predictions.csv"))
    ours = ours[ours.seed == 42][["path", "score"]].rename(columns={"score": "DINOv2 + LogReg (supervised CV)"})
    allp = allp.merge(ours, on="path", how="left")
    if RUN_FINETUNE_BASELINE:
        ft = exp_finetune(df)
        allp = allp.merge(ft[["path", "Fine-tuned ResNet18 (supervised)"]], on="path", how="left")
    allp.to_csv(os.path.join(TAB, "T11b_comparison_scores.csv"), index=False)
    methods = [c for c in allp.columns if c not in ("dataset", "category", "defect", "y", "path")]
    rows, sub = [], []
    for (ds, cat), c in allp.groupby(["dataset", "category"]):
        for m in methods:
            setting = "supervised (labelled defects)" if "supervised" in m else "normal-only"
            rows.append(dict(dataset=ds, category=cat, method=m, setting=setting, auroc=auc(c.y, c[m])))
            good = c[c.y == 0]
            for d, s in c[c.y == 1].groupby("defect"):
                sub.append(dict(dataset=ds, category=cat, defect=d, method=m, n=len(s),
                                auroc=auc(np.r_[good.y, s.y], np.r_[good[m], s[m]])))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "T11c_comparison_per_category.csv"), index=False)
    save_table(t.groupby(["dataset", "setting", "method"]).auroc.mean().reset_index(), "T11_same_images_comparison")
    save_table(paired_tests(t, "method", "DINOv2 + LogReg (supervised CV)"), "T11d_comparison_wilcoxon")
    save_table(pd.DataFrame(sub), "T12_per_defect_type_all_methods")


def exp_loco_pooling(df, feats):
    if done("T13_loco_logical_vs_structural"):
        return
    rows = []
    sdf = df[df.dataset == "mvtec_loco"]
    for ds, cat, ix in categories(sdf):
        meta = df.loc[ix].reset_index(drop=True)
        for f in ("cls", "patch_mean", "patch_max", "cls_patch_mean"):
            r = run_cv(feats[f][ix], meta, "logreg_balanced", 42, with_threshold=False)
            m = meta.iloc[r["idx"]].assign(s=r["score"])
            good = m[m.y == 0]
            for d, c in m[m.y == 1].groupby("defect"):
                rows.append(dict(category=cat, feature=f, anomaly_type=d, n=len(c),
                                 auroc=auc(np.r_[good.y, c.y], np.r_[good.s, c.s])))
    save_table(pd.DataFrame(rows), "T13_loco_logical_vs_structural")


@torch.no_grad()
def rollout_and_patch(x):
    m = get_model(PRIMARY_BACKBONE)
    R = {"r": None}

    def hook(module, args):
        with torch.autocast("cuda", enabled=False):
            t = args[0].float()
            B, N, C = t.shape
            qkv = F.linear(t, module.qkv.weight.float(),
                           None if module.qkv.bias is None else module.qkv.bias.float())
            q, k, _ = qkv.reshape(B, N, 3, module.num_heads, C // module.num_heads).permute(2, 0, 3, 1, 4)
            A = ((q @ k.transpose(-2, -1)) * (C // module.num_heads) ** -0.5).softmax(-1).mean(1)[0]
            A = 0.5 * A + 0.5 * torch.eye(N, device=A.device)
            R["r"] = A if R["r"] is None else A @ R["r"]

    hs = [blk.attn.register_forward_pre_hook(hook) for blk in m.blocks]
    try:
        with torch.autocast("cuda", enabled=AMP):
            patch, cls = m.get_intermediate_layers(x, n=1, return_class_token=True)[0]
    finally:
        for h in hs:
            h.remove()
    n_extra = R["r"].shape[0] - patch.shape[1]
    side = int(round(patch.shape[1] ** 0.5))
    return R["r"][0, n_extra:].reshape(side, side).cpu().numpy(), patch.float()[0].cpu().numpy()


def prob_batch(clf, x):
    out = []
    for b in x.split(XAI_BATCH):
        out.append(clf.predict_proba(forward_features(PRIMARY_BACKBONE, b)[PRIMARY_FEAT])[:, 1])
    return np.concatenate(out)


def upsample(m):
    t = torch.tensor(np.asarray(m, dtype=np.float32))[None, None]
    u = F.interpolate(t, size=IMG, mode="bicubic", align_corners=False)[0, 0].numpy()
    return gaussian_filter(u, 1.2)


def norm01(m):
    return (m - m.min()) / (m.max() - m.min() + 1e-8)


def occlusion(clf, x, base_p, fill, grid=7):
    c = IMG // grid
    batch = x.repeat(grid * grid, 1, 1, 1)
    for i in range(grid):
        for j in range(grid):
            batch[i * grid + j, :, i * c:(i + 1) * c, j * c:(j + 1) * c] = fill[0]
    return (base_p - prob_batch(clf, batch)).reshape(grid, grid)


def del_ins(clf, x, order_map, fill, blurred):
    rank = torch.empty(IMG * IMG, dtype=torch.long, device=x.device)
    order = torch.tensor(np.argsort(-order_map.ravel(), kind="stable").copy(), device=x.device)
    rank[order] = torch.arange(IMG * IMG, device=x.device)
    rank = rank.view(1, 1, IMG, IMG)
    frac = torch.linspace(0, 1, XAI_STEPS + 1, device=x.device).view(-1, 1, 1, 1)
    top = rank < frac * IMG * IMG
    pd_ = prob_batch(clf, torch.where(top, fill, x))
    pi = prob_batch(clf, torch.where(top, x, blurred))
    return pd_, pi


def trapz(v):
    return float((v[1:] + v[:-1]).sum() / (2 * (len(v) - 1)))


def localisation(m, mask):
    flat, g = m.ravel(), mask.ravel()
    region = m >= np.percentile(m, 75)
    lab, n = ndi_label(region)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    ys, xs = np.where(lab == sizes.argmax())
    box = np.zeros_like(mask)
    box[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return dict(pixel_auroc=100 * roc_auc_score(g, flat) if 0 < g.sum() < len(g) else np.nan,
                pointing_hit=float(mask.ravel()[flat.argmax()]), chance_pointing=float(g.mean()),
                iou_top25=float((region & mask).sum() / max((region | mask).sum(), 1)),
                iou_box=float((box & mask).sum() / max((box | mask).sum(), 1)))


def load_mask(masks, prep):
    m = None
    for p in masks.split("|"):
        a = np.asarray(Image.open(p).convert("L")) > 0
        m = a if m is None else (m | a)
    pil = Image.fromarray(m.astype(np.uint8) * 255)
    if prep == "crop":
        pil = TF.center_crop(TF.resize(pil, RESIZE, InterpolationMode.NEAREST), IMG)
    else:
        pil = TF.resize(pil, [IMG, IMG], InterpolationMode.NEAREST)
    return np.asarray(pil) > 0


def xai_category(ds, cat, meta, X):
    r = run_cv(X, meta, "logreg_balanced", 42)
    pos = {int(i): n for n, i in enumerate(r["idx"])}
    d = meta[(meta.split == "test") & (meta.y == 1)]
    if XAI_PER_CATEGORY and len(d) > XAI_PER_CATEGORY:
        d = d.sample(frac=1, random_state=0)
        d = d.assign(q=(d.groupby("defect").cumcount() + 0.5) / d.groupby("defect").defect.transform("size"))
        d = d.sort_values("q").head(XAI_PER_CATEGORY)
    recs, curves, examples, shap_rows = [], {}, [], []
    rng = np.random.RandomState(0)
    train_mean = X[meta.split == "train"].mean(0)
    for row in d.itertuples():
        n = pos[row.Index]
        clf = r["models"][r["fold"][n]]
        pil = Image.open(row.path).convert("RGB")
        x = preprocess(pil, PRIMARY_PREP)[None].to(DEVICE)
        fill = x.mean((2, 3), keepdim=True)
        blurred = TF.gaussian_blur(x, 51, 10.0)
        base_p = float(prob_batch(clf, x)[0])
        t0 = time.time()
        roll, patch = rollout_and_patch(x)
        t_roll = time.time() - t0
        t0 = time.time()
        occ = occlusion(clf, x, base_p, fill)
        t_occ = time.time() - t0
        side = roll.shape[0]
        lin = (patch @ clf.coef_[0]).reshape(side, side)
        maps = {"occlusion": upsample(occ), "attention_rollout": upsample(roll),
                "linear_patch": upsample(lin)}
        maps["mean_rollout_occlusion"] = (norm01(maps["occlusion"]) + norm01(maps["attention_rollout"])) / 2
        mask = load_mask(row.masks, PRIMARY_PREP) if row.masks else None
        for k in range(3):
            maps[f"random{k}"] = upsample(rng.rand(7, 7))
        correct = r["pred"][n] if np.isfinite(r["pred"][n]) else np.nan
        per = {}
        for name, mp in maps.items():
            dp, ip = del_ins(clf, x, mp, fill, blurred)
            key = "random" if name.startswith("random") else name
            per.setdefault(key, []).append((dp, ip, localisation(mp, mask) if mask is not None and mask.any() else {}))
        for name, v in per.items():
            dp = np.mean([a[0] for a in v], axis=0)
            ip = np.mean([a[1] for a in v], axis=0)
            loc = pd.DataFrame([a[2] for a in v]).mean().to_dict() if v[0][2] else {}
            recs.append(dict(dataset=ds, category=cat, defect=row.defect, path=row.path, method=name,
                             p_defect=base_p, detected=correct, deletion_auc=trapz(dp), insertion_auc=trapz(ip),
                             rollout_seconds=t_roll, occlusion_seconds=t_occ, **loc))
            curves.setdefault(name, []).append((dp, ip))
        phi = clf.coef_[0] * (X[row.Index] - train_mean)
        for k in (10, 50, 100):
            for kind, idx in (("top_shap", np.argsort(-phi)[:k]), ("random_dims", rng.permutation(len(phi))[:k])):
                z = X[row.Index].copy()
                z[idx] = train_mean[idx]
                shap_rows.append(dict(dataset=ds, category=cat, path=row.path, k=k, selection=kind,
                                      prob_drop=float(clf.predict_proba(X[row.Index][None])[0, 1]
                                                      - clf.predict_proba(z[None])[0, 1])))
        if len(examples) < 2:
            examples.append(dict(category=cat, path=row.path, p=base_p, mask=mask,
                                 img=np.asarray(TF.to_pil_image((x[0].cpu() * torch.tensor(STD)[:, None, None]
                                                                 + torch.tensor(MEAN)[:, None, None]).clamp(0, 1))),
                                 maps={k: maps[k] for k in ("occlusion", "attention_rollout", "linear_patch")}))
    curves = {k: (np.mean([a for a, _ in v], 0), np.mean([b for _, b in v], 0), len(v)) for k, v in curves.items()}
    return dict(records=recs, curves=curves, examples=examples, shap=shap_rows)


def exp_xai(df, X):
    out = {}
    for ds, cat, ix in categories(df):
        f = os.path.join(CACHE, f"xai_{ds}_{cat}_{XAI_PER_CATEGORY}.pkl")
        if os.path.exists(f):
            with open(f, "rb") as h:
                out[(ds, cat)] = pickle.load(h)
            continue
        t0 = time.time()
        res = xai_category(ds, cat, df.loc[ix].reset_index(drop=True), X[ix])
        with open(f, "wb") as h:
            pickle.dump(res, h)
        out[(ds, cat)] = res
        torch.cuda.empty_cache()
        log(f"  XAI {ds}/{cat}: {len(res['records']) // 5} images, {(time.time() - t0) / 60:.1f} min")
    r = pd.DataFrame([a for v in out.values() for a in v["records"]])
    r.to_csv(os.path.join(TAB, "T14b_xai_per_image.csv"), index=False)
    cols = [c for c in ("deletion_auc", "insertion_auc", "pixel_auroc", "pointing_hit", "chance_pointing",
                        "iou_top25", "iou_box") if c in r.columns]
    s = r.groupby(["dataset", "method"])[cols].mean().reset_index()
    s["images"] = r.groupby(["dataset", "method"]).size().values
    save_table(s, "T14_xai_by_method")
    save_table(r.groupby(["dataset", "category", "method"])[cols].mean().reset_index(), "T14c_xai_by_category")
    tests = []
    for (ds, m), a in r[r.method != "random"].groupby(["dataset", "method"]):
        b = r[(r.dataset == ds) & (r.method == "random")].set_index("path")
        a = a.set_index("path")
        for col, sign in (("deletion_auc", -1), ("insertion_auc", 1)):
            d = sign * (a[col] - b.loc[a.index, col])
            tests.append(dict(dataset=ds, method=m, metric=col, images=len(d), better_than_random=int((d > 0).sum()),
                              mean_gain=d.mean(), wilcoxon_p=wilcoxon(d).pvalue if (d != 0).sum() > 5 else np.nan))
    save_table(pd.DataFrame(tests), "T15_xai_vs_random_tests")
    sh = pd.DataFrame([a for v in out.values() for a in v["shap"]])
    save_table(sh.groupby(["dataset", "k", "selection"]).prob_drop.mean().reset_index(), "T16_shap_dimension_test")
    return out


def _rgb8(img):
    a = np.asarray(img, dtype=np.float32)
    if a.max() <= 1.0 + 1e-6:
        a = a * 255.0
    return np.clip(a, 0, 255).astype(np.uint8)


def _overlay(ax, mp, cmap, alpha, vmin=None, vmax=None):
    m = np.asarray(mp, dtype=np.float32)
    lo = float(np.nanmin(m)) if vmin is None else vmin
    hi = float(np.nanmax(m)) if vmax is None else vmax
    rgba = matplotlib.colormaps[cmap]((m - lo) / max(hi - lo, 1e-8))
    rgba[..., 3] = alpha
    ax.imshow((rgba * 255).astype(np.uint8))


def figures_xai(xai):
    names = ["occlusion", "attention_rollout", "linear_patch", "mean_rollout_occlusion", "random"]
    for ds, cfg in DATASETS.items():
        parts = [v for (d, _), v in xai.items() if d == ds]
        if not parts:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for n in names:
            w = [p["curves"][n][2] for p in parts]
            for k, ax in enumerate(axes):
                y = np.average([p["curves"][n][k] for p in parts], axis=0, weights=w)
                ax.plot(np.linspace(0, 1, len(y)), y, label=n, ls="--" if n == "random" else "-")
        for ax, t in zip(axes, ("Deletion (lower is better)", "Insertion (higher is better)")):
            ax.set_title(f"{cfg['name']}: {t}")
            ax.set_xlabel("Fraction of pixels")
            ax.set_ylabel("P(defect)")
        axes[1].legend(fontsize=8)
        savefig(fig, f"F_deletion_insertion_{ds}")
        ex = [e for p in parts for e in p["examples"][:1]][:4]
        fig, axes = plt.subplots(len(ex), 5, figsize=(13, 2.8 * len(ex)), squeeze=False)
        for i, e in enumerate(ex):
            img8 = _rgb8(e["img"])
            axes[i, 0].imshow(img8)
            axes[i, 0].set_title(f"{e['category']}  P={e['p']:.2f}", fontsize=9)
            axes[i, 1].imshow(img8)
            if e["mask"] is not None:
                mk = np.asarray(e["mask"]).astype(bool)
                red = np.zeros(mk.shape + (4,), np.uint8)
                red[..., 0] = 255
                red[..., 3] = (mk * 180).astype(np.uint8)
                axes[i, 1].imshow(red)
            axes[i, 1].set_title("Ground-truth defect", fontsize=9)
            for j, (n, mp) in enumerate(e["maps"].items()):
                a = axes[i, j + 2]
                a.imshow(img8)
                _overlay(a, mp, "turbo", 0.5)
                a.set_title(n.replace("_", " "), fontsize=9)
            for a in axes[i]:
                a.axis("off")
        savefig(fig, f"F_xai_gallery_{ds}")


def exp_cost(df, X):
    if done("T17_computational_cost"):
        return
    from torch.utils.flop_counter import FlopCounterMode
    rows = []
    gpu = torch.cuda.get_device_name(0) if AMP else "CPU"
    for name in ("dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "wide_resnet50_2"):
        free_models()
        if AMP:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        m = get_model(name)
        x = torch.randn(1, 3, IMG, IMG, device=DEVICE)
        with FlopCounterMode(display=False) as fc:
            forward_features(name, x)
        row = dict(model=name, device=gpu, parameters_M=sum(p.numel() for p in m.parameters()) / 1e6,
                   GMACs=fc.get_total_flops() / 2e9)
        for bs in (1, 32):
            xb = torch.randn(bs, 3, IMG, IMG, device=DEVICE)
            for _ in range(5):
                forward_features(name, xb)
            t = []
            for _ in range(30 if AMP else 3):
                t0 = time.perf_counter()
                forward_features(name, xb)
                t.append(time.perf_counter() - t0)
            row[f"latency_ms_batch{bs}"] = 1000 * np.median(t)
            row[f"images_per_s_batch{bs}"] = bs / np.median(t)
        row["peak_gpu_memory_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20 if AMP else np.nan
        paths = list(df.path.iloc[:20])
        t0 = time.perf_counter()
        for p in paths:
            preprocess(Image.open(p).convert("RGB"), PRIMARY_PREP)
        row["load_and_preprocess_ms"] = 1000 * (time.perf_counter() - t0) / len(paths)
        rows.append(row)
    ds, cat, ix = next(iter(categories(df)))
    t0 = time.perf_counter()
    clf = make_clf("logreg_balanced").fit(X[ix], df.y.values[ix])
    fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(200):
        clf.predict_proba(X[ix][:1])
    rows.append(dict(model="logistic regression head (CPU)", device="CPU",
                     parameters_M=(clf.coef_.size + 1) / 1e6, latency_ms_batch1=5 * (time.perf_counter() - t0),
                     fit_seconds=fit))
    r = os.path.join(TAB, "T14b_xai_per_image.csv")
    if os.path.exists(r):
        a = pd.read_csv(r)
        a = a[a.method == "occlusion"]
        rows.append(dict(model="attention rollout (per image)", device=gpu,
                         latency_ms_batch1=1000 * a.rollout_seconds.median()))
        rows.append(dict(model="occlusion 7x7 (per image)", device=gpu,
                         latency_ms_batch1=1000 * a.occlusion_seconds.median()))
    free_models()
    save_table(pd.DataFrame(rows), "T17_computational_cost")


def diagram(name, rows, title):
    fig, ax = plt.subplots(figsize=(10, 1.5 * len(rows) + 0.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(rows) * 1.5)
    ax.axis("off")
    for r, row in enumerate(rows):
        y = (len(rows) - 1 - r) * 1.5 + 0.2
        w = 10 / len(row)
        for i, (text, color) in enumerate(row):
            ax.add_patch(FancyBboxPatch((i * w + 0.15, y), w - 0.4, 1.0, boxstyle="round,pad=0.05",
                                        fc=color, ec="#222222"))
            ax.text(i * w + w / 2 - 0.05, y + 0.5, text, ha="center", va="center", color="white", fontsize=9)
            if i < len(row) - 1:
                ax.annotate("", xy=((i + 1) * w + 0.1, y + 0.5), xytext=((i + 1) * w - 0.2, y + 0.5),
                            arrowprops=dict(arrowstyle="->"))
    ax.set_title(title)
    savefig(fig, name)


def figures_diagrams():
    blue, orange, green, grey = "#2E6F9E", "#C0761E", "#3F7F46", "#4A4A55"
    diagram("F01_framework", [[("Four public\ndatasets", grey), ("Resize to\n336 x 336", grey),
                               ("Frozen DINOv2\nViT-L/14", blue), ("Logistic\nregression", orange),
                               ("Explanations\nand audit", green)]], "Overall framework")
    diagram("F02_features", [[("Image\n336 x 336", grey), ("576 patches\n14 x 14 px", grey),
                              ("24 transformer\nblocks (frozen)", blue), ("[CLS] embedding\n1024-D", blue),
                              ("P(defect)", orange)]], "Feature extraction and classification")
    diagram("F03_explanations", [[("Attention rollout\n(spatial)", green), ("Deletion / insertion", green),
                                  ("Ground-truth\nmask test", green)],
                                 [("Occlusion\n(spatial)", green), ("Deletion / insertion", green),
                                  ("Ground-truth\nmask test", green)],
                                 [("Linear SHAP\n(embedding dims)", green), ("Dimension\nremoval test", green)]],
            "Explanation methods, each evaluated separately")


def figures_results(df, X):
    pc = pd.read_csv(os.path.join(TAB, "T04_cv_per_category.csv"))
    ci = pd.read_csv(os.path.join(TAB, "T04d_bootstrap_ci.csv"))
    pred = pd.read_csv(os.path.join(TAB, "T04b_cv_predictions.csv"))
    pred = pred[pred.seed == 42]
    pc = pc.merge(ci, on=["dataset", "category"])
    fig, ax = plt.subplots(figsize=(8, 10))
    lab = pc.dataset + " / " + pc.category.astype(str)
    ax.barh(lab, pc.auroc, color="#3B6EA5")
    ax.errorbar(pc.auroc, lab, xerr=[np.maximum(pc.auroc - pc.ci_low, 0), np.maximum(pc.ci_high - pc.auroc, 0)],
                fmt="none", ecolor="black", capsize=2)
    ax.set_xlim(max(0, min(70, pc.ci_low.min() - 3)), 101)
    ax.set_xlabel("AUROC (%), bars: 95% bootstrap CI")
    ax.invert_yaxis()
    savefig(fig, "F04_auroc_per_category")
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, (ds, c) in zip(axes.ravel(), pred.groupby("dataset")):
        sns.heatmap(confusion_matrix(c.y, c.pred, labels=[0, 1]), annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["normal", "defect"], yticklabels=["normal", "defect"], ax=ax)
        ax.set_title(DATASETS[ds]["name"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.tight_layout()
    savefig(fig, "F05_confusion_matrices")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    grid = np.linspace(0, 1, 200)
    for ds, c in pred.groupby("dataset"):
        tprs, precs = [], []
        for _, k in c.groupby("category"):
            fpr, tpr, _ = roc_curve(k.y, k.score)
            tprs.append(np.interp(grid, fpr, tpr))
            p, rec, _ = precision_recall_curve(k.y, k.score)
            precs.append(np.interp(grid, rec[::-1], p[::-1]))
        axes[0].plot(grid, np.mean(tprs, 0), label=DATASETS[ds]["name"])
        axes[1].plot(grid, np.mean(precs, 0), label=DATASETS[ds]["name"])
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Macro-average ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Macro-average precision-recall")
    axes[0].legend()
    savefig(fig, "F06_roc_pr")
    fig, axes = plt.subplots(4, 2, figsize=(10, 14))
    for row, (ds, c) in zip(axes, pred.groupby("dataset")):
        for lab_, col, n in ((0, "#2E86AB", "normal"), (1, "#C0392B", "defect")):
            row[0].hist(c.score[c.y == lab_], bins=30, alpha=0.6, color=col, label=n, density=True)
        b = np.clip((c.score.values * 10).astype(int), 0, 9)
        pts = [(c.score.values[b == i].mean(), c.y.values[b == i].mean()) for i in range(10) if (b == i).any()]
        row[1].plot(*zip(*pts), "o-")
        row[1].plot([0, 1], [0, 1], "k--", lw=1)
        ece = sum((b == i).mean() * abs(c.score.values[b == i].mean() - c.y.values[b == i].mean())
                  for i in range(10) if (b == i).any())
        row[0].set_title(DATASETS[ds]["name"])
        row[0].set_xlabel("P(defect)")
        row[1].set_title(f"Calibration (ECE={ece:.3f})")
        row[0].legend()
    fig.tight_layout()
    savefig(fig, "F07_calibration")
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    rng = np.random.RandomState(0)
    for ax, (ds, s) in zip(axes.ravel(), df.groupby("dataset")):
        ix = rng.choice(s.index.values, min(2000, len(s)), replace=False)
        proj = TSNE(2, init="pca", random_state=0, perplexity=min(30, max(2, len(ix) // 4))).fit_transform(X[ix])
        for lab_, col, n in ((0, "#2E86AB", "normal"), (1, "#C0392B", "defect")):
            m = df.y.values[ix] == lab_
            ax.scatter(proj[m, 0], proj[m, 1], s=6, alpha=0.6, color=col, label=n)
        ax.set_title(DATASETS[ds]["name"])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend()
    savefig(fig, "F08_tsne")
    few = pd.read_csv(os.path.join(TAB, "T06c_few_shot_per_dataset.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (m, s) in zip(axes, few.groupby("method")):
        for ds, c in s.groupby("dataset"):
            ax.plot(c.k, c.auroc, "o-", label=DATASETS[ds]["name"])
        ax.set(title=m, xlabel="Labelled defects per category", ylabel="Mean AUROC (%)")
    axes[0].legend()
    savefig(fig, "F09_few_shot")
    import shap
    ds, cat, ix = next(iter(categories(df)))
    clf = make_clf("logreg_balanced").fit(X[ix], df.y.values[ix])
    phi = clf.coef_[0] * (X[ix] - X[ix].mean(0))
    shap.summary_plot(phi, X[ix], show=False, plot_size=(8, 6))
    plt.title(f"Linear SHAP, {DATASETS[ds]['name']} / {cat}")
    savefig(plt.gcf(), "F10_shap_summary")
    rows = []
    for d, c, i in categories(df):
        clf = make_clf("logreg_balanced").fit(X[i], df.y.values[i])
        rows.append((d, np.abs(clf.coef_[0] * (X[i] - X[i].mean(0))).mean(0)))
    top = []
    for d in DATASETS:
        v = [a for k, a in rows if k == d]
        if v:
            v = np.mean(v, 0)
            top += [dict(dataset=d, rank=n + 1, dim=int(j), mean_abs_shap=float(v[j]))
                    for n, j in enumerate(np.argsort(-v)[:5])]
    save_table(pd.DataFrame(top), "T18_shap_top_dims")


STATUS = {}


def stage(name, fn, *args):
    log(f"\n===== {name} =====")
    t0 = time.time()
    try:
        out = fn(*args)
        STATUS[name] = f"ok ({(time.time() - t0) / 60:.1f} min)"
        return out
    except Exception:
        STATUS[name] = "FAILED"
        log(traceback.format_exc())
        return None
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def main():
    global X_ORIG
    log(f"\n######## run started {time.ctime()} | device {DEVICE} | QUICK_TEST={QUICK_TEST}")
    if DEVICE.type != "cuda" and not QUICK_TEST:
        raise RuntimeError("Select a GPU runtime: Runtime > Change runtime type > T4 GPU")
    df = build_index()
    df["group"] = find_duplicates(df)
    feats = features(df, PRIMARY_BACKBONE, PRIMARY_PREP)
    X = feats[PRIMARY_FEAT]
    X_ORIG = features(df, PRIMARY_BACKBONE, "crop")["cls"]
    json.dump(dict(backbone=PRIMARY_BACKBONE, prep=PRIMARY_PREP, feature=PRIMARY_FEAT, folds=N_FOLDS,
                   inner_folds=INNER_FOLDS, seeds=SEEDS, shots=SHOTS, xai_per_category=XAI_PER_CATEGORY,
                   xai_steps=XAI_STEPS, torch=torch.__version__, quick_test=QUICK_TEST,
                   gpu=torch.cuda.get_device_name(0) if AMP else "CPU"),
              open(os.path.join(OUT, "config.json"), "w"), indent=2)
    stage("crop audit", crop_audit, df)
    stage("main cross-validation", exp_main_cv, df, X)
    stage("few-shot official split", exp_few_shot, df, feats)
    stage("unseen defect type", exp_unseen_type, df, X)
    stage("classifier scope", exp_scope, df, X)
    stage("classifier comparison", exp_classifiers, df, X)
    stage("ablation", exp_ablation, df)
    stage("LOCO pooling analysis", exp_loco_pooling, df, feats)
    stage("method comparison", exp_comparison, df)
    xai = stage("explanations", exp_xai, df, X)
    stage("computational cost", exp_cost, df, X)
    stage("diagrams", figures_diagrams)
    stage("result figures", figures_results, df, X)
    if xai:
        stage("explanation figures", figures_xai, xai)

    log("\n===== STATUS =====")
    for k, v in STATUS.items():
        log(f"  {k}: {v}")
    json.dump(STATUS, open(os.path.join(OUT, "status.json"), "w"), indent=2)
    zip_path = shutil.make_archive(os.path.join(WORK_DIR, "output"), "zip", OUT)
    log("Packaged:", zip_path)
    try:
        from google.colab import files
        files.download(zip_path)
    except Exception:
        log("Download output.zip from:", zip_path)


if __name__ == "__main__":
    main()
