"""Compare integrated-test predictions with the ground truth (shared by scripts/evaluate.py and the GUI).

A prediction is the list of lines the pipeline writes to <name>.txt:
    cat / dog : ["dog", "<subclass from original>,<subclass from segmented>"]
    bird      : ["bird", "<subclass from detection>", "<subclass from segmentation>"]
A truth is a dict {image name without extension: (class, subclass)}.
Names are compared lower-cased with spaces / hyphens turned into "_".
"""
import csv
import io
import re
from collections import defaultdict

LABELS = {"cat": ("original", "segmented"), "dog": ("original", "segmented"),
          "bird": ("detection", "segmentation")}
COLUMNS = ["name", "true_class", "true_subclass", "pred_class", "pred_subclasses", "class_ok", "any_subclass_ok"]


def norm(s):
    return re.sub(r"[\s\-]+", "_", s.strip().lower())


# ----------------------------------------------------------------------------- predictions
def parse_prediction(lines):
    lines = [l.strip() for l in lines if l and l.strip()]
    animal = norm(lines[0]) if lines else ""
    if animal in ("cat", "dog") and len(lines) > 1:
        subs = [norm(x) for x in lines[1].split(",")]
    else:
        subs = [norm(x) for x in lines[1:]]
    return animal, subs


# ----------------------------------------------------------------------------- truth
def truth_from_filenames(names, only_matching=False):
    """Oxford-Pets style: Abyssinian_12 -> cat/abyssinian, american_bulldog_5 -> dog/american_bulldog.

    only_matching=True keeps just the names that look like <Breed_Name>_<number>
    (letters and underscores, then digits); the others get no truth.
    """
    truth = {}
    for n in names:
        stem = re.sub(r"_\d+$", "", n)
        if only_matching and (not re.fullmatch(r"[A-Za-z]+(?:_[A-Za-z]+)*_\d+", n) or stem.isupper()):
            continue                      # not Breed_12, or a camera name like IMG_2034
        truth[n] = ("cat" if stem[:1].isupper() else "dog", norm(stem))
    return truth


def truth_from_csv_text(text):
    """CSV text with the columns name,class,subclass (name with or without extension)."""
    truth = {}
    for row in csv.DictReader(io.StringIO(text)):
        key = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", row["name"].strip())
        truth[key] = (norm(row["class"]), norm(row["subclass"]))
    return truth


def truth_from_texts(items):
    """items: iterable of (name_without_extension, text); text line 1 = class, line 2 = subclass."""
    truth = {}
    for name, text in items:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if len(lines) >= 2:
            truth[name] = (norm(lines[0]), norm(lines[1].split(",")[0]))
    return truth


# ----------------------------------------------------------------------------- comparison
def compare(preds, truth):
    """preds: {name: lines}.  Returns (rows, stats, missing)."""
    rows, missing = [], []
    stats = defaultdict(lambda: defaultdict(int))
    for name, lines in preds.items():
        if name not in truth:
            missing.append(name)
            continue
        animal, subs = parse_prediction(lines)
        t_animal, t_sub = truth[name]
        ok_class = animal == t_animal
        ok = [s == t_sub for s in subs]
        st = stats[t_animal]
        st["n"] += 1
        st["class_ok"] += ok_class
        for i, o in enumerate(ok):
            st[f"sub{i + 1}_ok"] += o
        st["any_ok"] += any(ok)
        rows.append([name, t_animal, t_sub, animal, " | ".join(subs), ok_class, any(ok)])
    return rows, stats, missing


def summarize(stats):
    out = []
    for animal, st in stats.items():
        n = st["n"]
        subs = [(lab, st[f"sub{i}_ok"] / n)
                for i, lab in enumerate(LABELS.get(animal, ("1", "2")), 1) if f"sub{i}_ok" in st]
        out.append({"animal": animal, "n": n, "class_acc": st["class_ok"] / n,
                    "subs": subs, "any_acc": st["any_ok"] / n})
    return out


def overall_class_accuracy(stats):
    n = sum(s["n"] for s in stats.values())
    return sum(s["class_ok"] for s in stats.values()) / n if n else None


def mistakes(rows):
    """Rows where the class is wrong or no subclass prediction is right."""
    return [r for r in rows if not (r[5] and r[6])]