
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path


def norm(s):
    return re.sub(r"[\s\-]+", "_", s.strip().lower())


def read_lines(path):
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def read_prediction(path):
    lines = read_lines(path)
    animal = norm(lines[0]) if lines else ""
    if animal in ("cat", "dog") and len(lines) > 1:
        subs = [norm(x) for x in lines[1].split(",")]
    else:
        subs = [norm(x) for x in lines[1:]]
    return animal, subs


def load_truth(spec, names):
    truth = {}
    if spec == "filename":
        for n in names:
            stem = re.sub(r"_\d+$", "", n)
            truth[n] = ("cat" if stem[:1].isupper() else "dog", norm(stem))
    elif spec.lower().endswith(".csv"):
        with open(spec, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                key = Path(row["name"]).stem
                truth[key] = (norm(row["class"]), norm(row["subclass"]))
    else:
        for p in Path(spec).glob("*.txt"):
            lines = read_lines(p)
            if len(lines) >= 2:
                truth[p.stem] = (norm(lines[0]), norm(lines[1].split(",")[0]))
    return truth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--truth", required=True)
    args = ap.parse_args()

    res_dir = Path(args.results)
    preds = {p.stem: read_prediction(p) for p in sorted(res_dir.glob("*.txt"))}
    truth = load_truth(args.truth, list(preds))

    rows, stats = [], defaultdict(lambda: defaultdict(int))
    missing = [n for n in preds if n not in truth]
    for name, (animal, subs) in preds.items():
        if name not in truth:
            continue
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

    with open(res_dir / "evaluation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "true_class", "true_subclass", "pred_class", "pred_subclasses", "class_ok", "any_subclass_ok"])
        w.writerows(rows)

    labels = {"cat": ("original", "segmented"), "dog": ("original", "segmented"), "bird": ("detection", "segmentation")}
    total = defaultdict(int)
    print(f"\nImages compared: {sum(s['n'] for s in stats.values())}  (no truth for {len(missing)})")
    for animal, st in stats.items():
        n = st["n"]
        print(f"\n[{animal}]  n={n}   class accuracy: {st['class_ok'] / n:.1%}")
        for i, lab in enumerate(labels.get(animal, ("1", "2")), 1):
            if f"sub{i}_ok" in st:
                print(f"    subclass accuracy ({lab}): {st[f'sub{i}_ok'] / n:.1%}")
        print(f"    subclass correct in at least one: {st['any_ok'] / n:.1%}")
        total["n"] += n; total["class_ok"] += st["class_ok"]
    if total["n"]:
        print(f"\nOverall class accuracy: {total['class_ok'] / total['n']:.1%}")

    wrong = [r for r in rows if not (r[5] and r[6])]
    if wrong:
        print("\nMistakes (name | truth | prediction):")
        for r in wrong:
            print(f"  {r[0]} | {r[1]}/{r[2]} | {r[3]}/{r[4]}")
    if missing:
        print("\nNo truth found for:", ", ".join(missing[:10]), "..." if len(missing) > 10 else "")
    print(f"\nSaved: {res_dir / 'evaluation.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())