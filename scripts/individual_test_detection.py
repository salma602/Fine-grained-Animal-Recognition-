import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.recognition.individual_bird_matcher import IndividualBirdMatcher  # noqa: E402

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def collect(items, anchor):
    paths = []
    for item in items:
        path = Path(item)
        found = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS) \
            if path.is_dir() else [path]
        paths += [p for p in found if p.resolve() != anchor.resolve()]
    return paths


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--anchor", required=True, help="reference image")
    p.add_argument("--candidates", nargs="+", required=True, help="candidate images and/or folders")
    p.add_argument("--output", help="text file for the result")
    args = p.parse_args(argv)

    anchor = Path(args.anchor)
    candidates = collect(args.candidates, anchor)
    if not candidates:
        raise SystemExit("No candidate images found.")

    matcher = IndividualBirdMatcher().load()
    out = matcher.compare(
        (anchor.stem, read_image(anchor)),
        [(c.stem, read_image(c)) for c in candidates],
    )

    best = out["best_match"] or "no match"
    lines = [f"Result: {best}",
             f"Threshold: {out['threshold']:.3f} | ratio: {out['ratio']:.2f}",
             "All distances:"]
    lines += [f"  {r['name']}: {r['distance']:.3f}" for r in out["results"]]
    text = "\n".join(lines)
    print(text)

    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
        print("\nSaved to:", args.output)


if __name__ == "__main__":
    main()
