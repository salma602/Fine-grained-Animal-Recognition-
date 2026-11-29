"""Individual test: compare an anchor bird image with N images of unseen bird categories.

    python scripts/individual_test.py --anchor anchor.jpg --candidates unseen_folder/
    python scripts/individual_test.py --anchor anchor.jpg --candidates c1.jpg c2.jpg c3.jpg --output results/

Prints the candidates ranked by cosine similarity and the best match, or
"no match" if no candidate reaches the threshold (models/bird_fewshot_segmentation/threshold.txt,
override with --threshold). With --output it also saves results.json and the segmented birds.

With no arguments it runs the sample images in outputs/segmentation/test_images/.
The logic is in src/recognition/bird_matching.py (shared with the GUI).
"""
import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402

from src.recognition.bird_matching import (  # noqa: E402
    BirdMatcher, list_image_files, load_threshold, read_image,
)

SAMPLE_DIR = PROJECT_ROOT / "outputs" / "segmentation" / "test_images"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--anchor", help="reference image (default: sample anchor.jpg)")
    p.add_argument("--candidates", nargs="+",
                   help="candidate images and/or folders of images (default: sample candidates)")
    p.add_argument("--threshold", type=float, help="similarity threshold (default: threshold.txt)")
    p.add_argument("--output", help="folder for results.json and the segmented images")
    return p.parse_args(argv)


def resolve_inputs(args):
    if args.anchor is None and args.candidates is None:
        print(f"No arguments given: using the sample images in {SAMPLE_DIR}\n")
        anchor = SAMPLE_DIR / "anchor.jpg"
        candidates = [p for p in list_image_files(SAMPLE_DIR) if p.name != "anchor.jpg"]
        return anchor, candidates
    if args.anchor is None or not args.candidates:
        raise SystemExit("Give both --anchor and --candidates (or neither, to run the samples).")

    anchor = Path(args.anchor)
    candidates = []
    for item in args.candidates:
        path = Path(item)
        found = list_image_files(path) if path.is_dir() else [path]
        candidates += [p for p in found if p.resolve() != anchor.resolve()]
    return anchor, candidates


def main(argv=None):
    args = parse_args(argv)
    anchor_path, candidate_paths = resolve_inputs(args)

    if not anchor_path.is_file():
        raise SystemExit(f"Anchor image not found: {anchor_path}")
    if not candidate_paths:
        raise SystemExit("No candidate images found.")

    threshold = args.threshold if args.threshold is not None else load_threshold()
    print(f"Threshold: {threshold:.4f}")
    print("Loading models...")
    matcher = BirdMatcher().load()

    out = matcher.compare(
        (anchor_path.name, read_image(anchor_path)),
        [(p.name, read_image(p)) for p in candidate_paths],
        threshold=threshold,
    )

    print(f"\nAnchor: {anchor_path}")
    print("\n===== Similarity Results =====")
    for rank, item in enumerate(out["results"], start=1):
        print(f"{rank}. {item['name']:<30} similarity={item['similarity']:.4f}  {item['status']}")

    if out["best_match"]:
        print(f"\nBest match: {out['best_match']}")
    else:
        print("\nNo match: the anchor is not similar to any of the given images.")

    if args.output:
        folder = Path(args.output)
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / ("segmented_" + anchor_path.stem + ".png")), out["anchor"]["segmented"])
        for item in out["results"]:
            cv2.imwrite(str(folder / ("segmented_" + Path(item["name"]).stem + ".png")), item["segmented"])
        summary = {
            "anchor": anchor_path.name,
            "threshold": threshold,
            "best_match": out["best_match"],
            "results": [
                {"image": i["name"], "similarity": i["similarity"], "status": i["status"]}
                for i in out["results"]
            ],
        }
        (folder / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved results to: {folder}")

    return out


if __name__ == "__main__":
    main()
