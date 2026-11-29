"""Integrated test pipeline on a set of (unseen) images.

    python scripts/integrated_test.py --input test_images/ --output results/

For every image it writes into --output:
    <name>.txt               line 1: bird | cat | dog
                             line 2: recognised subclass (bird: from the detected bird crop)
                             line 3: bird only - subclass recognised from the segmented bird
    <name>_detection.png     bird: detection visualisation
    <name>_segmentation.png  bird / cat / dog: multi-class segmentation mask

Flow: classify (bird/cat/dog) -> segmentation (all) -> bird: detection + few-shot on the
crop and on the segmented bird; cat/dog: recogniser on the segmented (default) or original image.

A recogniser whose model file is missing (see bird_recognition / cat_dog_recognition in
config/config.yaml) writes "unknown" and the reason is printed; the other outputs are still produced.
The logic is in src/pipeline/runner.py.
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.runner import build_pipeline, run_folder  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="an image or a folder of images")
    p.add_argument("--output", default=str(PROJECT_ROOT / "outputs" / "integrated_test"),
                   help="output folder (default: outputs/integrated_test)")
    p.add_argument("--cat-dog-input", choices=["segmented", "original"], default=None,
                   help="image fed to the cat/dog recogniser (default: cat_dog_recognition.input in config)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config()
    cat_dog_input = args.cat_dog_input or cfg["cat_dog_recognition"].get("input", "segmented")

    print("Loading models...")
    pipeline = build_pipeline(cfg)
    for name, rec in list(pipeline.bird_recognizers.items()) + [("cat/dog", pipeline.cat_dog_recognizer)]:
        if hasattr(rec, "reason"):
            print(f"  WARNING: {rec.reason}")

    results = run_folder(pipeline, args.input, args.output, cat_dog_input)
    failed = sum(1 for lines in results.values() if lines is None)
    print(f"\nDone: {len(results) - failed}/{len(results)} images processed. Output: {args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
