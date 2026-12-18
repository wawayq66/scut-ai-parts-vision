"""Write baseline1 rectangle proposals beside images for X-AnyLabeling."""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backends.yolo import YoloBackend
from src.catalog import load_catalog
from src.imaging import imread_unicode, list_images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--weights", type=Path, default=ROOT / "models/baseline1.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.17)
    parser.add_argument("--blank", action="store_true", help="create empty JSONs for independent test annotation")
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error("confidence must be within (0, 1]")
    images = list_images(args.images)
    if not images or len({path.stem for path in images}) != len(images):
        parser.error("provide a non-empty directory of images with unique stems")
    pending = [path for path in images if not path.with_suffix(".json").exists()]
    if not pending:
        print("All label files already exist.")
        return
    catalog = load_catalog(ROOT / "configs/class_catalog.yaml")
    names = {i: value["class_name"] for i, value in catalog["_classes_by_id"].items()}
    backend = None
    if not args.blank:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        config["inference"].update(conf_threshold=args.conf, class_conf={}, device=args.device)
        backend = YoloBackend(catalog, {**config, "weights": str(args.weights)})
    for path in pending:
        image = imread_unicode(path)
        if image is None:
            parser.exit(1, f"Unreadable image: {path}\n")
        shapes = []
        proposals = backend.infer(image, path.name, {}).detections if backend else []
        for det in proposals:
            shapes.append({
                "label": names[det.class_id],
                "points": [[det.xmin, det.ymin], [det.xmax, det.ymin],
                           [det.xmax, det.ymax], [det.xmin, det.ymax]],
                "group_id": None, "description": "", "difficult": False,
                "shape_type": "rectangle", "flags": {},
                "score": det.score,
            })
        label = {"version": "2.5.0", "flags": {}, "shapes": shapes,
                 "imagePath": path.name, "imageData": None,
                 "imageHeight": image.shape[0], "imageWidth": image.shape[1]}
        try:
            with path.with_suffix(".json").open("x", encoding="utf-8") as fh:
                json.dump(label, fh, ensure_ascii=False, indent=2)
        except FileExistsError:
            continue
        print(f"{path.name}: {len(shapes)} proposals")
    classes = args.images / "classes.txt"
    if not classes.exists():
        classes.write_text("\n".join(names[i] for i in sorted(names)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
