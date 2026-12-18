#!/usr/bin/env python
"""Turn the collection matrix into a scene-by-scene shot list.

`docs/采集场景矩阵.md` says *what kinds* of scenes to collect. This turns that
into 80 concrete rows: which parts, how many of each, what `expected_counts` to
use, and which lighting condition. The person at the rig stops designing and
starts executing, and the resulting counts are fixed *before* anyone sees a
model result.

Outputs
-------
    data/scene_plan.csv                      one row per scene, the shot list
    data/expected_counts_scene_train.json    for train + val scenes
    data/expected_counts_scene_test.json     for held-out scenes (freeze before shooting)

The per-image file that `predict.py` and `check_dataset.py` take is derived from
these by `tools/make_counts.py`, once the images exist.

Scene numbering
---------------
    s001-s050   train / val, every 5th scene is validation
    s051-s080   held-out test

Splits are per scene, never per frame, so a scene's lighting variants can never
straddle a boundary.

    python tools/plan_scenes.py --out data
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

CLASSES = (1, 2, 3, 4, 5)
CLASS_NAMES = {1: "long_screw", 2: "thick_screw", 3: "thin_screw", 4: "hex_nut", 5: "flat_washer"}

# Non-catalogue variants. The two groups must stay physically separated: the
# dev group may appear in training, the novel group may only appear in test.
NONCAT_DEV = ["M4x40", "M5x20", "M6nut", "M6washer", "M4spring"]
NONCAT_NOVEL = ["M3x20", "M4x30", "M6x16", "M4countersunk", "M5nut", "M4washer",
                "wingnut", "nylonwasher"]

# group -> (number of scenes, purpose, is_fail)
TRAIN_GROUPS = [
    ("T1", 18, "五类齐全、数量全对", False),
    ("T2", 6, "缺失（期望多于实际）", True),
    ("T3", 5, "多余（期望少于实际）", True),
    ("T4", 4, "意外出现（期望为 0 但实际有）", True),
    ("T5", 12, "五类全对 + 少量开发可见非目录", True),
    ("T6", 2, "只有非目录零件", True),
    ("T7", 3, "空场景", False),
]

TEST_GROUPS = [
    ("E1", 8, "五类齐全、数量全对 -> PASS", False),
    ("E2", 3, "空场景 -> PASS", False),
    ("E3", 4, "临界合规尺寸 -> PASS", False),
    ("E4", 4, "缺失 -> FAIL", True),
    ("E5", 3, "多余 / 意外出现 -> FAIL", True),
    ("E6", 6, "五类全对 + 额外非目录 -> FAIL", True),
    ("E7", 2, "只有非目录 -> FAIL", True),
]


def base_counts(rng, lo, hi):
    return [rng.randint(lo, hi) for _ in range(5)]


def compose(group, rng, allow_dev_in_test):
    """Return (actual per-class counts, expected counts, noncat list, note)."""
    actual = [0] * 5
    expected = [0] * 5
    noncat: list[str] = []
    note = ""

    if group in ("T7", "E2"):
        note = "空台面，不放任何零件"
    elif group in ("T6", "E7"):
        pool = NONCAT_DEV if group == "T6" else NONCAT_NOVEL
        noncat = [rng.choice(pool) for _ in range(rng.randint(2, 3))]
        note = "台面只有非目录零件，五类目标全部为 0"
    elif group in ("T1", "E1", "E3"):
        actual = base_counts(rng, 2, 4) if group != "E3" else base_counts(rng, 3, 5)
        expected = list(actual)
        if group == "E3":
            note = "从库存中挑选实测长度最接近公差带边缘的零件，卡尺值记入 notes.csv"
    elif group in ("T2", "E4"):
        actual = base_counts(rng, 2, 4) if group != "E4" else base_counts(rng, 3, 5)
        expected = list(actual)
        room = [i for i in range(5) if 0 < actual[i] < 5]
        c = rng.choice(room or [i for i in range(5) if actual[i] > 0])
        expected[c] = min(5, expected[c] + rng.choice([1, 2]))
        if expected[c] == actual[c]:  # already at the cap; fall back to a count error
            c = rng.choice([i for i in range(5) if actual[i] > 0])
            expected[c] = max(0, expected[c] - 1)
        note = f"期望 {CLASS_NAMES[c + 1]} 不等于实际，制造数量不符"
    elif group in ("T3",):
        actual = base_counts(rng, 2, 4)
        expected = list(actual)
        c = rng.choice([i for i in range(5) if actual[i] > 0])
        expected[c] = max(0, expected[c] - rng.choice([1, 2]))
        note = f"期望 {CLASS_NAMES[c + 1]} 少于实际，制造多余"
    elif group in ("T4", "E5"):
        actual = base_counts(rng, 2, 4) if group != "E5" else base_counts(rng, 3, 5)
        expected = list(actual)
        if group == "E5" and rng.random() < 0.5:
            c = rng.choice([i for i in range(5) if actual[i] > 0])
            expected[c] = max(0, expected[c] - 1)
            note = f"期望 {CLASS_NAMES[c + 1]} 少于实际，制造多余"
        else:
            c = rng.choice(list(range(5)))
            expected[c] = 0
            note = f"{CLASS_NAMES[c + 1]} 期望为 0 但台面有 {actual[c]} 件，制造意外出现"
    elif group in ("T5",):
        actual = base_counts(rng, 2, 4)
        expected = list(actual)
        noncat = [rng.choice(NONCAT_DEV) for _ in range(rng.randint(2, 3))]
        note = "五类计数全对，混入开发可见组的非目录变体"
    elif group in ("E6",):
        actual = base_counts(rng, 3, 5)
        expected = list(actual)
        pool = NONCAT_NOVEL if allow_dev_in_test else NONCAT_DEV
        noncat = [rng.choice(pool) for _ in range(rng.randint(2, 3))]
        note = ("五类计数全对，额外出现从未见过的非目录变体"
                if allow_dev_in_test else "五类计数全对，额外出现开发阶段见过的非目录变体")
    else:
        raise ValueError(group)

    return actual, expected, noncat, note


def assign_views(rng, scene_num, split):
    """Primary view is always L1; a difficulty variant is a paired second view."""
    views = ["L1"]
    if scene_num % 5 == 0:
        views.append("L3")
    if scene_num % 7 == 3:
        views.append("GLARE")
    return "+".join(views)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data")
    p.add_argument("--seed", type=int, default=20261113)
    args = p.parse_args(argv)

    rng = random.Random(args.seed)
    rows = []
    scene_num = 0

    def emit(split, group, purpose, is_fail):
        nonlocal scene_num
        scene_num += 1
        scene_id = f"s{scene_num:03d}"
        allow_novel = split == "test"
        allow_dev = True
        actual, expected, noncat, note = compose(group, rng, allow_dev_in_test=(allow_dev and allow_novel))
        rows.append(
            dict(
                scene_id=scene_id,
                split=split,
                group=group,
                purpose=purpose,
                gold_label="FAIL" if is_fail else "PASS",
                **{f"actual_{c}": actual[c - 1] for c in CLASSES},
                **{f"expected_{c}": expected[c - 1] for c in CLASSES},
                noncat_parts=";".join(noncat) if noncat else "",
                noncat_count=len(noncat),
                views=assign_views(rng, scene_num, split),
                note=note,
            )
        )

    for group, n, purpose, is_fail in TRAIN_GROUPS:
        for _ in range(n):
            split = "val" if (scene_num + 1) % 5 == 0 else "train"
            emit(split, group, purpose, is_fail)

    for group, n, purpose, is_fail in TEST_GROUPS:
        for _ in range(n):
            emit("test", group, purpose, is_fail)

    # E6 alternates between the novel and the dev non-catalogue groups so both
    # can be reported separately.
    seen = 0
    for row in rows:
        if row["group"] == "E6":
            seen += 1
            if seen > 4:
                pool = NONCAT_DEV
                n = 2
                row["noncat_parts"] = ";".join(rng.choice(pool) for _ in range(n))
                row["noncat_count"] = n
                row["note"] = "五类计数全对，额外出现开发阶段见过的非目录变体"

    # Every planned label must follow the same PASS/FAIL rule the evaluator uses.
    for row in rows:
        act = {c: row[f"actual_{c}"] for c in CLASSES}
        exp = {c: row[f"expected_{c}"] for c in CLASSES}
        derived = "FAIL" if row["noncat_count"] > 0 or any(act[c] != exp[c] for c in CLASSES) else "PASS"
        if derived != row["gold_label"]:
            raise SystemExit(
                f"{row['scene_id']} ({row['group']}): plan says {row['gold_label']} "
                f"but counts derive to {derived} — check the composition rule"
            )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    plan_path = out / "scene_plan.csv"
    with open(plan_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # Scene-level truth. The per-image file that `predict.py` takes is derived
    # later by `tools/make_counts.py`, once the images actually exist.
    for name, splits in (("expected_counts_scene_train.json", {"train", "val"}),
                         ("expected_counts_scene_test.json", {"test"})):
        payload = [
            {"image_id": row["scene_id"], "expected_counts":
             {str(c): int(row[f"expected_{c}"]) for c in CLASSES}}
            for row in rows if row["split"] in splits
        ]
        (out / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Summary
    per_class = {c: sum(r[f"actual_{c}"] for r in rows) for c in CLASSES}
    per_class_test = {c: sum(r[f"actual_{c}"] for r in rows if r["split"] == "test") for c in CLASSES}
    dev = sum(1 for r in rows if r["split"] != "test"
              for v in r["noncat_parts"].split(";") if v)
    novel = sum(1 for r in rows if r["split"] == "test"
                for v in r["noncat_parts"].split(";") if v)
    labels = {s: sum(1 for r in rows if r["split"] == s and r["gold_label"] == "PASS")
              for s in ("train", "val", "test")}

    print(f"{len(rows)} scenes -> {plan_path}")
    print(f"train={labels['train']} val={sum(1 for r in rows if r['split']=='val')} "
          f"test={sum(1 for r in rows if r['split']=='test')}")
    print(f"test gold labels: PASS={labels['test']}, "
          f"FAIL={sum(1 for r in rows if r['split']=='test') - labels['test']}")
    print(f"target instances  all={per_class}")
    print(f"target instances  test={per_class_test}")
    print(f"non-catalogue instances: dev(train+val)={dev}  novel(test)={novel}")
    print(f"scenes with a difficulty variant: "
          f"{sum(1 for r in rows if '+' in r['views'])}")


if __name__ == "__main__":
    main()
