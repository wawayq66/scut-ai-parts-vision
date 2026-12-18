# Position 5 holdout retest

The retest used all 48 original images from 24 layouts, the original order vectors and the original 226 reviewed boxes. The input audit checked 115 hashes. The frozen arm reproduced all three prediction CSVs byte for byte. No weights or thresholds were fitted on these images. This is a retrospective diagnostic on the formal set.

The first three arms share the frozen Position 5 calibration, ROI and detections. The gated arm uses the original P90 threshold of 200 on the raw ROI. The reviewed head-width arm uses the detector-prepared image and the existing one-pixel change margin. The recorded demonstration arm uses the field calibration, washer diameter and uncovered-foreground checks with the recorded 18 mm² threshold.

| System | Original M4 × 10 errors corrected, normal / weak | New short-screw errors | Exact five-class counts | Correct verdicts | False passes | Review frames |
|---|---:|---:|---:|---:|---:|---:|
| Frozen final | 0/9 / 0/15 | 0 | 23/48 | 37/48 | 0 | 0 |
| Gated head width | 9/9 / 0/15 | 1 | 31/48 | 40/48 | 0 | 0 |
| Reviewed head width alone | 7/9 / 14/15 | 2 | 44/48 | 44/48 | 1 | 2 |
| Recorded demonstration configuration | 8/9 / 13/15 | 2 | 44/48 | 45/48 | 0 | 5 |

All four arms correctly matched 15 of 16 non-catalogue items. The detector missed the weak-light M4 × 32 in `s384_v2_L2.png`. The frozen run rejected the image because the catalogue counts disagreed with the order. The head-width-only arm corrected the counts, so that arm incorrectly passed the image. The complete demonstration configuration returned FAIL / REVIEW after flagging an uncovered contour. The normal-light compliant M4 × 25 in `s368_v1_L1.png` remained incorrectly labelled non-catalogue in all four arms.

The [object trace](short_screw_object_trace.csv) pairs labels to detections by location with one-to-one IoU ≥ 0.50, independently of class. The first three arms share the same box matches. The complete configuration is matched separately. Image and per-class metrics use the project evaluator. See [machine-readable results](comparison.json) and each arm's CSVs, measurement log and run configuration. The original formal comparison remains in [the frozen archive](../stage3_h1_holdout_official/comparison.md).
