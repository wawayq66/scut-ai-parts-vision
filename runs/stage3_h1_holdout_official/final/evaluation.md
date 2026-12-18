# Evaluation summary

- Ground-truth images: 48
- Evaluable images: 48 (excluded: 0)
- Scenes: 24
- Non-ignored GT objects: 226
- IoU threshold: 0.5

## Image-level decision (FAIL is the positive class)

| TP | FP | FN | TN | Precision | Recall | F1 | Accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 11 | 0 | 5 | 0.744 | 1.000 | 0.853 | 0.771 |

## Per-class detection

| class | TP | FP | FN | support | precision | recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 15 | 1 | 1 | 16 | 0.938 | 0.938 | 0.938 |
| 1 | 39 | 0 | 1 | 40 | 1.000 | 0.975 | 0.987 |
| 2 | 42 | 24 | 0 | 42 | 0.636 | 1.000 | 0.778 |
| 3 | 20 | 0 | 24 | 44 | 1.000 | 0.455 | 0.625 |
| 4 | 42 | 0 | 0 | 42 | 1.000 | 1.000 | 1.000 |
| 5 | 42 | 0 | 0 | 42 | 1.000 | 1.000 | 1.000 |

## Count metrics

| class | MAE | exact images | support |
|---:|---:|---:|---:|
| 0 | 0.042 | 46 | 48 |
| 1 | 0.021 | 47 | 48 |
| 2 | 0.500 | 24 | 48 |
| 3 | 0.500 | 24 | 48 |
| 4 | 0.000 | 48 | 48 |
| 5 | 0.000 | 48 | 48 |
| target vector | - | - | 0.479 |

## Key errors

- false_pass_count: 0
- false_fail_count: 11
- non_catalogue_missed_images: 1 ['s384_v2_L2.png']
- pass_with_non_catalogue_images: 0 []
- compliant_false_reject_instances: 1 [{'image_id': 's368_v1_L1.png', 'gt_object_id': 2, 'gt_class_id': 1}]
- per_class_count_errors: {'1': {'images_with_error': 1, 'missing': 1, 'extra': 0}, '2': {'images_with_error': 24, 'missing': 0, 'extra': 24}, '3': {'images_with_error': 24, 'missing': 24, 'extra': 0}, '4': {'images_with_error': 0, 'missing': 0, 'extra': 0}, '5': {'images_with_error': 0, 'missing': 0, 'extra': 0}}
