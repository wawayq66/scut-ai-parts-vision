# Evaluation summary

- Ground-truth images: 48
- Evaluable images: 48 (excluded: 0)
- Scenes: 24
- Non-ignored GT objects: 226
- IoU threshold: 0.5

## Image-level decision (FAIL is the positive class)

| TP | FP | FN | TN | Precision | Recall | F1 | Accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 16 | 0 | 0 | 0.667 | 1.000 | 0.800 | 0.667 |

## Per-class detection

| class | TP | FP | FN | support | precision | recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4 | 108 | 12 | 16 | 0.036 | 0.250 | 0.062 |
| 1 | 40 | 7 | 0 | 40 | 0.851 | 1.000 | 0.920 |
| 2 | 1 | 0 | 41 | 42 | 1.000 | 0.024 | 0.047 |
| 3 | 44 | 46 | 0 | 44 | 0.489 | 1.000 | 0.657 |
| 4 | 5 | 1 | 37 | 42 | 0.833 | 0.119 | 0.208 |
| 5 | 38 | 2 | 4 | 42 | 0.950 | 0.905 | 0.927 |

## Count metrics

| class | MAE | exact images | support |
|---:|---:|---:|---:|
| 0 | 2.000 | 0 | 48 |
| 1 | 0.146 | 41 | 48 |
| 2 | 0.854 | 7 | 48 |
| 3 | 0.958 | 6 | 48 |
| 4 | 0.792 | 10 | 48 |
| 5 | 0.125 | 42 | 48 |
| target vector | - | - | 0.042 |

## Key errors

- false_pass_count: 0
- false_fail_count: 16
- non_catalogue_missed_images: 0 []
- pass_with_non_catalogue_images: 0 []
- compliant_false_reject_instances: 45 [{'image_id': 's368_v2_L2.png', 'gt_object_id': 1, 'gt_class_id': 4}, {'image_id': 's369_v1_L1.png', 'gt_object_id': 5, 'gt_class_id': 4}, {'image_id': 's369_v2_L2.png', 'gt_object_id': 5, 'gt_class_id': 4}, {'image_id': 's370_v1_L1.png', 'gt_object_id': 1, 'gt_class_id': 4}, {'image_id': 's370_v2_L2.png', 'gt_object_id': 1, 'gt_class_id': 4}, {'image_id': 's371_v1_L1.png', 'gt_object_id': 4, 'gt_class_id': 4}, {'image_id': 's371_v2_L2.png', 'gt_object_id': 4, 'gt_class_id': 4}, {'image_id': 's372_v1_L1.png', 'gt_object_id': 3, 'gt_class_id': 4}, {'image_id': 's372_v2_L2.png', 'gt_object_id': 3, 'gt_class_id': 4}, {'image_id': 's374_v1_L1.png', 'gt_object_id': 2, 'gt_class_id': 4}]
- per_class_count_errors: {'1': {'images_with_error': 7, 'missing': 0, 'extra': 7}, '2': {'images_with_error': 41, 'missing': 41, 'extra': 0}, '3': {'images_with_error': 42, 'missing': 0, 'extra': 42}, '4': {'images_with_error': 38, 'missing': 37, 'extra': 1}, '5': {'images_with_error': 6, 'missing': 4, 'extra': 2}}
