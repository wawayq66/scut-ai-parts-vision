# 华南理工大学人工智能大作业 · 机械零件视觉检测与相机测量

Group 03 开发的台架式检验系统。工业相机俯拍零件，检测 M4×25、M5×10、M4×10 螺钉、M4 六角螺母和 M5 平垫圈。先独立检测和计数，再逐类核对订单。数量不符或检出目录外零件时判 FAIL。

[中文答辩稿](Group03_Final/Group03_CN.pdf) · [现场操作](docs/STAGE3_RUNBOOK.md) · [正式对比](runs/stage3_h1_holdout_official/comparison.md) · [同图复测](runs/stage3_h1_holdout_retest/comparison.md)

## 复现第 5 格正式实验

仓库包含两套检测权重和 24 个场景的正常光、弱光配对图，共 48 张、226 个真值框。使用 Python 3.10，默认配置使用 GPU 0。RTX 5070 Ti 的 CUDA 安装命令见 requirements.txt。以下命令在仓库根目录执行，无需连接相机。

~~~powershell
python -m pip install -r requirements.txt
python tests/smoke_test.py
python -m unittest discover -s tests -p "*_test.py"
$set = "data/stage3/test/h1_holdout"
python predict.py --input_dir "$set/images" --model final --output_dir runs/replay --counts_file "$set/annotations/expected_counts.json"
python eval/evaluate.py --predictions runs/replay --ground-truth "$set/annotations" --counts-file "$set/annotations/expected_counts.json" --out reports/replay
~~~

对照实验将 final 换成 baseline1，并为两条命令指定独立的预测和报告目录。仅复核历史指标时，可直接将评估命令中的 runs/replay 换成 runs/stage3_h1_holdout_official/final。

| 第 5 格正式结果 | 判定正确 | 五类计数全对 | 总件数正确 | 非标定位并拒识 | 错误放行 | 错误拒绝 |
|---|---:|---:|---:|---:|---:|---:|
| baseline1 |32/48|2/48|0/48|4/16|0/32|16/16|
| final |37/48|23/48|47/48|15/16|0/32|11/16|

总数正确仍可能分错规格。M4×10 仅正确匹配 20/44，是误差的主要来源。六种非标类型在训练中都出现过，结果不能外推到任意未知零件。

## 流程与工程改进

1. **采集与标注**。按物理场景划分数据，同场景的光照变体留在同一分区。用 tools/propose.py 生成候选框，人工复核后用 tools/check_dataset.py 校验，再用 train/export_yolo.py 导出。完整训练原图与中间导出留在本机，仓库侧重推理和评估。
2. **标定与测量**。按机械档位保存 ArUco 平面映射，在标定区域内将轮廓投影到毫米坐标，复核螺钉总长与头下长度。第 12 格用 9 个标记和板面轮廓确定约 174 × 120 mm 的区域。约 0.28 mm 是板内拟合检查残差，不能作为零件测量精度承诺。
3. **弱光与重复检测**。第 5 格按区域亮度 P90 触发整图增益，最多放大 4 倍。V2 检测后复核长度并合并重复框。权重、阈值与后处理一起改变，表中提升属于组合效果。详见 [参数](configs/stage3.yaml) 和 [决策记录](review/decision_final.md)。
4. **演示版复核**。增加短螺钉头宽、垫圈直径和漏检前景检查。仅用头宽规则在原图回放中出现 1 次错误放行，完整演示版回放为 0 次，判定正确 45/48，5 帧提示复核。这是同图诊断，仍需新场景验证。

## 现场与产物

安装海康 MVS 并确认相机取流后，运行 tools/start_step12.cmd。设备、焦距或机位改变后用 tools/calibrate_step12.py 重标定。第 5 格演示用 tools/start_stage3_demo.cmd。演示版与正式批处理的参数不同。

- [正式输出](runs/stage3_h1_holdout_official/final) 中 images.csv 保存判定，objects.csv 保存框与分数，counts.csv 保存数量差，measurements.json 保存尺寸复核记录。
- [现场计时](runs/stage3_unified_demo/recording_20261213T071602Z/live_timing_summary.csv) 覆盖第 5 格演示的 2,452 帧，中位耗时 85.7 ms，P95 为 134.3 ms。
- [标注规范](docs/标注规范.md) 和 [台架清单](docs/台架搭建与采购清单.md) 供重建实验参考。历史文档中提及的其他阶段数据、个人报告、视频、备用模型与打包文件未纳入仓库。
