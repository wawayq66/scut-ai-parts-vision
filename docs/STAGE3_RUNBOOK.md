# 第三阶段实操与验收｜12 月 13 日提交

## 第 12 格实测（12 月 16 日更新）

第 12 格视野比第 3、5、7 格大。已用 9 个 ArUco 标记重新拟合平面，并按整块 180 × 134 mm 打印板的轮廓取得覆盖区。当前 ROI 为 `[320, 317, 995, 800]` 像素，约 174 × 120 mm，大于第 5 格的约 146 × 105 mm。板内检查残差约 0.28 mm。

1. 台架放第 12 格，正常光，确认对焦。实测前**不需要**先摆标定板，启动窗口后直接检测。
2. 双击 `tools/start_step12.cmd`，或运行：

```powershell
python tools/live_stage3_bench.py --reviewed --step 12 --height-profiles calib/step12/profiles.json --out runs/step12_live
```

3. 需要重标定时，把标定板平放并调好焦，从项目目录运行 `python tools/calibrate_step12.py`，等提示后按 `Enter` 保存。脚本会保存新板图与平面映射，更新 `calib/step12/profiles.json`，并继续按板面轮廓取最大矩形 ROI；之后重新启动实测窗口。
4. 第 12 格实时窗口固定使用该档。`F` 仍可手动做一次标定板核验，但它不是启动检测的前置步骤；`1` / `4`、`Tab`、`+/-`、`S`、`Q` 的用途不变。

## 现场展示流程

在三档历史流程中，在 Windows 双击 `tools/start_stage3_demo.cmd` 可以从第 5 格启动，也可以用以下命令。

```powershell
python tools/live_stage3_bench.py --step 5 --reviewed
```

界面按目录型号显示五类标准件：`M4 x 25`、`M5 x 10`、`M4 x 10`、`M4 hex nut`、`M5 flat washer`。右侧用 `FOUND / TARGET / DIFF` 显示实测、期望和差值，`Non-catalogue` 表示目录外零件。内部类别 ID 和 CSV 字段沿用提交定义。

现场界面的 `1` 使用冻结的第二阶段 YOLO 权重，保留整帧检测输出，所以台架有时会在绿框外被误识别。`4` 使用第三阶段 V2 权重与统一复核流程，只统计框中心在当前档位 ROI 内的检测。录像中的两种设置与现场按键对应。

1. 台架放在第 5 格，开正常光，把 ArUco 板平放。实时窗口会检查对焦和该档已有标定。提示通过后按 `Enter` 保存核验，再拿走标定板。
2. 绿框内摆五种标准件各一件。默认期望每类各一件。用 `Tab` 选类、`+` / `-` 改期望数量。先看 `4` 的复核结果，用 `1` 切到阶段二基线，在相同摆放下比较。
3. 切回 `4`，摆一粗一细，或加入超长螺钉、M6 垫圈，显示分类、尺寸和非标判定。保持零件不动，只调暗灯。画面会自动提亮，检测和尺寸都用这张处理后的画面。界面右侧 `HW` 和 `OD` 分别显示头宽和外径通过数与尝试数。
4. 换高度时把台架移到第 3、5 或 7 格，再按对应数字。顶部应显示 `STEP 3 H0`、`STEP 5 H1` 或 `STEP 7 H2`。恢复正常光并放平标定板，等界面提示 `ENTER to confirm`，按下回车后取板开始检测。软件按机械档位加载各自的毫米映射和 ROI，换档时请让屏幕档位与实物位置一致。选择正确档位能减少投影尺寸换算误差。若镜头或相机固定方式有变，先复核现有标定。`F` 可重验当前档位，`S` 保存原图、带框结果和含档位及标定校验和的 JSON，`Q` 退出。

三档使用同一条检测流水线，每档加载自己的像素到台面毫米映射和检测区。亮度监测逐帧计算增益，正常光增益为 1。长度、头宽、外径在各自适用的零件上尝试测量，清晰、稳定的结果才会改判。头宽改类应另外留出该物件所在位置约一像素的毫米余量。边界附近、有明显轮廓歧义或量值不稳定时提示 `FAIL / REVIEW`。外缘拟合通过且外径达到 11.2395 mm 的垫圈候选会改判为非标。

处理后的图也用于检查检测区内的独立前景轮廓。如果清晰轮廓没有被检测框覆盖，橙框以 `UNMATCHED` 标出待核验区域，整图显示 `FAIL / REVIEW`。实机演示的最小轮廓面积默认是 18 mm²，可通过 `--review-min-area-mm2` 调整。正式结果和存档回放沿用原设置。尺寸量测不确定时，目标框仍单独标 `REVIEW`。相机断帧时界面显示 `NO CAMERA FRAME`，保留上一帧并暂停更新计数，恢复后继续检测。

使用 `python tools/evaluate_stage3_reviewed.py` 复跑三档两种光照的同图对照，输出到 `runs/stage3_unified_demo/`。前一版的回放和弱光头宽探索仍在 `runs/stage3_reviewed_demo/`。正式 48 张留出集结果使用其原有冻结版本。

## 当前第 5 格实时检验

台架保持在第 5 格并确认对焦。当前版本使用该格的 ArUco 平面标定。按 `1` 切到阶段二提交的 `baseline1`，按 `4` 切到 `final`。绿色框标出第 5 格检测范围，摆放时整件置于框内。

```powershell
python tools/live.py --kind genicam --model baseline1 --counts 1=1,2=1,3=1,4=1,5=1 --timing-csv reports/stage3_h1_live_timing.csv
```

正式采集前冻结 `models/baseline1.pt`、`models/final.pt`、`configs/stage3.yaml` 和第 5 格标定。现有第 5、7 格成对图用于开发和回归。新场景用新编号，正常光与弱光保留同一场景 ID，由同一份实物清单和逐件真值标注评估两套系统。

长螺钉的头下长度超过 28.5 mm 且总长达到 30.0 mm 时记为非标。头下长度无法量稳时，总长达到 32.0 mm 即可判为明显超长，总长在 30.0–32.0 mm 之间则提示复核。这些是第 5 格的试验判定阈值。

粗、细短螺钉也量整件总长。总长达到 16.0 mm 且不足 24.0 mm，落在标准短、长螺钉之间，判为非标。短螺钉候选若达到 14.0 mm 且不足 16.0 mm，或接近标准长螺钉总长，则提示复核。头下长度能稳定提取时同时显示。标准螺钉之间以及与非标框高度重叠的重复检测，按 IoU 阈值 0.85 合并后只计一次。

## 12 月 10 日的三档激光标定方案

1. 把相机与测距仪固定在同一升降架上。H0 选正常工作档，H1 和 H2 分别比 H0 高 5 mm 和 10 mm。激光打在空白检测面，连续读三次并记中位值，保留档位和实际读数。相机与检测面尽量平行，锁定焦距、对焦、分辨率和灯光。测试取流时用 `--kind genicam`，相机不可用时程序会明确报错。
2. 用哑光纸原尺寸打印 [stage3_checkerboard.svg](../calib/stage3_checkerboard.svg)，关闭「适合纸张」。该图有 10×8 个**内角点**。用尺或卡尺量多格总长再除格数，分别检查横纵方向。把标定板与检测面贴平，画出位置，升降时保持原位。拍标定图时让激光点离开标定图案，关闭持续光点后拍照。棋盘格覆盖不到的边缘留作禁放区。
3. 运行取流检查，并在每档按空格拍一张。以下是 PowerShell 命令，变量值使用当场读数和实测棋盘格间距。

```powershell
python tools/camera_check.py --kind genicam --frames 10
$pitch = Read-Host '每格实测毫米'
$H0 = Read-Host 'H0 实测激光读数 mm'
python tools/calibrate_heights.py --laser-mm $H0 --pitch-mm $pitch --columns 10 --rows 8
# 现在将装置升到 H1，再读数并拍照
$H1 = Read-Host 'H1 实测激光读数 mm'
python tools/calibrate_heights.py --laser-mm $H1 --pitch-mm $pitch --columns 10 --rows 8
# 现在将装置升到 H2，再读数并拍照
$H2 = Read-Host 'H2 实测激光读数 mm'
python tools/calibrate_heights.py --laser-mm $H2 --pitch-mm $pitch --columns 10 --rows 8
python tools/live.py --kind genicam --model final --final-weights models/baseline1.pt --calibration calib/stage3.json --laser-mm $H2
```

窗口按 `h` 后输入激光毫米读数并回车，每次换档都更新。按 `1` 切换冻结基线，按 `4` 切回第三阶段。Tab 切换期望数量编辑项，`+` / `-` 改数量，`s` 保留截图与逐件测量。先只放一粗一细两颗螺钉，拍完再把两颗旋转约 45° 重测。对照卡尺读数，同时观察杆径差、头下长度和是否出现 `review`。确认可行后再采整批数据。

棋盘角点拟合残差用于发现标定问题。相邻有效档之间插值，超出标定范围或零件轮廓超出有效区域时停报尺寸。相机、激光支架、焦距、分辨率或桌面倾角改变后重新标定。更换档位若读数波动导致落在标定范围外，以实测方法复核读数和装置，演示优先选中间档。

## 采集｜按实物盒和场景单摆放

| 放置区域 | 备件 | 用途 |
|---|---|---|
| 标准件盒 | M4×25、M5×10、M4×10 同系列杯头/盘头机螺钉各 3 件，M4 六角螺母和课程目录的 M5 平垫圈各 3 件 | 各组都用。对照课程原图核对头型与垫圈实测尺寸，提前给粗细螺钉分袋 |
| A 盒 | M4×40、M5×20、M6 六角螺母、M6 平垫圈、M4 弹簧垫圈各 2 件 | 训练、验证可用，在标注描述中填写 `M4x40`、`M5x20`、`M6nut`、`M6washer`、`M4spring` |
| B 盒 | M4×30、M4 平垫圈、M5 六角螺母、M3×20 各 2 件 | 新留出测试专用。标注描述分别填 `M4x30`、`M4washer`、`M5nut`、`M3x20` |
| 标定与质检 | 卡尺、棋盘格、样品编号贴纸、哑光白检测面 | 用卡尺核对零件实际尺寸，将各型号独立分袋。贴纸放在检验区外 |

[场景单](../data/scene_plan_stage3.csv) 共 60 个独立摆放，s301–s332 训练，s333–s342 验证，s343–s360 留出测试。每行给出实际物料、期望数量、档位和摆放动作。测试三组各 6 场，分别为常态 `NORMAL`、高档及视野变化 `HEIGHT`、相似尺寸及邻近摆放 `SIZE`。训练和测试重新摆放。相关连拍与同一摆放的任何变体归入原场景。每组标准件可用不同实物并记编号，B 盒由负责测试的人保管。

每次先对照场景单逐件放置。螺钉卧放，螺母和垫圈平放，完好轮廓之间留出可见间隙，特别留意粗细件有无互换。出现硬阴影、眩光、粘连、截断或移动模糊，保存质检备注并重拍。若库存与场景单不符，由组内在冻结前统一修订对应摆放和测试计数。

```powershell
# s301 分配 H0。其它场景使用表中档位与该档的当场激光读数
python tools/capture.py --kind genicam --plan data/scene_plan_stage3.csv --scene s301 --out data/stage3/dev --laser-mm $H0 --exposure-us 1900
# s343 为留出测试的第一个场景
python tools/capture.py --kind genicam --plan data/scene_plan_stage3.csv --scene s343 --out data/stage3/test --laser-mm $H0 --exposure-us 1900
```

每次按空格保存原分辨率 PNG。预览的轮廓提议计数用于提示质检，人工以实际零件为准。建议做第一张质检后统一确定曝光，随后标定、采集和实时共用固定设置。若用相机软件取流，先校验原分辨率并为每张测试图记录激光毫米值，批处理按文件名查 `laser_mm.json`。

## 预打标 → 逐图复核 → 训练

```powershell
python tools/prelabel_stage3.py --images data/stage3/dev/images
python tools/prelabel_stage3.py --blank --images data/stage3/test/images
```

用 X-AnyLabeling 打开两组图片文件夹。开发集的预框是旧模型建议，逐图检查类别、漏框、重框和四边，特别用实物清单复核粗细螺钉、螺母和非目录件。留出集从空标注开始独立画框，然后复核。框紧贴零件可见外边缘，阴影不入框。类别仅用 `non_catalogue`、`long_screw`、`thick_screw`、`thin_screw`、`hex_nut`、`flat_washer`。为每个非目录框的 **Description** 填 A/B 盒表中的型号代号。保存所有 JSON。标注人将亲自核对的图像文件名逐行写入各组 `reviewed.txt`，包括确认空台面的图。复核人再抽看粗细件和全部非目录框。

```powershell
python tools/import_xanylabeling.py --images data/stage3/dev/images --labels data/stage3/dev/images --format json --plan data/scene_plan_stage3.csv --reviewed data/stage3/dev/reviewed.txt --out data/stage3/gt_dev
python tools/import_xanylabeling.py --images data/stage3/test/images --labels data/stage3/test/images --format json --plan data/scene_plan_stage3.csv --reviewed data/stage3/test/reviewed.txt --out data/stage3/gt_test
python tools/make_counts.py --plan data/scene_plan_stage3.csv --images data/stage3/test/images --split test --out data/stage3/test_expected.json
python train/export_yolo.py --gt data/stage3/gt_dev --images data/stage3/dev/images --splits train,val --out data/stage3/yolo
python -c "from ultralytics import YOLO; YOLO('models/baseline1.pt').train(data='data/stage3/yolo/data.yaml',epochs=45,patience=12,imgsz=1024,batch=4,device=0,workers=0,seed=3,project='runs/stage3',name='clean_rig')"
Copy-Item runs/stage3/clean_rig/weights/best.pt models/final.pt
```

每个命令成功后再继续。先对照数目检查 32/10/18 个场景，在全部留出图复核完成后才出测试成绩。重复训练时注意 Ultralytics 实际写入的运行目录。最终权重仍由验证集选择；冻结后保留新旧权重与配置、数据清单、运行日志和校验和。阶段 2 权重原样保留。

## 尺寸如何得到、怎样验证

| 指标 | 实现与卡尺对照 |
|---|---|
| 杯头轴向长度 / 横向宽度 | 轮廓沿螺钉轴采样。宽头到细杆的横截面突变定位肩线，分别取头部沿轴长度及横向宽度 |
| 螺杆长度 / 直径 | 肩线到螺钉尖端的轴向长度。用螺纹主体的截面宽度估计外径，卡尺夹螺纹大径，避免夹到倒角 |
| 垫圈内外径 | 提取外轮廓与内孔轮廓，对两者拟合椭圆。偏心或明显非圆会提示复核 |
| 六角螺母 | 校验六边形与内孔，量两平行边之间的对边宽 |

激光读数索引每档的图像到检测面的映射，相机与激光测距仪之间的固定轴向偏置由实拍标定吸收。算法借鉴 Otsu 的灰度直方图阈值法，在 YOLO 框内求初始阈值，再以三档阈值检查几何量对轮廓变化是否敏感。Zhang 的平面靶标工作支持从已知共面点估计平面投影关系的思路。本项目每档拟合工作面单应矩阵，棋盘格残差过大时退回检查光学和摆放。

精度验收请用卡尺测独立样品，至少五类各一件，每件在三档各拍两个不同朝向或位置。保留每件尺寸值、原图及测量日志。量值对齐后，填 CSV 表头 `image_id,part_id,detection_id,dimension,caliper_mm,rig_setting`。 `detection_id` 用批处理 `objects.csv` 中对应同一物件的编号，漏检留空；即使量不出来也保留该行。维度用 `head_length`、`head_width`、`shank_length`、`shank_diameter`、`overall_length`、`outer_diameter`、`inner_diameter`、`across_flats`。

先用开发验收图确定复核设置。单独放入一个目录，给每张图填写期望数量和激光读数，复制 `configs/stage3.yaml` 为 `configs/stage3_metric_val.yaml`，把 `heights_file` 指向开发验收图的读数表。将这批图的预测输出到 `runs/stage3_metric_val`，使验收图与正式留出测试保持独立。

```powershell
python predict.py --input_dir data/stage3/metric_val/images --model final --config configs/stage3_metric_val.yaml --output_dir runs/stage3_metric_val --counts_file data/stage3/metric_val/expected_counts.json
python tools/score_measurements.py --audit runs/stage3_metric_val/measurements.json --pairs data/stage3/metric_val/caliper_pairs.csv --out reports/stage3_metric_val.csv
```

可先用验证件的卡尺对照判断几何复核是否有意义，报告测量覆盖率、偏差、MAE 和 P95 绝对误差。先看粗细两类杆径的误差分布能否分离约 1 mm 的差异。台面映射测的是顶部图像投影，头部和杆的可见边缘离台面有高度，相机倾角、失焦、反光和到边缘的透视都可能带来有方向的偏差。两种螺钉的头型、螺纹牙距和垫圈厚度仍由目录与外观判定。卡尺对照和老师确认公差前保持 `verify: false`。若验证支持，再把 `verify` 打开，并填写保守的 `validated_error_mm`，至少覆盖验证件在支持姿态下的尺寸误差。几何确认超差时可把目标改为非目录；三个螺钉类中仅有唯一满足规格时可互相纠正；无法确认时保留目标框并显示 `FAIL / REVIEW`。模型已判非目录的目标保持拒绝。

参考文献与工具文档

- Nobuyuki Otsu, *A Threshold Selection Method from Gray-Level Histograms*, 1979. [DOI](https://doi.org/10.1109/TSMC.1979.4310076)
- Zhengyou Zhang, *A Flexible New Technique for Camera Calibration*, 2000. [Microsoft Research](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/)
- X-AnyLabeling 标注操作。 [使用指南](https://github.com/CVHub520/X-AnyLabeling/blob/main/docs/en/user_guide.md)

## 12 月 11–13 日受控比较和交付

在同一组留出图、同一份期望数量、同样的评价规则上比较。A 使用阶段 2 的 `baseline1`。B 使用新条件采集训练出的 `final.pt`。C 使用同一新权重并记录测量，若验证支持再评估启用几何复核的版本。A→B 比较换采集数据后微调的结果，B→C 比较几何功能的效果。如果希望单独判断新灯光带来的收益，需要对同一摆放做新旧照明的成对采集，再用同一个模型比较。阶段 2 的旧测试图与阶段 3 的新测试图可用于展示历史背景，不能直接相减归因。

```powershell
$test = 'data/stage3/test/images'
$counts = 'data/stage3/test_expected.json'
python predict.py --input_dir $test --model baseline1 --output_dir runs/stage3_A --counts_file $counts
python predict.py --input_dir $test --model final --output_dir runs/stage3_B --counts_file $counts
python predict.py --input_dir $test --model final --config configs/stage3.yaml --output_dir runs/stage3_C --counts_file $counts
foreach ($model in 'A','B','C') {
  foreach ($group in 'NORMAL','HEIGHT','SIZE') {
    python eval/evaluate.py --predictions "runs/stage3_$model" --ground-truth data/stage3/gt_test --counts-file $counts --scene-plan data/scene_plan_stage3.csv --group $group --out "reports/stage3_${model}_$group"
  }
  python eval/evaluate.py --predictions "runs/stage3_$model" --ground-truth data/stage3/gt_test --counts-file $counts --out "reports/stage3_${model}_all"
}
```

用同样的工业相机输入在直播窗口切换 A 与最终方案，每套至少采 20 个成功显示的实时新帧。计时从帧取到开始，包含预处理、推理、同步、后处理、界面绘制与显示调用。窗口退出后生成逐帧 CSV，终端给出中位数与 P95。使用 `--timing-csv reports/stage3_live.csv` 保留本轮结果。演示顺序为五类正常 PASS → 用键盘改变应有数量出现 FAIL → 恢复应有数量并加入一个非目录件出现 FAIL → 换档后输新激光读数展示尺寸。若拍照仅用来做离线界面检查，可用 `--image`，该模式不输出实时计时。

```powershell
python tools/live.py --kind genicam --model final --config configs/stage3.yaml --laser-mm $H1 --counts '1=1,2=1,3=1,4=1,5=1' --timing-csv reports/stage3_live.csv
```

报告把图像级错误 PASS / 错误 FAIL、每类目标精确率和召回率、计数 MAE、非目录漏检与合规件误拒单独列出，填写样本支持数、差值、延迟、模型大小和设备信息。对于跨阈值不稳、超区、低对比度和逼近尺寸公差的例子，用真实截图具体说明。保留最终配置、原始预测、真实标注、课堂要求的团队和个人证据。12 月 12 日优先冻结权重和验证方案，12 月 13 日整理提交。

### 当前离线验收

已用 9×6 内角点合成棋盘验证平面拟合、激光读数插值和越界；用六个角度的合成螺钉验证头长、杆长、杆径以及超长拒识逻辑，并测试了垫圈、螺母和边界复核。用旧台架三张实拍图运行阶段 2 权重，成功生成预标注 JSON、批处理 CSV 和尺寸审计。三张图共输出三个检测，其中一个成功产出轮廓尺寸、两个触发复核。该次尺寸审计使用测试比例尺检查流程，实物尺寸精度等新台架与卡尺验收结果。
