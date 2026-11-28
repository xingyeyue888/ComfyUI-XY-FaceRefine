# 第三方组件与许可（THIRD PARTY NOTICES）

本仓库**只包含**：工作流 JSON、`ComfyUI-XY-FaceRefine` 节点包源码、文档。不含模型权重。
下表列出工作流依赖的第三方组件、它们的许可，以及本仓库**能不能**随附它们。

| 组件 | 类型 | 许可 | 本仓库是否随附 | 说明 |
|---|---|---|---|---|
| ComfyUI-FeiHou-Easy-H3 的 face-refine 部分 | 上游源码 | MIT（`LICENSE-FaceRefine.txt`，Copyright (c) 2026 Carasibana） | 是（衍生） | `xy_face_refine.py` / `xy_face_steps.py` / `xy_face_tracking.py` 由它移植改造而来，MIT 声明原样保留 |
| ComfyUI-VOSR2（ylchen333） | 依赖插件 | Apache-2.0 | 否 | 用户自行安装；`models/VOSR2/LICENSE-VOSR2-Apache2.0.txt` 是它的许可副本，仅作说明 |
| VOSR 2.0 权重（CSWRY/VOSR） | 模型 | 以上游 HF 页面标注为准 | 否 | 体积 7.7 GB，且 GitHub 单文件上限 100 MB，无法入仓；请按官方源下载 |
| Ultralytics YOLOv8 / `face_yolov8m.pt` | 模型 | AGPL-3.0 | 否 | AGPL 传染性条款，随仓库分发会改变本仓库的许可；请自行下载 |
| InsightFace `buffalo_l` | 模型 | 仅限非商用研究 | 否 | 明确禁止再分发，尤其不能进公开仓库 |
| ComfyUI-VideoHelperSuite | 依赖插件 | MIT | 否 | 用户自行安装 |
| Goohaitools-comfyui（`GH_ImageVideoComparer`） | 依赖插件 | 见其仓库 | 否 | 仅用于预览对比，可从工作流中删除 |
| ComfyUI-Impact-Subpack | 依赖插件 | GPL-3.0 | 否 | 用于注册 `ultralytics_bbox` 模型目录 |

## 结论

- 节点包代码（`ComfyUI-XY-FaceRefine`）以 **MIT** 发布。
- 三种模型**都不进仓库**：VOSR2 因体积与源许可、YOLOv8 因 AGPL、InsightFace 因非商用限制。
- 如果你要分发「包含模型的完整包」，请自行确认 VOSR2 权重的许可条款，并遵守 AGPL / 非商用限制——**不要**把 YOLOv8 与 InsightFace 权重打进公开仓库。
