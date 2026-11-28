# H3 小脸修复 · VOSR2 脸部超分工作流

给 AI 生成的影视级视频「救脸」：镜头里只有 40–60 px 的小脸，先按一张参考图把脸区**补像素**，再用 **VOSR2** 单步超分提细节，最后做**锐度回补**并按原位置贴回原片。

- 实测（124 帧 / 1080p）：脸区锐度 **×2.1–3.1**，与参考图余弦 **0.46 → 0.77–0.81**，**帧间差异 1.00×**（不闪不抖），全片 **545 s**（RTX 5060 Ti 16G）。
- 原片全程不进采样器：只把脸块送进模型，解码后再贴回去，所以背景、动作、光影一帧不变。

> 仓库**不含模型权重**，权重按官方源下载（见「模型与许可」，共约 8 GB）。

---

## 1. 链路

```
原视频 ─┬─ ① 参考脸裁切 ──┐
        │                  ├→ ② 人脸检测·跟踪 → ③ 人脸裁切 → ④ 参考像素填充
        └──────────────────┘                                        │
                                                                   ↓
        VOSR2 模型 → VOSR2 脸部超分 → 回到画布尺寸 → ④b 超分后锐度回补
                                                                   │
                                                     ⑩ 贴回原片 ←──┘
                                                            ↓
                                                        SaveVideo
```

参考图只用来「告诉模型这张脸长什么样」，不参与构图；跟踪阶段用参考脸做身份锁定（`select=reference_identity`），全片只修这一个人，脸离开画面也不换人。

## 2. 实测数据

| 指标 | 数值 |
|---|---|
| 素材 | 124 帧 1080p，脸像素 40–46 px |
| 脸区锐度（Laplacian 方差） | ×2.1–3.1 |
| 与参考图余弦相似度 | 0.46 → 0.77–0.81 |
| 帧间差异 | 1.00×（无闪烁） |
| 耗时 | 545 s（含检测/跟踪/超分/贴回） |

⚠️ 边界：脸像素低于 ~40 px 时救不回来（信息量不足，只能糊成「更像的脸」）；参考图必须是**同一个人、正面、清晰**。

## 3. 安装

1. **ComfyUI**：0.45.x（前端 1.58.x）实测可用。
2. **依赖插件**（全部走 ComfyUI-Manager 装）：
   - `ComfyUI-VideoHelperSuite`（VHS_LoadVideo / SaveVideo）
   - `ComfyUI-VOSR2`（VOSR2 模型加载 + 超分）
   - `ComfyUI-Impact-Subpack`（把 `face_yolov8m.pt` 注册进 ultralytics_bbox 列表）
   - `Goohaitools-comfyui`（GH_ImageVideoComparer 对比节点，仅预览用，可删）
3. **本节点包**：把仓库克隆到 `ComfyUI/custom_nodes/` 下：
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/<你的账号>/ComfyUI-XY-FaceRefine.git
   <ComfyUI>/python/python.exe -m pip install -r ComfyUI-XY-FaceRefine/requirements.txt
   ```
4. **模型**：按下表放进 `ComfyUI/models/`，目录结构别改。
5. **工作流**：把仓库里的 `workflows/H3Viggle+VOSR2小脸修复.json` 拖进 ComfyUI 窗口打开，接上原视频与参考图即可。

## 4. 模型与许可

| 文件 | 放到 | 大小 | 来源 | 许可 |
|---|---|---|---|---|
| `VOSR2/VOSR2/checkpoints/ema_model.safetensors`<br>`VOSR2/VOSR2/dinov2_vitl14.safetensors`<br>`VOSR2/VOSR2/dinov2_vitl14_pretrain.pth`<br>`VOSR2/VOSR2/Qwen-Image-vae-2d/`<br>`VOSR2/VOSR2/args.json` | `models/VOSR2/VOSR2/` | 7.7 GB | HuggingFace [`CSWRY/VOSR`](https://huggingface.co/CSWRY/VOSR)（三个文件是一套，不能混搭） | 以上游 HF 页面标注为准 |
| `face_yolov8m.pt` | `models/ultralytics/bbox/` | 52 MB | Ultralytics YOLOv8 人脸权重 | AGPL-3.0（**不要随仓库再分发**） |
| `buffalo_l/`（5 个 onnx） | `models/insightface/models/buffalo_l/` | 326 MB | InsightFace model zoo | **仅限非商用研究**，不可再分发 |

VOSR2 的模型加载器**首次运行会自动下载**缺失权重，所以通常不用手动放；离线机器才需要照上表拷贝。

## 5. 参数速查（工作流里的默认值）

| 节点 | 关键参数 |
|---|---|
| ① 参考脸裁切 | `detector=face_yolov8m.pt`、`confidence=0.35`、`ref_crop_factor=2.5`、`crop_factor=1.3`、`canvas_size=540P` |
| ② 人脸检测·跟踪 | `select=reference_identity`、`identity_threshold=0.28`、`cut_detection=auto (pyscenedetect)`、`smooth_window=21`、`size_smooth_window=51` |
| ③ 人脸裁切 | `sheet_items=8`（预览张数） |
| ④ 参考像素填充 | `enabled=True`、`alpha=0.92`、`sigma=14`、`feather=0.055` |
| VOSR2 脸部超分 | `upscale=1`（只提质不放大）、`color_alignment=wavelet`、`tile_size=512`、`tile_overlap=32` |
| ④b 超分后锐度回补 | `method=先修复后锐化`、`amount=0.85`、`radius=6`、`threshold=0.004` |
| ⑩ 贴回原片 | `paste_dilation=8`、`feather=3`、`undetected_frames=fade_out` |

### ④b 四档

| 档位 | 做什么 | 什么时候用 |
|---|---|---|
| 不启用 | 原样透传 | 只想看 VOSR2 的原始效果 |
| 纯锐化 | 只用超分结果自身的高频加锐 | 参考图不可靠、只想提锐 |
| 参考修复 | 拿 ④ 的补像素脸块当基准，把超分磨掉的细节铺回来 | 脸被超分磨成「塑料皮」 |
| 先修复后锐化 | 先参考修复、再叠一层自锐 | 细节与锐度都要（推荐，默认） |

## 6. 踩过的坑

1. **不要在大图裁切之后检测小脸**：先在**原帧**上检测，再用 `transform['boxes']` 把框映射回去；在 1088 的裁切图上检测会漏脸。
2. **参考图必须同一个人**：换人会让身份锁定漂移，余弦掉回 0.4 附近。
3. `crop_factor` 1.3 是分水岭（脸占画布 77%、latent 52 格），比调 `denoise` 有效得多。
4. 脸像素 40–46 px 是这条链路的下限；再小只能换更大的底模或先整帧放大。
5. 三档实测：原脸修复（0.35 / 16 / 2.5）保真最好；脸部替换（0.60 / 16 / 4.0）余弦 0.46→0.52–0.60；头部替换（1.00 / 100 / 1.6）余弦 0.46→0.93，但整帧会动 8%。

## 7. 目录

```
__init__.py                 节点注册（整体版 + 分步 ①–⑩）
xy_face_refine.py           整体节点 XYFaceRefine 与公共实现
xy_face_steps.py            分步节点 XYFaceRefStep*
xy_face_tracking.py         检测 · 跟踪 · 身份锁定
workflows/                  完整工作流 JSON
requirements.txt            依赖
LICENSE / LICENSE-FaceRefine.txt
```

模型不在仓库里（体积与许可原因），按第 4 节放到 `ComfyUI/models/` 即可。

## 8. 致谢与许可

- 节点代码：源自 [ComfyUI-FeiHou-Easy-H3](https://github.com/) 的 face-refine 部分（MIT，Copyright (c) 2026 Carasibana），本仓库的改动同样以 MIT 发布，见 `LICENSE-FaceRefine.txt`。
- VOSR 2.0：模型与算法归 [cswry/VOSR](https://github.com/cswry/VOSR) 与 [CSWRY/VOSR](https://huggingface.co/CSWRY/VOSR)；ComfyUI 节点包归 [ylchen333/ComfyUI-VOSR2](https://github.com/ylchen333/ComfyUI-VOSR2)（Apache-2.0）。
- 人脸检测：Ultralytics YOLOv8（AGPL-3.0）；身份特征：InsightFace（非商用）。
- 第三方组件的许可与限制见 `THIRD_PARTY_NOTICES.md`。
