# H3 多人小脸修复 · VOSR2 脸部超分工作流

给 AI 生成的影视级视频「救脸」：镜头里只有 40–60 px 的小脸，先按一张参考图把脸区**补像素**，再用 **VOSR2** 单步超分提细节，最后做**锐度回补**并按原位置贴回原片。

**双链结构**：同一条链路复制两份，A 链用参考脸 A 锁第 1 个人、B 链用参考脸 B 锁第 2 个人，各自贴回后按遮罩合成一帧 —— 两人同框也能各修各的，不互相覆盖。

- 实测（124 帧 / 1080p，单人链路）：脸区锐度 **×2.1–3.1**，与参考图余弦 **0.46 → 0.77–0.81**，**帧间差异 1.00×**（不闪不抖），全片 **545 s**（RTX 5060 Ti 16G）。
- 两人同框实测（16 帧，5 人同屏素材）：A 遮罩只落在第 1 人、B 遮罩只落在第 3 人，互不越界，其余 3 人像素未动。
- 原片全程不进采样器：只把脸块送进模型，解码后再贴回去，所以背景、动作、光影一帧不变。

> 仓库**不含模型权重**，权重按官方源下载（见「模型与许可」，共约 8 GB）。

---

## 1. 链路

```
原视频 ─┬─ A链：参考脸A → ② 锁A → ③ 裁脸 → ④ 补像素 → VOSR2 超分 → ④b 锐化 → 缩放 → ⑩ 贴回 → 成片A + 遮罩A
        └─ B链：参考脸B → ② 锁B → ③ 裁脸 → ④ 补像素 → VOSR2 超分 → ④b 锐化 → 缩放 → ⑩ 贴回 → 成片B + 遮罩B

合成：以成片B为底，用遮罩A把成片A的脸区盖上去 → 一次跑完两个人 → SaveVideo
```

参考图只用来「告诉模型这张脸长什么样」，不参与构图；跟踪阶段用参考脸做身份锁定（`select=reference_identity`），A、B 两条链各锁一个人。

以 B 版打底不会重复修复：A 版在 B 的脸上仍是原片、B 版在 A 的脸上也是原片，两边一叠正好互补。

选人规则（代码实测）：每帧 YOLO 检出**所有**人脸，再用「位置连续性」跟人；只有两个候选的代价接近（`c1 < c0*2`）或脸框 `IOU > 0.2` 时，才启用人脸特征，取相似度 ≥ `identity_threshold` 的那个。所以两人分开站时靠位置跟人，靠近或交叉时才靠脸认人。

## 2. 实测数据

| 指标 | 数值 |
|---|---|
| 素材 | 124 帧 1080p，脸像素 40–46 px |
| 脸区锐度（Laplacian 方差） | ×2.1–3.1 |
| 与参考图余弦相似度 | 0.46 → 0.77–0.81 |
| 帧间差异 | 1.00×（无闪烁） |
| 耗时 | 545 s（含检测/跟踪/超分/贴回） |
| 两人同框 | 16 帧 5 人同屏素材：A 遮罩落第 1 人、B 遮罩落第 3 人，其余 3 人未动；耗时按人数线性叠加（约 2 倍） |

⚠️ 边界：脸像素低于 ~40 px 时救不回来（信息量不足，只能糊成「更像的脸」）；参考图必须是**同一个人、正面、清晰**；两张参考脸必须是**两个不同的人**，否则两条链都会锁同一个人。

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
   git clone https://github.com/xingyeyue888/ComfyUI-XY-FaceRefine.git
   <ComfyUI>/python/python.exe -m pip install -r ComfyUI-XY-FaceRefine/requirements.txt
   ```
4. **模型**：按下表放进 `ComfyUI/models/`，目录结构别改；`models/VOSR2/VOSR2/` 这层**双 `VOSR2` 是插件本身要求的路径**，不要拆平。
5. **工作流**：把仓库里的 `workflows/H3多人小脸修复.json` 拖进 ComfyUI 窗口打开。跑之前**必须换两张参考脸**：`参考脸A` 放画面里第 1 个人、`参考脸B` 放第 2 个人（现在两个都是占位图）；不换就是同一个人跑两遍。
6. **核心节点**：工作流里的 `LoadVideo`（右侧原片预览用）是 ComfyUI 自带节点，需要前端 1.16+/后端 0.3.30+；老版本打不开就把「原片预览」那两个节点删掉，不影响修复链路。

## 4. 模型与许可

| 文件 | 放到 | 大小 | 来源 | 许可 |
|---|---|---|---|---|
| `VOSR2/VOSR2/checkpoints/ema_model.safetensors`<br>`VOSR2/VOSR2/dinov2_vitl14.safetensors`<br>`VOSR2/VOSR2/dinov2_vitl14_pretrain.pth`<br>`VOSR2/VOSR2/Qwen-Image-vae-2d/`<br>`VOSR2/VOSR2/args.json` | `models/VOSR2/VOSR2/` | 7.7 GB | HuggingFace [`CSWRY/VOSR`](https://huggingface.co/CSWRY/VOSR)（三个文件是一套，不能混搭） | 以上游 HF 页面标注为准 |
| `face_yolov8m.pt` | `models/ultralytics/bbox/` | 52 MB | Ultralytics YOLOv8 人脸权重 | AGPL-3.0（**不要随仓库再分发**） |
| `buffalo_l/`（5 个 onnx） | `models/insightface/models/buffalo_l/` | 326 MB | InsightFace model zoo | **仅限非商用研究**，不可再分发 |

VOSR2 的模型加载器**首次运行会自动下载**缺失权重，所以通常不用手动放；离线机器才需要照上表拷贝。

## 5. 参数速查（工作流里的默认值）

A、B 两条链各有一套同名参数，**改的时候两条都要改**，只改一条等于一条在保色、一条在变色。

| 节点 | 关键参数 |
|---|---|
| ① 参考脸裁切 | `detector=face_yolov8m.pt`、`confidence=0.35`、`ref_crop_factor=2.5`、`crop_factor=1.3`、`canvas_size=540P`（=544 方形裁块） |
| ② 人脸检测·跟踪 | `select=reference_identity`、`identity_threshold=0.28`、`cut_detection=auto (pyscenedetect)`、`smooth_window=21`、`size_smooth_window=51` |
| ③ 人脸裁切 | `sheet_items=8`（预览张数） |
| ④ 参考像素填充 | `enabled=False`（默认关闭）、`alpha=0.92`、`sigma=14`、`feather=0.055` |
| VOSR2 脸部超分 | `upscale=1`（只提质不放大）、`color_alignment=wavelet`、`tile_size=512`、`tile_overlap=32` |
| ④b 超分后锐度回补 | `method=先修复后锐化`、`amount=0.85`、`radius=6`、`threshold=0.004` |
| ⑩ 贴回原片 | `paste_dilation=8`、`feather=3`、`undetected_frames=fade_out` |
| 合成 | `destination=B成片`、`source=A成片`、`mask=A的贴回遮罩`（`ImageToMask` 取 red 通道） |

### 5.1 想「颜色一点不变」怎么填

④ 的公式是 `低频×alpha + 原脸×(1−alpha) + 参考高频×alpha`，**低频就是肤色与受光渐变**（气色）。所以：

- `alpha` 控制**纹理**强度（取参考脸的毛孔/唇纹/睫毛），不动整体色相；
- `sigma` 才是**气色开关** —— 它决定低频被模糊到多大尺度。画布 `540P` 时 `σ_px = sigma × 544/1088 = sigma/2`，填 14 就是 σ=7px、半径 28px，等于把脸宽的 1/15 抹平。

全部开启又想气色不变，按这张表填：

| 参数 | 值 | 理由 |
|---|---|---|
| ④ `sigma` | `4`（最严 `2`） | σ_px=2、半径 8px，低频几乎不被动 |
| ④ `alpha` | `0.92` | 只放大已去均值的高频，不引入整体色偏 |
| ④b `method` / `amount` / `radius` | `参考修复` / `0.6` / `3` | 只加高频；`先修复后锐化`+0.85 会把腮红阴影对比拉硬 |
| VOSR2 `color_alignment` | `adain` | 只匹配均值/标准差，不做模糊；`wavelet` 会二次抹低频 |
| ⑩ `colour_match` | `1.0`（源码硬编码，界面不可调） | 贴回时在脸区内把统计拉回原片，最后一道保险 |

代价：`sigma` 越小，④ 能补的细节尺度也越小（只到毛孔级，皮肤质感块补不回来）。**「气色不变」与「质感全补」在这套公式里无法解耦。**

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
6. **两条链锁到同一个人**：两张参考脸太像（同一演员不同角度、或参考图糊）时，A/B 都认成 A ⇒ 第 2 个人完全没被修。核对方法：看 ② 输出的框条预览，两条链的框应落在**不同的人**头上。处理：`identity_threshold` 0.28 → 0.24，或换更清晰的正面参考图。
7. **遮罩互相盖**：两人贴近/交错时，A 的椭圆遮罩会覆盖到 B 的脸区，而 A 版在该处是原片像素，合成时把 B 修好的部分盖回去。处理：`paste_dilation` 8 → 0–4；贴身镜头建议拆成两条链分开跑。
8. **两人交叉而过的瞬间最容易跟错人**：连续性失效、侧脸 embedding 又常退化，此时会退回「最近的框」。这一帧务必截图核对遮罩落点。

## 7. 目录

```
__init__.py                 节点注册（整体版 + 分步 ①–⑩）
xy_face_refine.py           整体节点 XYFaceRefine 与公共实现
xy_face_steps.py            分步节点 XYFaceRefStep*
xy_face_tracking.py         检测 · 跟踪 · 身份锁定
workflows/H3多人小脸修复.json   完整工作流（两人同框 · 双链）
requirements.txt            依赖
LICENSE / LICENSE-FaceRefine.txt
```

模型不在仓库里（体积与许可原因），按第 4 节放到 `ComfyUI/models/` 即可。

## 8. 致谢与许可

- 节点代码：源自 [ComfyUI-FeiHou-Easy-H3](https://github.com/) 的 face-refine 部分（MIT，Copyright (c) 2026 Carasibana），本仓库的改动同样以 MIT 发布，见 `LICENSE-FaceRefine.txt`。
- VOSR 2.0：模型与算法归 [cswry/VOSR](https://github.com/cswry/VOSR) 与 [CSWRY/VOSR](https://huggingface.co/CSWRY/VOSR)；ComfyUI 节点包归 [ylchen333/ComfyUI-VOSR2](https://github.com/ylchen333/ComfyUI-VOSR2)（Apache-2.0）。
- 人脸检测：Ultralytics YOLOv8（AGPL-3.0）；身份特征：InsightFace（非商用）。
- 第三方组件的许可与限制见 `THIRD_PARTY_NOTICES.md`。
