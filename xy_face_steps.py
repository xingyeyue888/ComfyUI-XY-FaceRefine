"""XY 人脸修复 · 分步节点（一步一节点，便于定位卡点）。

原 `XYFaceRefine` 是单体节点：检测 → 裁脸 → 像素填充 → 采样 → 解码 → 贴回 全在一个
节点里跑完，界面上只有「排队中」和「完成」，中途看不到任何东西，出问题也分不清是检测、
编码、采样还是贴回卡住。这个文件把同一条链路拆成 10 个节点，每一步都有自己的输出、
自己的报告字符串和自己的耗时打印：

    ① 参考脸裁切      XYFaceRefStep1RefCrop
    ② 人脸检测·跟踪    XYFaceRefStep2Track
    ③ 人脸裁切        XYFaceRefStep3Crop
    ④ 参考像素填充     XYFaceRefStep4PixelFill
    ⑤ H3 条件·空 latent XYFaceRefStep5Cond
    ⑥ 脸块编码并入 latent XYFaceRefStep6Encode
    （中间接原生 BasicScheduler / BasicGuider / KSamplerSelect / RandomNoise /
      SamplerCustomAdvanced / VAEDecode）
    ⑦ 解码后处理       XYFaceRefStep7Trim
    ⑧ 分段切片        XYFaceRefStep9Slice
    ⑨ 分段合并        XYFaceRefStep10Merge
    ⑩ 贴回原片        XYFaceRefStep8Stitch

每个节点都会往控制台打 `[XY-Sn] ...` 与 `用时 x.xs`，谁没打印就是卡在谁身上。
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import torch

from . import xy_face_refine as core

_TAG = 'XY-S'

CANVAS_SIZES = core.CANVAS_SIZES
_SWAP_PRESETS = core._SWAP_PRESETS
_SWAP_DEFAULT = core._SWAP_DEFAULT

_STEP_ORDER = ('① 参考脸裁切', '② 人脸检测·跟踪', '③ 人脸裁切', '④ 参考像素填充',
               '⑤ H3 条件·空 latent', '⑥ 脸块编码并入 latent', '⑦ 解码后处理',
               '⑧ 贴回原片')


def _edge(canvas_size) -> int:
    return core._canvas_edge(canvas_size)


def _log(step: int, msg: str) -> None:
    print(f'[{_TAG}{step}] {msg}', flush=True)


def _tensor_stats(name: str, value) -> str:
    if not isinstance(value, torch.Tensor):
        return f'{name}=非张量({type(value).__name__})'
    if value.ndim == 4:
        return f'{name}=[{value.shape[0]}帧,{value.shape[1]}×{value.shape[2]},C{value.shape[3]}]'
    return f'{name}={tuple(value.shape)}'


def _sharpness(value) -> float:
    """整批帧的平均 Laplacian 方差，用来量化锐度变化。"""
    import cv2
    import numpy as np
    if not isinstance(value, torch.Tensor) or len(value) == 0:
        return 0.0
    arr = value.detach().float().cpu().numpy()
    scores = [float(cv2.Laplacian(cv2.cvtColor((np.clip(a, 0.0, 1.0) * 255).round().astype(np.uint8),
                                              cv2.COLOR_RGB2GRAY), cv2.CV_32F).var()) for a in arr]
    return float(np.mean(scores)) if scores else 0.0


def _to_u8(image: torch.Tensor):
    import numpy as np
    return (image.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)


def _box_strip(images, track, max_items=6, width=300):
    """把跟踪框画到若干源帧上，拼成一条横图，用来肉眼确认「框有没有跟错人」。"""
    import cv2
    import numpy as np
    boxes = track.get('boxes') or []
    source = track.get('source') or list(range(len(boxes)))
    if not boxes:
        return None
    step = max(1, len(boxes) // max_items)
    picks = list(range(0, len(boxes), step))[:max_items]
    tiles = []
    for index in picks:
        frame = int(source[index])
        x, y, w, h = boxes[index]
        bgr = cv2.cvtColor(_to_u8(images[frame]), cv2.COLOR_RGB2BGR).copy()
        thick = max(2, bgr.shape[1] // 320)
        cv2.rectangle(bgr, (int(round(x)), int(round(y))),
                      (int(round(x + w)), int(round(y + h))), (0, 255, 0), thick)
        cv2.putText(bgr, f'f{frame}', (8, 22 + thick * 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), max(1, thick - 1), cv2.LINE_AA)
        scale = float(width) / bgr.shape[1]
        tiles.append(cv2.resize(bgr, (width, max(1, int(round(bgr.shape[0] * scale)))),
                                interpolation=cv2.INTER_AREA))
    height = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, 2,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in tiles]
    strip = np.hstack(tiles)
    return torch.from_numpy(cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)).float().div_(255.0).unsqueeze(0)


def _crop_sheet(crops, max_items=8, cell=240):
    """脸块缩略图拼成网格，用来确认「脸有没有裁正、有没有被压扁」。"""
    import cv2
    import numpy as np
    if not isinstance(crops, torch.Tensor) or len(crops) == 0:
        return None
    step = max(1, len(crops) // max_items)
    picks = list(range(0, len(crops), step))[:max_items]
    tiles = []
    for index in picks:
        bgr = cv2.cvtColor(_to_u8(crops[index]), cv2.COLOR_RGB2BGR)
        tile = cv2.resize(bgr, (cell, cell), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f'{index}', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    sheet = np.vstack(rows)
    return torch.from_numpy(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)).float().div_(255.0).unsqueeze(0)


def _diff_sheet(before, after, max_items=8, cell=240):
    """填充前后的并排对比（上排原脸块，下排填充后），确认填充真的生效。"""
    import cv2
    import numpy as np
    if not isinstance(after, torch.Tensor) or len(after) == 0:
        return None
    step = max(1, len(after) // max_items)
    picks = list(range(0, len(after), step))[:max_items]
    top, bottom = [], []
    for index in picks:
        for bucket, source in ((top, before), (bottom, after)):
            bgr = cv2.cvtColor(_to_u8(source[index]), cv2.COLOR_RGB2BGR)
            bucket.append(cv2.resize(bgr, (cell, cell), interpolation=cv2.INTER_AREA))
    row_top = np.hstack(top)
    row_bottom = np.hstack(bottom)
    sheet = np.vstack([row_top, np.full((4, row_top.shape[1], 3), 255, np.uint8), row_bottom])
    return torch.from_numpy(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)).float().div_(255.0).unsqueeze(0)


# ---------------------------------------------------------------------------
# ① 参考脸裁切
# ---------------------------------------------------------------------------
class XYFaceRefStep1RefCrop:
    CATEGORY = 'XY/人脸分步'
    FUNCTION = 'run'
    RETURN_TYPES = ('IMAGE', 'STRING')
    RETURN_NAMES = ('ref_face', 'report')
    DESCRIPTION = ('① 从参考图里检测最大脸，按 ref_crop_factor 方裁到精修画布尺寸。'
                   '这一步只处理参考图，不碰视频；参考脸裁错了，后面全错。')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'reference': ('IMAGE',),
            'detector': (core._detectors(),),
            'confidence': ('FLOAT', {'default': 0.35, 'min': 0.05, 'max': 0.95, 'step': 0.05}),
            'ref_crop_factor': ('FLOAT', {'default': 2.5, 'min': 0.0, 'max': 5.0, 'step': 0.1,
                                          'tooltip': '参考图裁剪范围；0＝跟随下面的 crop_factor。参考图人脸占比大于目标时调大（3.5-4.0），可避免换上的头偏大。'}),
            'crop_factor': ('FLOAT', {'default': 1.3, 'min': 1.2, 'max': 5.0, 'step': 0.1,
                                      'tooltip': '只在 ref_crop_factor 填 0 时生效，应与 ② 的 crop_factor 一致。'}),
            'canvas_size': (list(CANVAS_SIZES), {'default': '1080P',
                                                 'tooltip': '人脸块的正方形边长，按 32 对齐：1080P→1088。'}),
        }}

    def run(self, reference, detector, confidence, ref_crop_factor, crop_factor, canvas_size):
        from . import xy_face_tracking as tr
        size = _edge(canvas_size)
        factor = float(ref_crop_factor) or float(crop_factor) or 1.3
        started = time.perf_counter()
        _log(1, f'开始：参考图裁切，源图 {_tensor_stats("reference", reference)}，画布 {size}×{size}，裁剪范围 {factor:g}')
        with torch.inference_mode():
            face, report = core._prepare_reference_face(
                tr, reference, detector, float(confidence), max(1.2, factor), size)
        elapsed = time.perf_counter() - started
        _log(1, f'完成：{_tensor_stats("ref_face", face)} 用时 {elapsed:.1f}s')
        return (face, f'① 参考脸裁切完成（{elapsed:.1f}s）：{_tensor_stats("ref_face", face)}\n{report}')


# ---------------------------------------------------------------------------
# ② 人脸检测 · 跟踪
# ---------------------------------------------------------------------------
class XYFaceRefStep2Track:
    CATEGORY = 'XY/人脸分步'
    FUNCTION = 'run'
    RETURN_TYPES = ('H3FACEXFORM', 'IMAGE', 'INT', 'INT', 'STRING')
    RETURN_NAMES = ('track', 'boxes_preview', 'crop_frames', 'canvas_edge', 'report')
    DESCRIPTION = ('② 逐帧人脸检测 + 跨帧跟踪 + 裁切轨迹平滑。只出「框和轨迹」，不出脸块。'
                   '这一步是全链路最慢的一步（每帧跑一次 YOLO），卡在这里就是检测慢或模型没加载。')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'images': ('IMAGE',),
            'detector': (core._detectors(),),
            'confidence': ('FLOAT', {'default': 0.35, 'min': 0.05, 'max': 0.95, 'step': 0.05}),
            'crop_factor': ('FLOAT', {'default': 1.3, 'min': 1.2, 'max': 5.0, 'step': 0.1,
                                      'tooltip': '裁切框相对人脸框的倍数。1.3＝脸占画布约 77%。'}),
            'select': (['largest_face', 'reference_identity'], {'default': 'reference_identity',
                                                               'tooltip': 'largest_face：每帧取最大脸。reference_identity：用参考脸认人。'}),
            'canvas_size': (list(CANVAS_SIZES), {'default': '1080P'}),
            'cut_detection': (['none', 'auto (pyscenedetect)'], {'default': 'auto (pyscenedetect)'}),
            'smooth_window': ('INT', {'default': 21, 'min': 1, 'max': 201, 'step': 2}),
            'size_smooth_window': ('INT', {'default': 51, 'min': 1, 'max': 201, 'step': 2}),
            'select_index': ('INT', {'default': 0, 'min': 0, 'max': 8, 'step': 1}),
            'identity_threshold': ('FLOAT', {'default': 0.28, 'min': 0.0, 'max': 1.0, 'step': 0.01}),
            'preview_items': ('INT', {'default': 6, 'min': 1, 'max': 12, 'step': 1}),
        }, 'optional': {'identity_reference': ('IMAGE',)}}

    def run(self, images, detector, confidence, crop_factor, select, canvas_size, cut_detection,
            smooth_window, size_smooth_window, select_index, identity_threshold, preview_items,
            identity_reference=None):
        from . import xy_face_tracking as tr
        size = _edge(canvas_size)
        if str(select) == 'reference_identity' and identity_reference is None:
            raise ValueError('② 选了 reference_identity 但 identity_reference 没接：'
                             '把 ① 的 ref_face 连到这里的 identity_reference，或把 select 改成 largest_face。')
        started = time.perf_counter()
        _log(2, f'开始：检测/跟踪 {len(images)} 帧，画布 {size}×{size}，select={select}，'
                f'identity_reference={"有" if identity_reference is not None else "无"}')
        with torch.inference_mode():
            crops, transform, _preview, report, cw, ch, count = tr.H3FaceTrackCrop().run(
                images=images.cpu(), detector=detector, confidence=float(confidence),
                crop_factor=float(crop_factor), canvas_width=size, canvas_height=size,
                canvas_mode='manual', smooth_window=int(smooth_window),
                size_smooth_window=int(size_smooth_window), smooth_method='gaussian',
                size_mode='per_frame', select='largest_face',
                identity_track=(str(select) == 'reference_identity'),
                identity_reference=identity_reference,
                identity_threshold=float(identity_threshold),
                cut_detection=cut_detection, select_index=int(select_index))
        elapsed = time.perf_counter() - started
        boxes = transform.get('boxes') or []
        _log(2, f'完成：{len(boxes)} 个框 / 画布 {cw}×{ch}，用时 {elapsed:.1f}s')
        strip = _box_strip(images, transform, max_items=int(preview_items)) if boxes else None
        if strip is None:
            strip = torch.zeros((1, 64, 64, 3))
        return (transform, strip, int(count), int(cw),
                f'② 检测/跟踪完成（{elapsed:.1f}s）：源 {len(images)} 帧 → 裁切 {len(boxes)} 帧，'
                f'画布 {cw}×{ch}，select_index={int(select_index)}。\n{report}')


# ---------------------------------------------------------------------------
# ③ 人脸裁切
# ---------------------------------------------------------------------------
class XYFaceRefStep3Crop:
    CATEGORY = 'XY/人脸分步'
    FUNCTION = 'run'
    RETURN_TYPES = ('IMAGE', 'IMAGE', 'INT', 'STRING')
    RETURN_NAMES = ('crops', 'sheet', 'count', 'report')
    DESCRIPTION = ('③ 按 ② 的框把每帧裁成正方形脸块（亚像素仿射，不抖）。'
                   '脸块裁歪、被压扁、糊成一团，在这一步就能看出来，不必等到采样完。')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'images': ('IMAGE',),
            'track': ('H3FACEXFORM',),
            'sheet_items': ('INT', {'default': 8, 'min': 1, 'max': 16, 'step': 1}),
        }}

    def run(self, images, track, sheet_items):
        import comfy.utils
        from . import xy_face_tracking as tr
        boxes = list(track.get('boxes') or [])
        source = list(track.get('source') or range(len(boxes)))
        cw, ch = track.get('canvas') or (0, 0)
        if not boxes or not cw:
            raise ValueError('③ 人脸裁切：track 里没有框，请检查 ② 的输出。')
        started = time.perf_counter()
        _log(3, f'开始：裁切 {len(boxes)} 帧 → {cw}×{ch}')
        bar = comfy.utils.ProgressBar(len(boxes))
        out = []
        for index, box in enumerate(boxes):
            frame = int(source[index]) if index < len(source) else index
            out.append(tr._affine_crop(images[frame:frame + 1].cpu(), tuple(box), int(cw), int(ch))[0])
            bar.update(1)
        crops = torch.stack(out, 0)
        elapsed = time.perf_counter() - started
        sheet = _crop_sheet(crops, max_items=int(sheet_items))
        _log(3, f'完成：{_tensor_stats("crops", crops)} 用时 {elapsed:.1f}s')
        return (crops, sheet if sheet is not None else crops[:1],
                int(len(crops)),
                f'③ 人脸裁切完成（{elapsed:.1f}s）：{_tensor_stats("crops", crops)}；'
                f'裁切框 {min(float(b[2]) for b in boxes):.1f}–{max(float(b[2]) for b in boxes):.1f} px。')


# ---------------------------------------------------------------------------
# ④ 参考像素填充
# ---------------------------------------------------------------------------
class XYFaceRefStep4PixelFill:
    CATEGORY = 'XY/人脸分步'
    FUNCTION = 'run'
    RETURN_TYPES = ('IMAGE', 'IMAGE', 'INT', 'STRING')
    RETURN_NAMES = ('crops', 'compare', 'changed', 'report')
    DESCRIPTION = ('④ 把参考图的脸按每帧 68 点扭曲填进脸块（低频仍取原脸，只有皮肤/睫毛/唇纹等'
                   '高频来自参考）。原片不进采样器，这一步负责补像素。68 点检测不到就会跳过该帧。')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'crops': ('IMAGE',),
            'track': ('H3FACEXFORM',),
            'images': ('IMAGE',),
            'ref_face': ('IMAGE',),
            'enabled': ('BOOLEAN', {'default': True}),
            'alpha': ('FLOAT', {'default': 0.92, 'min': 0.0, 'max': 1.0, 'step': 0.01}),
            'sigma': ('FLOAT', {'default': 14.0, 'min': 2.0, 'max': 60.0, 'step': 1.0}),
            'feather': ('FLOAT', {'default': 0.055, 'min': 0.0, 'max': 0.3, 'step': 0.005}),
            'compare_items': ('INT', {'default': 6, 'min': 1, 'max': 12, 'step': 1}),
        }, 'optional': {
            'raw_reference': ('IMAGE', {'tooltip': '接原始参考图（未缩到画布的那张）。接了才用得到原图分辨率；不接就用 ① 的 1088 画布，脸只剩约一半像素。'}),
        }}

    def run(self, crops, track, images, ref_face, enabled, alpha, sigma, feather, compare_items,
            raw_reference=None):
        if not enabled:
            sheet = _diff_sheet(crops, crops, max_items=int(compare_items))
            return (crops, sheet if sheet is not None else crops[:1], 0,
                    '④ 参考像素填充已关闭，脸块原样交给采样器。')
        started = time.perf_counter()
        source = raw_reference if raw_reference is not None else ref_face
        _log(4, f'开始：参考像素填充 {len(crops)} 帧，alpha={float(alpha):.2f}，'
                f'参考源={"原图 " + str(tuple(source.shape)) if raw_reference is not None else "① 画布"}')
        with torch.inference_mode():
            filled, report = core._ref_pixel_fill(
                crops, source, track, int(track.get('canvas', (crops.shape[2],))[0]),
                alpha=float(alpha), sigma=float(sigma), feather=float(feather), images=images)
        peak = (filled - crops).abs().amax(dim=(1, 2, 3))
        changed = int((peak > 1e-3).sum().item())
        mean_pct = float((filled - crops).abs().mean().item()) * 100.0
        elapsed = time.perf_counter() - started
        _log(4, f'完成：{changed}/{len(crops)} 帧被改动，平均逐像素改动 {mean_pct:.1f}%，用时 {elapsed:.1f}s')
        sheet = _diff_sheet(crops, filled, max_items=int(compare_items))
        return (filled, sheet if sheet is not None else filled[:1],
                changed,
                f'④ 参考像素填充完成（{elapsed:.1f}s）：{changed}/{len(crops)} 帧被改动，'
                f'平均逐像素改动 {mean_pct:.1f}%。\n{report}')


# ---------------------------------------------------------------------------
# ④b 超分后锐度回补
# ---------------------------------------------------------------------------
def _high_pass(arr, radius):
    import cv2
    return arr - cv2.GaussianBlur(arr, (0, 0), max(0.3, float(radius)))


def _soft_threshold(high, threshold):
    import numpy as np
    limit = float(threshold)
    if limit <= 0:
        return high
    return np.sign(high) * np.maximum(np.abs(high) - limit, 0.0)


def _restore_sharpness(images, detail, method, amount, radius, threshold):
    """把超分磨掉的高频按方式补回，details 是超分前的补像素脸块。"""
    import cv2
    import numpy as np
    img = np.clip(images.detach().float().cpu().numpy(), 0.0, 1.0)
    det = np.clip(detail.detach().float().cpu().numpy(), 0.0, 1.0)
    if det.shape[1:3] != img.shape[1:3]:
        det = np.stack([cv2.resize(d, (img.shape[2], img.shape[1]), interpolation=cv2.INTER_AREA)
                        for d in det])
    shot = min(len(img), len(det))
    out = img.copy()
    added = []
    for index in range(shot):
        high_det = _soft_threshold(_high_pass(det[index], radius), threshold)
        high_vosr = _soft_threshold(_high_pass(img[index], radius), threshold)
        if method == '参考修复':
            add = high_det
        elif method == '纯锐化':
            add = high_vosr
        else:
            add = high_det + high_vosr * 0.5
        delta = add * float(amount)
        out[index] = np.clip(img[index] + delta, 0.0, 1.0)
        added.append(float(np.abs(delta).mean()) * 100.0)
    return torch.from_numpy(out).to(images.device, images.dtype), shot, float(np.mean(added)) if added else 0.0


class XYFaceRefStep4bSharpen:
    CATEGORY = 'XY/人脸分步'
    FUNCTION = 'run'
    RETURN_TYPES = ('IMAGE', 'IMAGE', 'STRING')
    RETURN_NAMES = ('images', 'compare', 'report')
    DESCRIPTION = ('④b 超分会把脸磨平（皮肤像塑料、睫毛糊成一片）。四档：不启用（原样透传）／'
                   '纯锐化（只用超分结果自身高频加锐）／参考修复（拿 ④ 的补像素脸块做基准）／'
                   '先修复后锐化（参考打底、再叠一层自锐）。')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'images': ('IMAGE',),
            'method': (['不启用', '纯锐化', '参考修复', '先修复后锐化'],
                       {'default': '不启用',
                        'tooltip': '不启用＝整步跳过、脸块原样透传（只想走 ④ 补像素时选这个）；'
                                   '纯锐化＝只用超分结果自身的高频加锐，完全不碰参考图（只想走锐化时选这个）；'
                                   '参考修复＝拿 ④ 的补像素脸块当基准，把超分磨掉的细节整条铺回来；'
                                   '先修复后锐化＝先按参考修复、再叠一层自锐（细节与锐度都要时选这个）。'}),
            'amount': ('FLOAT', {'default': 0.85, 'min': 0.0, 'max': 2.5, 'step': 0.05}),
            'radius': ('FLOAT', {'default': 3.0, 'min': 0.3, 'max': 20.0, 'step': 0.1,
                                 'tooltip': '分离高低频的半径（画布像素）。越小只补最细的纹理，越大把中频也补回来。'}),
            'threshold': ('FLOAT', {'default': 0.004, 'min': 0.0, 'max': 0.05, 'step': 0.001,
                                    'tooltip': '低于这个幅度的高频当噪点丢掉，防止把放大振铃和颗粒一起加回来。'}),
            'compare_items': ('INT', {'default': 6, 'min': 1, 'max': 12, 'step': 1}),
        }, 'optional': {
            'detail': ('IMAGE', {'tooltip': '接 ④ 的输出（超分前的补像素脸块）。不接就只能走纯锐化。'}),
        }}

    def run(self, images, method, amount, radius, threshold, compare_items, detail=None):
        started = time.perf_counter()
        if method == '不启用':
            _log(5, f'跳过：方式=不启用，{len(images)} 帧脸块原样透传')
            return (images, images[:1],
                    '④b 未启用：整步跳过，脸块原样交给下一步。'
                    '（要走纯锐化把方式改成「纯锐化」；要走 ④ 补像素就把 ④ 的 enabled 打开。）')
        if detail is None and method in ('参考修复', '先修复后锐化'):
            method = '纯锐化'
        _log(5, f'开始：锐度回补 {len(images)} 帧，方式={method}，amount={float(amount):.2f}，'
                f'radius={float(radius):.1f}px，参考={"④ 输出" if detail is not None else "超分自身"}')
        source = detail if detail is not None else images
        with torch.inference_mode():
            out, shot, mean_pct = _restore_sharpness(
                images, source, method, float(amount), float(radius), float(threshold))
        before = _sharpness(images)
        after = _sharpness(out)
        gain = after / before if before > 1e-6 else 0.0
        elapsed = time.perf_counter() - started
        _log(5, f'完成：{_tensor_stats("out", out)}，锐度 {before:.1f}→{after:.1f}（×{gain:.2f}），'
                f'平均补回 {mean_pct:.2f}%，用时 {elapsed:.1f}s')
        sheet = _diff_sheet(images, out, max_items=int(compare_items))
        return (out, sheet if sheet is not None else out[:1],
                f'④b 锐度回补完成（{elapsed:.1f}s）：方式 {method}、amount {float(amount):.2f}、'
                f'radius {float(radius):.1f}px。\n'
                f'锐度（Laplacian 方差）{before:.1f} → {after:.1f}（×{gain:.2f}），'
                f'平均高频补回 {mean_pct:.2f}%，{shot}/{len(images)} 帧处理。')


# ---------------------------------------------------------------------------
# ⑤ H3 条件 · 空 latent
# ---------------------------------------------------------------------------
class XYFaceRefStep5Cond:
    CATEGORY = 'XY/人脸分步'
    FUNCTION = 'run'
    RETURN_TYPES = ('CONDITIONING', 'LATENT', 'STRING')
    RETURN_NAMES = ('conditioning', 'latent', 'report')
    DESCRIPTION = ('⑤ 用参考脸 + 提示词构造 H3 参考条件，并按脸块尺寸建一张空的 AV latent。'
                   '接原生 BasicGuider / BasicScheduler / SamplerCustomAdvanced。')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'h3_context': ('MINIMAX_H3_CONTEXT',),
            'crops': ('IMAGE',),
            'ref_face': ('IMAGE',),
            'prompt': ('STRING', {'multiline': True, 'default':
                                  'Refine the face in this video crop. Preserve identity, expression, gaze, mouth movement, lighting and motion. Natural facial detail; no new motion or camera changes.'}),
        }}

    def run(self, h3_context, crops, ref_face, prompt):
        started = time.perf_counter()
        height, width = int(crops.shape[1]), int(crops.shape[2])
        _log(5, f'开始：H3 条件，{len(crops)} 帧，画布 {width}×{height}')
        bundle = SimpleNamespace(clip=h3_context.clip, video_vae=h3_context.video_vae,
                                 audio_vae=h3_context.audio_vae)
        with torch.inference_mode():
            conditioning, latent, resolved = core._xy_reference_conditioning(
                bundle, prompt, width, height, len(crops), 'match',
                [core._MediaInput(1, 'image', ref_face)])
        elapsed = time.perf_counter() - started
        _log(5, f'完成：latent 已建，用时 {elapsed:.1f}s')
        return (conditioning, latent,
                f'⑤ H3 条件完成（{elapsed:.1f}s）：{_tensor_stats("crops", crops)}，参考图 1 张。\n'
                f'提示词（去时间标签后）：{resolved[:200]}')


# ---------------------------------------------------------------------------
# ⑥ 脸块编码并入 latent
# ---------------------------------------------------------------------------
class XYFaceRefStep6Encode:
    CATEGORY = 'XY/人脸分步'
    FUNCTION = 'run'
    RETURN_TYPES = ('LATENT', 'STRING')
    RETURN_NAMES = ('latent', 'report')
    DESCRIPTION = ('⑥ 用视频 VAE 编码脸块，替换 ⑤ 空 latent 的视频成员（音频成员保持空）。'
                   '形状不匹配会在这里直接报错，不会静默出一个错位的成品。')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'h3_context': ('MINIMAX_H3_CONTEXT',),
            'latent': ('LATENT',),
            'crops': ('IMAGE',),
            'free_vram': ('BOOLEAN', {'default': True, 'tooltip': '编码前把模型从显存卸下，给 VAE 腾地方（原一体化节点一直这么做）。'}),
        }}

    def run(self, h3_context, latent, crops, free_vram):
        import comfy.model_management as mm
        import comfy.nested_tensor
        started = time.perf_counter()
        _log(6, f'开始：编码脸块 {_tensor_stats("crops", crops)}')
        if free_vram:
            mm.soft_empty_cache()
        with torch.inference_mode():
            encoded = h3_context.video_vae.encode(crops[..., :3])
            members = list(latent['samples'].unbind())
            if tuple(encoded.shape) != tuple(members[0].shape):
                raise ValueError(
                    f'⑥ 脸块编码形状不匹配：编码 {tuple(encoded.shape)} / 空 latent {tuple(members[0].shape)}。'
                    '通常是帧数没对齐 5+17k（用 ⑧ 分段切片补齐）或画布尺寸与 ⑤ 不一致。')
            members[0] = encoded.to(members[0].device, members[0].dtype)
            latent['samples'] = comfy.nested_tensor.NestedTensor(tuple(members))
        elapsed = time.perf_counter() - started
        _log(6, f'完成：latent 视频成员 {tuple(encoded.shape)}，用时 {elapsed:.1f}s')
        return (latent, f'⑥ 编码完成（{elapsed:.1f}s）：视频成员 {tuple(encoded.shape)}；'
                        f'音频成员保持空（{tuple(members[1].shape)}）。')


# ---------------------------------------------------------------------------
# ⑦ 解码后处理
# ---------------------------------------------------------------------------
class XYFaceRefStep7Trim:
    CATEGORY = 'XY/人脸分步'
    FUNCTION = 'run'
    RETURN_TYPES = ('IMAGE', 'STRING')
    RETURN_NAMES = ('crops', 'report')
    DESCRIPTION = ('⑦ 解码结果截回真实帧数（H3 会多补到 5+17k 帧），并按权重把填充图的高频补回，'
                   '抵消 VAE 16 倍压缩。')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'decoded': ('IMAGE',),
            'crops': ('IMAGE',),
            'count': ('INT', {'default': 0, 'min': 0, 'max': 20000, 'step': 1,
                              'tooltip': '要保留的帧数；0＝取两者较小值。接 ⑧ 的 frames。'}),
            'detail': ('FLOAT', {'default': 0.5, 'min': 0.0, 'max': 1.0, 'step': 0.05,
                                 'tooltip': '高频补回权重，0＝不补。'}),
        }}

    def run(self, decoded, crops, count, detail):
        started = time.perf_counter()
        want = int(count) if int(count) > 0 else min(len(decoded), len(crops))
        if len(decoded) < want:
            raise ValueError(f'⑦ 解码帧数不足：需要 {want} 帧，实际 {len(decoded)} 帧。')
        out = decoded[:want]
        if float(detail) > 0:
            out = core._restore_detail(out, crops[:want], float(detail), int(out.shape[2]))
        elapsed = time.perf_counter() - started
        _log(7, f'完成：{_tensor_stats("out", out)}（补细节 {float(detail):.2f}），用时 {elapsed:.1f}s')
        return (out, f'⑦ 解码后处理完成（{elapsed:.1f}s）：解码 {len(decoded)} 帧 → 截回 {want} 帧，'
                     f'高频补回权重 {float(detail):.2f}。')


# ---------------------------------------------------------------------------
# ⑧ 分段切片
# ---------------------------------------------------------------------------
class XYFaceRefStep9Slice:
    CATEGORY = 'XY/人脸分步'
    FUNCTION = 'run'
    RETURN_TYPES = ('IMAGE', 'INT', 'INT', 'STRING')
    RETURN_NAMES = ('crops', 'frames', 'padded', 'report')
    DESCRIPTION = ('⑧ 取 [start, end) 这一段脸块，并补到 H3 的 5+17k 帧网格。'
                   '整片一次跑就填 0 到总帧数；要分段就复制这段分支，每段各填一组起止。')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'crops': ('IMAGE',),
            'start': ('INT', {'default': 0, 'min': 0, 'max': 20000, 'step': 1}),
            'end': ('INT', {'default': 0, 'min': 0, 'max': 20000, 'step': 1,
                            'tooltip': '0＝到片尾。'}),
        }}

    def run(self, crops, start, end):
        import comfy_extras.nodes_minimax_h3 as h3
        total = len(crops)
        first = max(0, min(int(start), total))
        last = total if int(end) <= 0 else max(first + 1, min(int(end), total))
        segment = crops[first:last]
        padded = core._pad_frames(segment)
        _log(9, f'切片 {first}:{last}（{len(segment)} 帧）→ 补齐 {len(padded)} 帧')
        grid = h3.align_frame_count(max(5, len(segment)))
        return (padded, int(len(segment)), int(len(padded)),
                f'⑧ 分段切片：{first}:{last}，{len(segment)} 帧 → 补到 {len(padded)} 帧'
                f'（H3 网格 {grid}）。')


# ---------------------------------------------------------------------------
# ⑨ 分段合并
# ---------------------------------------------------------------------------
class XYFaceRefStep10Merge:
    CATEGORY = 'XY/人脸分步'
    FUNCTION = 'run'
    RETURN_TYPES = ('IMAGE', 'INT', 'STRING')
    RETURN_NAMES = ('crops', 'weight_after', 'report')
    DESCRIPTION = ('⑨ 把这一段的精修结果写回全片脸块；重叠区按累计次数求平均（和一体化节点的做法一致）。'
                   '多段时串联：第一段 weight_before=0，第二段接第一段的 weight_after。')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'full_crops': ('IMAGE', {'tooltip': '全片脸块（④ 的输出）。'}),
            'refined': ('IMAGE', {'tooltip': '本段精修后的脸块（⑦ 的输出）。'}),
            'start': ('INT', {'default': 0, 'min': 0, 'max': 20000, 'step': 1}),
            'weight_before': ('INT', {'default': 0, 'min': 0, 'max': 32, 'step': 1}),
        }}

    def run(self, full_crops, refined, start, weight_before):
        begin = max(0, int(start))
        count = min(len(refined), max(0, len(full_crops) - begin))
        if count <= 0:
            raise ValueError('⑨ 分段合并：区间为空，检查 start 与两路帧数。')
        out = full_crops.clone()
        weight = float(weight_before)
        out[begin:begin + count] = (out[begin:begin + count] * weight + refined[:count]) / (weight + 1.0)
        after = int(weight_before) + 1
        _log(10, f'合并 {begin}:{begin + count}，累计权重 {after}')
        return (out, after,
                f'⑨ 分段合并：{begin}:{begin + count}（{count} 帧），累计权重 {after}。')


# ---------------------------------------------------------------------------
# ⑩ 贴回原片
# ---------------------------------------------------------------------------
class XYFaceRefStep8Stitch:
    CATEGORY = 'XY/人脸分步'
    FUNCTION = 'run'
    RETURN_TYPES = ('IMAGE', 'IMAGE', 'STRING')
    RETURN_NAMES = ('images', 'mask', 'report')
    DESCRIPTION = ('⑩ 把精修后的脸块按 ② 的轨迹贴回原片，羽化椭圆遮罩，只盖脸。'
                   'mask 用来确认「贴回范围」是不是只动了脸。')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'images': ('IMAGE', {'tooltip': '原片（未修复）。'}),
            'refined': ('IMAGE', {'tooltip': '精修后的脸块（⑨ 的输出）。'}),
            'track': ('H3FACEXFORM',),
            'paste_dilation': ('INT', {'default': 16, 'min': 0, 'max': 256, 'step': 2,
                                       'tooltip': '遮罩外扩像素。只修脸 16；高 denoise 整体换头才调到 80-140。'}),
            'feather': ('INT', {'default': 6, 'min': 0, 'max': 256, 'step': 2}),
            'undetected_frames': (['fade_out', 'skip', 'composite_anyway'], {'default': 'fade_out'}),
        }}

    def run(self, images, refined, track, paste_dilation, feather, undetected_frames):
        from . import xy_face_tracking as tr
        started = time.perf_counter()
        _log(8, f'开始：贴回 {len(images)} 帧原片，脸块 {len(refined)} 帧')
        with torch.inference_mode():
            result = tr.H3FaceStitch().run(
                images.cpu(), refined.cpu(), track, paste_region='face_ellipse',
                mask_dilation=int(paste_dilation), feather=int(feather),
                colour_match=1.0, blend=1.0, undetected_frames=undetected_frames,
                return_mask=True)
        out, mask = result[0], result[1]
        if tuple(out.shape) != tuple(images[..., :3].shape):
            raise ValueError(f'⑩ 输出尺寸/帧数变了：{tuple(out.shape)} vs 原片 {tuple(images[..., :3].shape)}')
        elapsed = time.perf_counter() - started
        covered = float((mask > 0.5).float().mean().item()) * 100.0 if isinstance(mask, torch.Tensor) else 0.0
        _log(8, f'完成：{_tensor_stats("out", out)}，贴回面积 {covered:.2f}%，用时 {elapsed:.1f}s')
        if isinstance(mask, torch.Tensor) and mask.shape[-1] == 1:
            mask = mask.repeat(1, 1, 1, 3)
        return (out, mask if isinstance(mask, torch.Tensor) else out[:1],
                f'⑩ 贴回完成（{elapsed:.1f}s）：{_tensor_stats("out", out)}，'
                f'遮罩覆盖 {covered:.2f}% 画幅（应≈脸区面积）。')


STEP_NODES = {
    'XYFaceRefStep1RefCrop': XYFaceRefStep1RefCrop,
    'XYFaceRefStep2Track': XYFaceRefStep2Track,
    'XYFaceRefStep3Crop': XYFaceRefStep3Crop,
    'XYFaceRefStep4PixelFill': XYFaceRefStep4PixelFill,
    'XYFaceRefStep4bSharpen': XYFaceRefStep4bSharpen,
    'XYFaceRefStep5Cond': XYFaceRefStep5Cond,
    'XYFaceRefStep6Encode': XYFaceRefStep6Encode,
    'XYFaceRefStep7Trim': XYFaceRefStep7Trim,
    'XYFaceRefStep9Slice': XYFaceRefStep9Slice,
    'XYFaceRefStep10Merge': XYFaceRefStep10Merge,
    'XYFaceRefStep8Stitch': XYFaceRefStep8Stitch,
}

STEP_DISPLAY = {
    'XYFaceRefStep1RefCrop': 'XY ◈01 参考脸裁切',
    'XYFaceRefStep2Track': 'XY ◈02 人脸检测·跟踪',
    'XYFaceRefStep3Crop': 'XY ◈03 人脸裁切',
    'XYFaceRefStep4PixelFill': 'XY ◈04 参考像素填充',
    'XYFaceRefStep4bSharpen': 'XY ◈04b 超分后锐度回补',
    'XYFaceRefStep5Cond': 'XY ◈05 H3条件·空latent',
    'XYFaceRefStep6Encode': 'XY ◈06 脸块编码并入latent',
    'XYFaceRefStep7Trim': 'XY ◈07 解码后处理',
    'XYFaceRefStep9Slice': 'XY ◈08 分段切片',
    'XYFaceRefStep10Merge': 'XY ◈09 分段合并',
    'XYFaceRefStep8Stitch': 'XY ◈10 贴回原片',
}
