"""XY 人脸提取 · 局部替换修复 · 贴回原片（自包含版）。

从 ComfyUI-FeiHou-Easy-H3 的 `face_refine.py` 移植（作者 FeiHou，跟踪与缝合部分
来自 Carasibana/ComfyUI-H3-FaceRefine，MIT，见 LICENSE-FaceRefine.txt）。
只保留一个整节点：检测裁脸 → 只对人脸小图采样 → 椭圆遮罩贴回全帧。

与原版的差别只有依赖：
  * 跟踪/缝合模块改为同包内的 `xy_face_tracking`，不再 `from .nodes import ...`；
  * `_reference_conditioning` 换成只走「单张参考图」这条路径的本地实现
    （原函数还管视频/音频/refmod/remake，人脸精修一个都用不上）；
  * `clean_second_model` 默认关闭 —— 它要用 Easy H3 二采模型的 attachment，
    在别的加载器上打开会直接报错。
其余采样、分段、贴回逻辑与数值口径与原版一致。
"""
from __future__ import annotations

import gc
import math
import re
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import folder_paths
import node_helpers
import torch

_LOCK = threading.RLock()


def _detectors():
    # Schema discovery must not import optional detector libraries.
    import os
    choices = []
    for key in ('ultralytics_bbox', 'ultralytics'):
        try:
            choices.extend(folder_paths.get_filename_list(key))
        except KeyError:
            pass
    root = os.path.join(folder_paths.models_dir, 'ultralytics', 'bbox')
    if os.path.isdir(root):
        choices.extend(n for n in os.listdir(root) if n.lower().endswith('.pt'))
    choices = sorted(set(choices))
    preferred = next((n for n in choices if n.replace('\\', '/').endswith('face_yolov8m.pt')), None)
    if preferred:
        choices.remove(preferred)
        choices.insert(0, preferred)
    return choices or ['face_yolov8m.pt']


_PIXEL_FILL_MODES = ['关闭', '参考像素填充']
_LANDMARK_CACHE = {}


def _landmark_app():
    """buffalo_l 的 68 点检测器；只加载 detection + landmark_3d_68。"""
    import os
    import insightface
    root = os.path.join(folder_paths.models_dir, 'insightface')
    app = _LANDMARK_CACHE.get(root)
    if app is None:
        app = insightface.app.FaceAnalysis(
            name='buffalo_l', root=root,
            allowed_modules=['detection', 'landmark_3d_68'],
            providers=['CPUExecutionProvider'])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        _LANDMARK_CACHE[root] = app
    return app


def _big_face(app, image):
    faces = app.get(image)
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def _landmark_square(points, width, height, margin):
    x0, y0 = float(points[:, 0].min()), float(points[:, 1].min())
    x1, y1 = float(points[:, 0].max()), float(points[:, 1].max())
    side = max(x1 - x0, y1 - y0) * float(margin)
    side = min(max(side, 8.0), float(min(width, height)))
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    x = min(max(cx - side * 0.5, 0.0), width - side)
    y = min(max(cy - side * 0.5, 0.0), height - side)
    return x, y, side


def _crop_to_canvas(image, points, box, edge):
    import cv2
    import numpy as np
    x, y, side = box
    scale = float(edge) / side
    matrix = np.array([[scale, 0.0, -x * scale], [0.0, scale, -y * scale]], np.float32)
    crop = cv2.warpAffine(image, matrix, (edge, edge), flags=cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_REFLECT)
    ones = np.ones((len(points), 1), np.float32)
    return crop, np.hstack([points.astype(np.float32), ones]) @ matrix.T


def _warp_piecewise(ref_crop, src_points, dst_points, edge, tri=None):
    """参考脸按 68 点分段仿射扭曲到目标几何。

    先做一次全局相似变换铺底（凸包外不留黑边），再按三角形逐块覆盖。
    每个三角形只重采样它自己的外接框（旧版按整幅脸框采样 76 次，是这一步卡死的主因）。
    """
    import cv2
    import numpy as np
    if tri is None:
        from scipy.spatial import Delaunay
        tri = Delaunay(src_points).simplices
    base_matrix, _ = cv2.estimateAffinePartial2D(src_points, dst_points, method=cv2.LMEDS)
    if base_matrix is None:
        base_matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32)
    out = cv2.warpAffine(ref_crop, base_matrix, (edge, edge), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
    acc = np.zeros((edge, edge, 3), np.float32)
    weight = np.zeros((edge, edge), np.float32)
    for simplex in tri:
        s = src_points[simplex].astype(np.float32)
        d = dst_points[simplex].astype(np.float32)
        if cv2.contourArea(d) < 1.0:
            continue
        bx0 = max(0, int(np.floor(d[:, 0].min())))
        by0 = max(0, int(np.floor(d[:, 1].min())))
        bx1 = min(edge, int(np.ceil(d[:, 0].max())) + 1)
        by1 = min(edge, int(np.ceil(d[:, 1].max())) + 1)
        bw, bh = bx1 - bx0, by1 - by0
        if bw <= 1 or bh <= 1:
            continue
        matrix = cv2.getAffineTransform(s, d)
        matrix[0, 2] -= bx0
        matrix[1, 2] -= by0
        patch = cv2.warpAffine(ref_crop, matrix, (bw, bh), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)
        poly = np.zeros((bh, bw), np.uint8)
        cv2.fillConvexPoly(poly, np.int32(np.round(d - np.array([bx0, by0], np.float32))), 255)
        m = poly.astype(np.float32) * (1.0 / 255.0)
        acc[by0:by1, bx0:bx1] += patch.astype(np.float32) * m[..., None]
        weight[by0:by1, bx0:bx1] += m
    cover = weight > 0
    if cover.any():
        piece = acc / np.maximum(weight[..., None], 1e-6)
        out = np.where(cover[..., None], piece, out.astype(np.float32))
    return np.clip(out, 0, 255).astype(np.uint8)


def _face_mask(points, edge, feather, keep_mouth=True):
    import cv2
    import numpy as np
    oval = np.int32(np.round(points[list(range(0, 17)) + list(range(26, 16, -1))]))
    mask = np.zeros((edge, edge), np.uint8)
    cv2.fillPoly(mask, [oval], 255)
    if keep_mouth:
        cv2.fillPoly(mask, [np.int32(np.round(points[60:68]))], 0)
    ksize = max(3, int(edge * float(feather)) | 1)
    return cv2.GaussianBlur(mask, (ksize, ksize), 0).astype(np.float32) / 255.0


def _points_from_source(app, source_bgr, box, edge, pad=0.75, max_side=384):
    """在 ② 给的框附近裁一小块检测 68 点，再映射进画布坐标。

    整帧检测时 87px 的脸会被 insightface 内部缩到 53px 左右，常常检不到；
    裁块放大到 384 后再检，脸有 170px 上下，又快又稳。
    """
    import cv2
    import numpy as np
    h, w = source_bgr.shape[:2]
    x, y, bw, bh = [float(v) for v in box]
    side = max(bw, bh) * (1.0 + pad)
    cx, cy = x + bw * 0.5, y + bh * 0.5
    x0 = int(max(0, round(cx - side * 0.5)))
    y0 = int(max(0, round(cy - side * 0.5)))
    x1 = int(min(w, round(cx + side * 0.5)))
    y1 = int(min(h, round(cy + side * 0.5)))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    patch = source_bgr[y0:y1, x0:x1]
    scale = float(max_side) / float(max(patch.shape[:2]))
    if scale > 1.02:
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    elif scale < 0.98:
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
    face = _big_face(app, patch)
    if face is None or len(face.landmark_3d_68) != 68:
        return None
    points = face.landmark_3d_68[:, :2].astype(np.float32) / scale
    points[:, 0] += x0
    points[:, 1] += y0
    points[:, 0] = (points[:, 0] - x) * (float(edge) / max(bw, 1e-6))
    points[:, 1] = (points[:, 1] - y) * (float(edge) / max(bh, 1e-6))
    return points


def _ref_pixel_fill(crops, reference_face, transform, edge, alpha=0.92,
                    sigma=14.0, feather=0.055, margin=1.25, images=None):
    """把参考图的脸按目标每帧的 68 点填进脸块，只填脸区，低频仍来自目标。

    参考脸按原始像素取，不先缩到画布再放大：放大出来的高频是插值，填进去只会更糊。
    返回 (crops, 报告)。任一步失败都保留原脸块，不中断整条链路。
    """
    import cv2
    import numpy as np
    from scipy.spatial import Delaunay
    if not isinstance(crops, torch.Tensor) or crops.ndim != 4:
        return crops, '参考像素填充跳过：脸块形状异常。'
    try:
        app = _landmark_app()
    except Exception as exc:
        return crops, '参考像素填充跳过：insightface 不可用（%s）。' % exc
    ref = reference_face[0] if reference_face.ndim == 4 else reference_face
    ref_rgb = np.clip(ref.detach().float().cpu().numpy(), 0.0, 1.0)
    ref_bgr = cv2.cvtColor((ref_rgb * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
    ref_face = _big_face(app, ref_bgr)
    if ref_face is None:
        return crops, '参考像素填充跳过：参考图未检测到 68 点。'
    ref_points = ref_face.landmark_3d_68[:, :2].astype(np.float32)
    ref_box = _landmark_square(ref_points, ref_bgr.shape[1], ref_bgr.shape[0], margin)
    native = max(64, int(round(ref_box[2])))
    ref_crop, ref_mapped = _crop_to_canvas(ref_bgr, ref_points, ref_box, native)
    triangles = Delaunay(ref_mapped).simplices
    scale = float(edge) / 1088.0
    sigma_px = max(1.0, float(sigma) * scale)
    detected = list(transform.get('detected') or [True] * len(crops))
    source_frames = list(transform.get('source') or [])
    boxes = list(transform.get('boxes') or [])
    total = len(crops)
    out = torch.empty_like(crops, device='cpu')
    filled = from_source = fallback = skipped = 0
    delta = 0.0
    for index in range(total):
        frame = crops[index].detach().float().cpu().clamp(0.0, 1.0).numpy()
        out[index] = torch.from_numpy(frame)
        if index < len(detected) and not detected[index]:
            skipped += 1
            continue
        bgr = None
        dst_points = None
        if images is not None and index < len(source_frames) and index < len(boxes):
            frame_index = int(source_frames[index])
            if 0 <= frame_index < len(images):
                source_rgb = np.clip(images[frame_index].detach().float().cpu().numpy(), 0.0, 1.0)
                source_bgr = cv2.cvtColor((source_rgb * 255.0).round().astype(np.uint8),
                                          cv2.COLOR_RGB2BGR)
                dst_points = _points_from_source(app, source_bgr, boxes[index], edge)
                if dst_points is not None:
                    from_source += 1
        if dst_points is None:
            bgr = cv2.cvtColor((frame * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
            face = _big_face(app, bgr)
            if face is not None and len(face.landmark_3d_68) == 68:
                dst_points = face.landmark_3d_68[:, :2].astype(np.float32)
                fallback += 1
        if dst_points is None:
            skipped += 1
            continue
        warped = _warp_piecewise(ref_crop, ref_mapped, dst_points, edge, triangles)
        mask = _face_mask(dst_points, edge, feather)
        inside = mask > 0.5
        if inside.sum() < 64:
            skipped += 1
            continue
        if bgr is None:
            bgr = cv2.cvtColor((frame * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        src_f = bgr.astype(np.float32)
        warped_f = warped.astype(np.float32)
        low = cv2.GaussianBlur(src_f, (0, 0), sigma_px)
        high_ref = warped_f - cv2.GaussianBlur(warped_f, (0, 0), sigma_px)
        high_ref -= high_ref[inside].mean(axis=0)
        blend = (mask * float(alpha))[..., None]
        comp = low + high_ref * blend + (src_f - low) * (1.0 - blend)
        comp = np.clip(comp, 0, 255)
        delta += float(np.abs(comp[inside] - src_f[inside]).mean())
        comp_rgb = cv2.cvtColor(comp.astype(np.uint8), cv2.COLOR_BGR2RGB)
        out[index] = torch.from_numpy(comp_rgb.astype(np.float32) / 255.0)
        filled += 1
    if filled == 0:
        return crops, (f'参考像素填充未生效：{total} 帧里 68 点一帧都没检出'
                       f'（跳过 {skipped} 帧）。参考图脸 {native}px。')
    result = out.to(crops.device, crops.dtype)
    return result, (f'参考像素填充：{filled}/{total} 帧按 68 点对齐填入参考脸高频'
                    f'（原帧检出 {from_source} 帧，画布回退 {fallback} 帧，跳过 {skipped} 帧；'
                    f'参考脸按原生 {native}px 取；alpha={float(alpha):.2f}，'
                    f'脸区平均改动 {delta / max(filled, 1):.1f}/255）。')


def _restore_detail(decoded, source, weight, edge, sigma=14.0):
    """解码后把填充图的高频按权重补回，抵消 VAE 16 倍压缩的细节损失。"""
    import cv2
    import numpy as np
    if weight <= 0:
        return decoded
    shot = min(len(decoded), len(source))
    if shot == 0:
        return decoded
    sigma_px = max(1.0, float(sigma) * float(edge) / 1088.0)
    dec = decoded.detach().float().cpu().numpy()
    src = np.clip(source.detach().float().cpu().numpy(), 0.0, 1.0)
    out = dec.copy()
    for index in range(shot):
        high = src[index] - cv2.GaussianBlur(src[index], (0, 0), sigma_px)
        out[index] = np.clip(dec[index] + high * float(weight), 0.0, 1.0)
    return torch.from_numpy(out).to(decoded.device, decoded.dtype)


def _windows(start, end, limit, overlap=17):
    while start < end:
        stop = min(start + limit, end)
        yield start, stop
        if stop == end:
            break
        start = stop - overlap


def _pad_frames(frames):
    from comfy_extras import nodes_minimax_h3 as h3
    target = h3.align_frame_count(max(5, len(frames)))
    return torch.cat((frames, frames[-1:].expand(target-len(frames), -1, -1, -1)), 0) if target > len(frames) else frames


def _release(model, context):
    import comfy.model_management as mm
    for patcher in (model, getattr(context.clip, 'patcher', None),
                    getattr(context.video_vae, 'patcher', None), getattr(context.audio_vae, 'patcher', None)):
        if patcher is not None:
            mm.unload_model_and_clones(patcher, unload_additional_models=False)
    gc.collect()
    mm.soft_empty_cache()


def _audio_window(audio, first_frame, frame_count, padded_frames, fps):
    """Use source-video time, including overlap; never repeat speech for grid padding."""
    wave = audio['waveform'].detach().cpu()
    sr = int(audio['sample_rate'])
    first = round(first_frame * sr / fps)
    last = round((first_frame + frame_count) * sr / fps)
    size = round(padded_frames * sr / fps)
    result = wave.new_zeros((1, wave.shape[1], size))
    clip = wave[..., first:min(last, wave.shape[-1])]
    copied = min(clip.shape[-1], size)
    result[..., :copied] = clip[..., :copied]
    return {'waveform': result, 'sample_rate': sr}


def _lock_target_audio(latent, audio_vae, audio):
    # Native ComfyUI H3 interprets an all-zero audio mask as clean conditioning.
    # No global model monkey-patch and no legacy lock flag are needed.
    from comfy_extras.nodes_minimax_h3 import _encode_ref_audio
    from comfy.nested_tensor import NestedTensor
    video, template = latent['samples'].unbind()
    encoded, _ = _encode_ref_audio(audio_vae, audio)
    if encoded.shape[:-1] != template.shape[:-1]:
        raise ValueError('音频锁定失败：音频 VAE 与 H3 音频 latent 形状不兼容。')
    locked = torch.zeros_like(template)
    length = min(encoded.shape[-1], template.shape[-1])
    locked[..., :length] = encoded[..., :length].to(locked)
    return {**latent, 'samples': NestedTensor((video, locked)),
            'noise_mask': NestedTensor((torch.ones_like(video), torch.zeros_like(locked)))}


# Same steps as the Setup node's resolution menu.
CANVAS_SIZES = ('360P', '416P', '480P', '540P', '640P', '720P', '768P', '832P', '928P', '1024P', '1080P')


def _canvas_edge(value) -> int:
    """'540P' -> 544: the square crop edge, aligned to H3's 32-pixel grid (legacy '512'/'768' accepted)."""
    digits = ''.join(ch for ch in str(value) if ch.isdigit())
    if not digits:
        raise ValueError(f'无效的精修画布尺寸：{value!r}')
    return max(256, int(int(digits) / 32 + 0.5) * 32)


def _prepare_reference_face(tr, image, detector, confidence, crop_factor, size):
    """Largest detected face, square crop without changing its aspect ratio."""
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or not len(image) or image.shape[-1] < 3:
        raise ValueError('参考人脸必须为非空 IMAGE 图像。')
    frame = image[:1, ..., :3].detach().cpu()
    model = tr._load_detector(detector)
    prediction = model.predict(tr._to_bgr_u8(frame[0]), conf=confidence, verbose=False)[0]
    boxes = prediction.boxes.xyxy.tolist() if prediction.boxes is not None else []
    height, width = frame.shape[1:3]
    valid = []
    for box in boxes:
        if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
            continue
        x1, y1, x2, y2 = box
        x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
        y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
        if x2 > x1 and y2 > y1:
            valid.append((x1, y1, x2, y2))
    if not valid:
        raise ValueError('参考图片未检测到人脸。请外接清晰人脸图，或检查检测模型和阈值。')
    x1, y1, x2, y2 = max(valid, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
    side = max(x2-x1, y2-y1) * float(crop_factor)
    if not math.isfinite(side) or side <= 0:
        raise ValueError('参考人脸裁剪范围无效。')
    square = ((x1+x2-side)/2, (y1+y2-side)/2, side, side)
    # Border extension preserves a square field near image edges instead of stretching a clipped rectangle.
    cropped = tr._affine_crop(frame, square, size, size)
    return cropped, f'参考图检测到 {len(valid)} 张脸，选取最大脸，按裁剪范围 {crop_factor:g} 裁至 {size}×{size}。'


# ---------------------------------------------------------------------------
# 参考条件构造（只走单张参考图路径）
# ---------------------------------------------------------------------------

@dataclass
class _MediaInput:
    """一条参考素材。与原版同序位构造：_MediaInput(1, 'image', tensor)。"""
    input_index: int
    media_type: str
    value: Any = None
    audio_trim: str = ""


_REF_PLACEHOLDER_RE = re.compile(r"__MINIMAX_H3_REF_(\d+)__")

# 行首时间标签（「[0.0s-2.0s] 动作」）。人脸小图上没有时间轴，标签留着只会污染提示词，
# 所以照 Easy H3 `timed_prompt.strip_time_tags` 的口径剥掉：四种括号全认、s 可省，
# 且必须 终点 > 起点 才算标签（避免把「1-2 层」这类正文误伤）。
_TIME = r"\d+(?::\d{1,2}){0,2}(?:\.\d+)?"
_OPEN = r"[\[\(【（]"
_CLOSE = r"[\]\)】）]"
_OPT = rf"{_OPEN}[ \t]*"
_CLT = rf"[ \t]*{_CLOSE}"
_TIME_TAG_RE = re.compile(
    rf"(?P<lead>.*?)(?:"
    rf"{_OPT}(?P<a>{_TIME})s?[ \t]*[-–—~～至到][ \t]*(?P<b>{_TIME})s?{_CLT}"
    rf"|(?P<a2>{_TIME})s[ \t]*[-–—~～至到][ \t]*(?P<b2>{_TIME})s"
    rf")[ \t]*")


def _seconds(value):
    total = 0.0
    for part in str(value).split(":"):
        total = total * 60 + float(part.rstrip("s"))
    return total


def _untag_line(line):
    match = _TIME_TAG_RE.match(line)
    if not match:
        return None
    a = match["a"] if match["a"] is not None else match["a2"]
    b = match["b"] if match["b"] is not None else match["b2"]
    if _seconds(b) <= _seconds(a):
        return None
    return match["lead"] + line[match.end():]


def _strip_time_tags(text):
    if not isinstance(text, str) or not any(_untag_line(l) for l in text.split("\n")):
        return text
    lines = []
    for line in text.split("\n"):
        stripped = _untag_line(line)
        lines.append(stripped if stripped is not None else line)
    return "\n".join(lines)


def _xy_reference_conditioning(bundle, prompt, width, height, length, ref_image_size, items):
    """Build H3 reference conditioning for face refinement (pictures only).

    Mirrors the image branch of Easy H3's `_reference_conditioning` exactly:
    same resize rule (`match` fits the reference to the output pixel area and
    never enlarges), same 32-pixel canvas alignment, same `minimax_refs`
    block layout.  Videos, audio, refmod data and remake never occur here, so
    those branches are not carried over.
    """
    from comfy_extras import nodes_minimax_h3 as h3

    latent, _frame_count = h3._empty_av_latent(width, height, length)
    images = [item for item in items if item.media_type == "image"]
    if not images:
        raise ValueError("人脸精修需要一张参考图。")
    ref_items = []
    ref_blocks = []
    tag_by_input = {}

    for ordinal, item in enumerate(images, start=1):
        image = item.value
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("Image references must be IMAGE tensors")
        image_h, image_w = image.shape[1], image.shape[2]
        size_mode = str(ref_image_size or "match").strip().lower()
        if size_mode in {"match", "匹配"}:
            scale = min(1.0, math.sqrt((width * height) / max(1, image_w * image_h)))
        else:
            try:
                short_edge = int(size_mode)
            except ValueError:
                short_edge = int(getattr(h3, "REF_IMAGE_SHORT_EDGE", 2048))
            scale = min(1.0, short_edge / max(1, min(image_w, image_h)))
        target_w = max(h3.CANVAS_MULTIPLE, round(image_w * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
        target_h = max(h3.CANVAS_MULTIPLE, round(image_h * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
        resized = h3._resize(image[:1], target_w, target_h, "disabled")
        ref_items.append({"type": "image", "data": resized})
        image_latent = bundle.video_vae.encode(resized)
        ref_blocks.append({"kind": "image", "latent_h": target_h // 16,
                           "latent_w": target_w // 16, "latent": image_latent})
        tag_by_input[item.input_index] = f"<Picture {ordinal}>"

    resolved_prompt = _REF_PLACEHOLDER_RE.sub(
        lambda match: tag_by_input.get(int(match.group(1)), ""), str(prompt or ""))
    resolved_prompt = _strip_time_tags(resolved_prompt)
    tokens = bundle.clip.tokenize(resolved_prompt, minimax_ref_items=ref_items)
    conditioning = bundle.clip.encode_from_tokens_scheduled(tokens)
    conditioning = node_helpers.conditioning_set_values(conditioning, {"minimax_refs": ref_blocks})
    return conditioning, latent, resolved_prompt


# 三档实测参数组（近景 549px 正脸实测；目标脸越小越只能做轻度修复）。
# 原脸修复：参考图是同一个人物的近景，低 denoise 只补细节，身份与发型保持不变。
# 脸部替换：中 denoise 换五官，贴回只盖脸所以发型留着。
# 头部替换：高 denoise + 大贴回 + 紧裁参考图，连发型整头换掉。
_SWAP_PRESETS = {
    '自定义（按上面参数）': None,
    '原脸修复': {'denoise': 0.35, 'paste_dilation': 16, 'ref_crop_factor': 2.5,
                'desc': '同人近景还原糊脸，身份不变'},
    '脸部替换': {'denoise': 0.60, 'paste_dilation': 16, 'ref_crop_factor': 4.0,
                'desc': '只换五官，保留原发型'},
    '头部替换': {'denoise': 1.00, 'paste_dilation': 100, 'ref_crop_factor': 1.6,
                'desc': '连发型整头替换'},
}
_SWAP_DEFAULT = '自定义（按上面参数）'


class XYFaceRefine:
    CATEGORY = 'XY'
    FUNCTION = 'refine'
    RETURN_TYPES = ('IMAGE', 'AUDIO', 'FLOAT', 'STRING')
    RETURN_NAMES = ('images', 'audio', 'fps', 'report')
    DESCRIPTION = ('H3 face crop / refine / stitch: detect a face per frame, sample only the face crop, '
                   'paste it back through a feathered elliptical mask. Original audio passes through. '
                   'Self-contained port of the Easy H3 node (no FeiHou package needed).')

    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers
        return {'required': {
            'images': ('IMAGE',), 'model': ('MODEL',), 'h3_context': ('MINIMAX_H3_CONTEXT',),
            'enabled': ('BOOLEAN', {'default': True}),
            'detector': (_detectors(),),
            'target': (['largest_face', 'reference_identity'],),
            'denoise': ('FLOAT', {'default': 0.25, 'min': 0.0, 'max': 1.0, 'step': 0.01}),
            'steps': ('INT', {'default': 8, 'min': 1, 'max': 100}),
            'seed': ('INT', {'default': 0, 'min': 0, 'max': 0xffffffffffffffff}),
            'advanced': ('BOOLEAN', {'default': False}),
            'canvas_size': (list(CANVAS_SIZES), {'default': '768P', 'tooltip': '精修画布边长（正方形人脸裁剪），选项与 Setup 的分辨率档位一致；实际边长按 32 对齐。'}),
            'confidence': ('FLOAT', {'default': 0.35, 'min': 0.05, 'max': 0.95, 'step': 0.05}),
            'crop_factor': ('FLOAT', {'default': 1.3, 'min': 1.2, 'max': 5.0, 'step': 0.1, 'tooltip': '裁切框相对人脸框的倍数。1.3＝脸占画布约 77%，latent 里脸的有效格数最多；2.5＝脸只占 40%，小脸会被白白压掉一半分辨率。'}),
            'chunk_frames': (['不分段', '240', '192', '120', '72'], {'default': '不分段'}),
            'sampler_name': (comfy.samplers.KSampler.SAMPLERS, {'default': 'euler'}),
            'scheduler': (comfy.samplers.SCHEDULER_NAMES, {'default': 'simple'}),
            'prompt': ('STRING', {'default': 'Refine the face in this video crop. Preserve identity, expression, gaze, mouth movement, lighting and motion. Natural facial detail; no new motion or camera changes.', 'multiline': True}),
            'force_offload': ('BOOLEAN', {'default': True}),
            # Append only: existing workflows serialize widgets by position.
            'audio_lock': ('BOOLEAN', {'default': False, 'tooltip': 'Experimental: condition face sampling on the connected, time-aligned original audio. Not a guaranteed lip-sync correction.'}),
            'clean_second_model': ('BOOLEAN', {'default': False, 'tooltip': 'Use the recorded pre-LoRA second-pass base of Easy H3. 原生 UNETLoader 没有该记录，打开会直接报错，请保持关闭。'}),
            'face_mode': (['单人', '多人'], {'default': '单人', 'tooltip': '单人：修复一条人脸轨迹。多人：逐脸采样并按每张脸自己的遮罩合成。'}),
            'max_faces': ('INT', {'default': 2, 'min': 2, 'max': 8, 'step': 1, 'tooltip': 'Maximum faces in multi mode. Sampling is sequential to keep peak VRAM stable. Without a reference batch, ranked faces are tracked.'}),
            # 末尾追加，旧工作流的 widgets_values 按位置反序列化不受影响。
            'ref_crop_factor': ('FLOAT', {'default': 0.0, 'min': 0.0, 'max': 5.0, 'step': 0.1, 'tooltip': '参考图裁剪范围；0＝跟随 crop_factor。参考图人脸占比大于目标时调大（如 3.5-4.0），可避免换上的头部偏大。'}),
            'paste_dilation': ('INT', {'default': 16, 'min': 0, 'max': 256, 'step': 2, 'tooltip': '贴回遮罩向外扩张的像素（源画面像素）。要高 denoise 整体换头/换发色时调到 80-140，让椭圆盖住整个头部；只修脸保持 16。'}),
            # 一键参数组；放末尾，旧工作流按位置反序列化不受影响（缺项取默认＝自定义）。
            'swap_mode': (list(_SWAP_PRESETS.keys()), {'default': _SWAP_DEFAULT, 'tooltip': '原脸修复：参考图用同一个人物的近景，还原远景/糊脸，身份与发型都不变。脸部替换：只换五官，保留原发型。头部替换：连发型整头换掉。自定义：完全按上面的 denoise／贴回扩张／参考裁剪。'}),
            # 末尾追加：参考像素填充。原片不进采样器，只把参考脸按 68 点填进脸块。
            'pixel_fill': (_PIXEL_FILL_MODES, {'default': '参考像素填充', 'tooltip': '参考像素填充：把参考图的脸按每帧 68 点扭曲后填进人脸块（低频仍取原脸，只有皮肤/睫毛/唇纹等高频来自参考），再低 denoise 重采样。关闭＝只靠参考 latent 条件，模型会重新“长”五官。'}),
            'pixel_fill_alpha': ('FLOAT', {'default': 0.92, 'min': 0.0, 'max': 1.0, 'step': 0.01, 'tooltip': '填充时参考高频的占比；1.0＝完全用参考纹理，0.6 左右更保守。'}),
            'pixel_fill_detail': ('FLOAT', {'default': 0.5, 'min': 0.0, 'max': 1.0, 'step': 0.05, 'tooltip': '解码后把填充图高频补回的权重，用于抵消 VAE 16 倍压缩。0＝不补。'}),
        }, 'optional': {'reference_face': ('IMAGE',), 'reference_faces': ('IMAGE',), 'audio': ('AUDIO',)}}

    def refine(self, images, model, h3_context, enabled=True, detector='face_yolov8m.pt',
               target='largest_face', denoise=0.25, steps=8, seed=0, advanced=False,
               canvas_size='768P', confidence=0.35, crop_factor=2.5, chunk_frames='不分段',
               sampler_name='euler', scheduler='simple', prompt='', force_offload=True,
               reference_face=None, audio=None, audio_lock=False, clean_second_model=False,
               face_mode='single', max_faces=2, reference_faces=None, ref_crop_factor=0.0,
               paste_dilation=16, swap_mode=_SWAP_DEFAULT,
               pixel_fill='参考像素填充', pixel_fill_alpha=0.92, pixel_fill_detail=0.5):
        # Independent of original-audio reference slicing: only explicitly supplied final audio is passed through.
        fps = float(h3_context.fps)
        preset = _SWAP_PRESETS.get(str(swap_mode))
        note = ''
        if preset:
            denoise = float(preset['denoise'])
            paste_dilation = int(preset['paste_dilation'])
            ref_crop_factor = float(preset['ref_crop_factor'])
            note = (f'【{swap_mode}：{preset["desc"]}】参数组 denoise={denoise:.2f}／'
                    f'贴回扩张={paste_dilation}／参考裁剪={ref_crop_factor:.1f}，'
                    f'已覆盖上面三个手动参数。\n')
        if not enabled or denoise <= 0:
            return images, audio, fps, '已跳过人脸精修；原画面和原音频保持不变。'
        if images.ndim != 4 or len(images) == 0:
            raise ValueError('人脸精修需要非空 IMAGE 视频帧。')
        if reference_face is None:
            reference_face = getattr(h3_context, 'reference_image_1', None)
        if target == 'reference_identity' and reference_face is None and not isinstance(reference_faces, torch.Tensor):
            raise ValueError('参考图匹配模式需要连接 reference_face。')
        if clean_second_model:
            getter = getattr(model, 'get_attachment', None)
            base = getter('feihou_h3_clean_second_base') if getter else None
            if base is None:
                raise ValueError('未找到二采基础模型记录。原生 UNETLoader 没有该记录，请关闭「使用纯净二采模型」。')
            # Shared weight storage: eject the active regular/bypass branch before
            # switching, even when optional post-sampling cache cleanup is disabled.
            import comfy.model_management as mm
            mm.unload_model_and_clones(model, unload_additional_models=False)
            model = base.clone()
        if audio_lock:
            wave = audio.get('waveform') if isinstance(audio, dict) else None
            if (not isinstance(wave, torch.Tensor) or wave.ndim != 3 or wave.shape[0] != 1
                    or wave.shape[1] not in (1, 2) or wave.shape[-1] == 0
                    or not isinstance(audio.get('sample_rate'), (int, float)) or audio['sample_rate'] <= 0):
                raise ValueError('音频约束需要连接与视频从第 0 帧对齐的原音频（单条单声道或立体声音频）。')
            if not hasattr(getattr(model, 'model', None), '_denoise_mask_values'):
                raise ValueError('当前模型/ComfyUI 不支持 H3 原生音频遮罩；请更新 ComfyUI 或关闭音频约束。')
        multi = str(face_mode).lower() in ('multi', '多人')
        if multi:
            try:
                max_faces = max(2, min(8, int(max_faces)))
            except (TypeError, ValueError):
                raise ValueError('多人模式的最大人脸数必须是 2 到 8 之间的整数。')

        # A ComfyUI IMAGE batch is used for identity references in multi mode.
        # Frame 0 maps to person 1, frame 1 to person 2, and so on. The old
        # reference_face socket remains valid for a single face and can also
        # provide the batch for graphs that already send an IMAGE batch there.
        reference_batch = None
        if multi:
            candidate = reference_faces if isinstance(reference_faces, torch.Tensor) else None
            if candidate is None and isinstance(reference_face, torch.Tensor) and len(reference_face) > 1:
                candidate = reference_face
            if candidate is not None:
                if candidate.ndim != 4 or candidate.shape[-1] < 3 or len(candidate) == 0:
                    raise ValueError('多人参考图必须是非空 IMAGE 批次，每帧对应一个人物。')
                reference_batch = candidate

        with _LOCK, torch.inference_mode():
            from . import xy_face_tracking as tr
            try:
                if not multi:
                    single = self._run(tr, images, model, h3_context, detector, target, denoise,
                                     steps, seed, canvas_size, confidence, crop_factor,
                                     chunk_frames, sampler_name, scheduler, prompt, force_offload,
                                     reference_face, audio, fps, audio_lock,
                                     ref_crop_factor=ref_crop_factor,
                                     paste_dilation=paste_dilation,
                                     pixel_fill=pixel_fill,
                                     pixel_fill_alpha=pixel_fill_alpha,
                                     pixel_fill_detail=pixel_fill_detail)
                    if note:
                        return single[0], single[1], single[2], note + single[3]
                    return single

                combined = images[..., :3].detach().cpu().clone()
                reports = []
                output_audio = audio
                output_fps = fps
                refined_count = 0
                for face_index in range(max_faces):
                    face_reference = None
                    if reference_batch is not None and face_index < len(reference_batch):
                        face_reference = reference_batch[face_index:face_index + 1]
                    elif face_index == 0 and reference_face is not None:
                        face_reference = reference_face[:1]
                    face_target = 'reference_identity' if face_reference is not None else 'largest_face'
                    refined, output_audio, output_fps, report, paste_mask = self._run(
                        tr, images, model, h3_context, detector, face_target, denoise,
                        steps, seed, canvas_size, confidence, crop_factor, chunk_frames,
                        sampler_name, scheduler, prompt, force_offload, face_reference,
                        audio, fps, audio_lock, face_index=face_index, return_mask=True,
                        ref_crop_factor=ref_crop_factor, paste_dilation=paste_dilation,
                        pixel_fill=pixel_fill, pixel_fill_alpha=pixel_fill_alpha,
                        pixel_fill_detail=pixel_fill_detail)
                    if refined is None:
                        # The tracker clamps a rank when the clip contains fewer
                        # faces. Stop before sampling that same person again.
                        break
                    mask = paste_mask.to(combined.device, dtype=combined.dtype).clamp(0, 1)
                    combined = combined * (1.0 - mask) + refined.to(combined.device) * mask
                    refined_count += 1
                    reports.append(f'人脸 {face_index + 1}: {report}')

                if refined_count == 0:
                    raise ValueError('多人模式没有找到可修复的人脸。请降低检测置信度或检查人脸检测模型。')
                return combined, output_audio, output_fps, (
                    note + f'多人脸精修完成：处理 {refined_count} 张脸，逐脸串行采样并按独立遮罩合成。\n'
                    + '\n'.join(reports)
                )
            except ImportError as exc:
                raise RuntimeError('人脸精修缺少可选依赖：ultralytics / scipy / scenedetect>=0.7'
                                   '（reference_identity 另需 insightface + onnxruntime）。') from exc
            finally:
                # These are private to the vendored helper, not another plugin's model caches.
                for det in tr._DETECTOR_CACHE.values():
                    det.to('cpu')
                tr._DETECTOR_CACHE.clear()
                tr._REC_CACHE.clear()
                if force_offload:
                    _release(model, h3_context)

    def _run(self, tr, images, model, context, detector, target, denoise, steps, seed,
             canvas_size, confidence, crop_factor, chunk_frames, sampler_name, scheduler,
             prompt, force_offload, reference_face, audio, fps, audio_lock=False,
             face_index=None, return_mask=False, ref_crop_factor=None, paste_dilation=16,
             pixel_fill='参考像素填充', pixel_fill_alpha=0.92, pixel_fill_detail=0.5):
        import comfy.model_management as mm
        import comfy.nested_tensor
        import comfy.samplers
        from comfy_extras import nodes_custom_sampler as cs
        from nodes import VAEDecode
        if force_offload:
            _release(model, context)
        # Fail clearly rather than silently smoothing across unknown cuts.
        import scenedetect  # noqa: F401 -- optional install, required for this all-in-one node
        size = _canvas_edge(canvas_size)
        limit = 0 if chunk_frames == '不分段' else int(chunk_frames)
        if limit != 0 and not 39 <= limit <= 362:
            raise ValueError('请选择有效的分段帧数。')
        reference_report = '未提供图片参考，使用视频分段的人脸裁剪帧作为参考。'
        raw_reference = reference_face
        if reference_face is not None:
            source = 'H3 context 第一张原图' if reference_face is getattr(context, 'reference_image_1', None) else '外接参考图片'
            reference_face, reference_report = _prepare_reference_face(
                tr, reference_face, detector, confidence, ref_crop_factor or crop_factor, size)
            reference_report = source + '；' + reference_report
        try:
            crops, transform, preview, report, cw, ch, count = tr.H3FaceTrackCrop().run(
                images=images.cpu(), detector=detector, confidence=confidence,
                crop_factor=crop_factor, canvas_width=size, canvas_height=size,
                canvas_mode='manual', smooth_window=21, size_smooth_window=51,
                smooth_method='gaussian', size_mode='per_frame',
                select='largest_face', identity_track=target == 'reference_identity',
                identity_reference=reference_face, cut_detection='auto (pyscenedetect)',
                select_index=int(face_index or 0))
        except ValueError as exc:
            if str(exc).startswith('No face detected in any frame'):
                if return_mask:
                    return None, audio, fps, '未检测到可修复人脸；保留原画面。\n' + str(exc), None
                return images, audio, fps, '未检测到可修复人脸；保留原画面。\n' + str(exc)
            raise
        selected_index = int(transform.get('selected_index', face_index or 0))
        if face_index is not None and reference_face is None and selected_index != int(face_index):
            # H3FaceTrackCrop reports the actual number of ranked faces. A
            # clamped rank means there is no new subject to sample.
            return None, audio, fps, (
                f'多人模式在请求第 {int(face_index) + 1} 张脸时已到达检测上限 '
                f'（实际最多 {int(transform.get("max_faces", selected_index + 1))} 张）。'
            ), None
        del preview
        report = reference_report + '\n' + report
        for det in tr._DETECTOR_CACHE.values():
            det.to('cpu')
        tr._DETECTOR_CACHE.clear()
        tr._REC_CACHE.clear()
        gc.collect()
        mm.soft_empty_cache()
        fill_report = ''
        if str(pixel_fill) != '关闭' and raw_reference is not None:
            crops, fill_report = _ref_pixel_fill(
                crops, raw_reference, transform, cw,
                alpha=float(pixel_fill_alpha), images=images)
        refined = crops.cpu().clone()
        weights = torch.zeros(len(crops))
        source_bundle = SimpleNamespace(clip=context.clip, video_vae=context.video_vae, audio_vae=context.audio_vae)
        # No new attention or per-frame model patches: inherit only what the user wired.
        working_model = model.clone()
        segment_count = 0
        source = transform.get('source', list(range(len(crops))))
        for a, b in transform.get('segments', [(0, len(crops))]):
            for start, end in _windows(a, b, limit or max(1, b-a)):
                mm.throw_exception_if_processing_interrupted()
                if not any(transform['detected'][start:end]):
                    continue
                frames = _pad_frames(crops[start:end])
                ref = reference_face if reference_face is not None else crops[start:start+1]
                local_prompt = prompt or 'Preserve the face and motion. Refine natural facial details.'
                if audio_lock:
                    local_prompt += '\nThe person speaks or sings in sync with the supplied target audio. Preserve the original mouth timing, expression and head pose. Do not invent speech.'
                conditioning, latent, _ = _xy_reference_conditioning(source_bundle, local_prompt,
                    cw, ch, len(frames), 'match', [_MediaInput(1, 'image', ref)])
                encoded = context.video_vae.encode(frames[..., :3])
                members = list(latent['samples'].unbind())
                if tuple(encoded.shape) != tuple(members[0].shape):
                    raise ValueError(f'人脸精修 latent 尺寸不匹配: {tuple(encoded.shape)} / {tuple(members[0].shape)}')
                members[0] = encoded.to(members[0].device, members[0].dtype)
                latent['samples'] = comfy.nested_tensor.NestedTensor(tuple(members))
                if audio_lock:
                    indices = source[start:end]
                    if not indices or indices != list(range(indices[0], indices[0] + end-start)):
                        raise ValueError('音频约束遇到不连续的视频帧映射，已停止以避免错位。')
                    segment_audio = _audio_window(audio, indices[0], end-start, len(frames), fps)
                    latent = _lock_target_audio(latent, context.audio_vae, segment_audio)
                    del segment_audio
                if force_offload:
                    for component in (context.clip, context.video_vae, context.audio_vae):
                        p = getattr(component, 'patcher', None)
                        if p is not None:
                            mm.unload_model_and_clones(p, unload_additional_models=False)
                    mm.soft_empty_cache()
                sigmas = cs.BasicScheduler.execute(working_model, scheduler, steps, denoise)[0]
                guider = cs.BasicGuider.execute(working_model, conditioning)[0]
                sampled = cs.SamplerCustomAdvanced.execute(cs.Noise_RandomNoise((int(seed)+segment_count) % 2**64),
                    guider, comfy.samplers.sampler_object(sampler_name), sigmas, latent)[0]
                if force_offload:
                    mm.unload_model_and_clones(working_model, unload_additional_models=False)
                # Official decoding handles AV stream selection and [B,T,H,W,C]
                # -> [B*T,H,W,C]. len(raw_vae_output) counts batches, not frames.
                decoded = VAEDecode().decode(context.video_vae, sampled)[0].cpu()
                if decoded.ndim != 4 or tuple(decoded.shape[1:]) != tuple(crops.shape[1:]):
                    raise ValueError(f'精修解码图像形状异常：{tuple(decoded.shape)}；预期 [帧数, {ch}, {cw}, 3]。')
                if len(decoded) < end-start:
                    raise ValueError(f'精修解码帧数不足：分段 {start}:{end} 需要 {end-start} 帧，实际 {len(decoded)} 帧（补齐输入 {len(frames)} 帧）；未输出截短视频。')
                decoded = decoded[:end-start]
                if float(pixel_fill_detail) > 0 and str(pixel_fill) != '关闭':
                    decoded = _restore_detail(decoded, crops[start:end],
                                              float(pixel_fill_detail), ch)
                previous = weights[start:end].view(-1,1,1,1)
                refined[start:end] = (refined[start:end]*previous + decoded)/(previous+1)
                weights[start:end] += 1
                segment_count += 1
                del frames, encoded, latent, members, conditioning, guider, sampled, decoded
                if force_offload:
                    _release(working_model, context)
        stitched = tr.H3FaceStitch().run(images.cpu(), refined, transform,
            paste_region='face_ellipse', mask_dilation=int(paste_dilation),
            feather=max(6, int(paste_dilation) // 3),
            colour_match=1.0, blend=1.0, undetected_frames='fade_out',
            return_mask=return_mask)
        result = stitched[0]
        paste_mask = stitched[1] if return_mask else None
        if result.shape != images[..., :3].shape:
            raise ValueError('人脸精修输出尺寸或帧数改变，已中止。')
        audio_report = ('已按原视频时间截取并锁定采样音频；网格补齐部分填静音。音频约束不保证逐音素口型准确。'
                        if audio_lock else '未启用音频约束。')
        if audio_lock and audio['waveform'].shape[-1] / audio['sample_rate'] < len(images) / fps:
            audio_report += ' 输入音频短于视频，不足部分仅在采样时补静音。'
        final_report = (f'人脸精修完成：{segment_count} 个采样分段；{len(result)} 帧，{fps:g} FPS。\n'
            + (fill_report + '\n' if fill_report else '')
            + audio_report + ' 原音频原样输出；未启用逐帧降噪补丁。请检查口型、身份及分段接缝。\n' + report)
        if return_mask:
            return result, audio, fps, final_report, paste_mask
        return result, audio, fps, final_report
