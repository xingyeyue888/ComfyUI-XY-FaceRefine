# -*- coding: utf-8 -*-
"""ComfyUI-XY-FaceRefine

把「参考脸 → 检测跟踪 → 裁切 → 参考像素填充 → 局部重采样 → 贴回原片」这条
小脸修复链路，拆成一步一节点的 ComfyUI 节点包（另外附一个单节点整体版）。

源码：xy_face_refine.py（整体节点 XYFaceRefine + 公共实现）
      xy_face_steps.py（分步节点 ①–⑩）
      xy_face_tracking.py（检测 · 跟踪 · 身份锁定）

本包源自 ComfyUI-FeiHou-Easy-H3 的 face-refine 部分（MIT，Copyright (c) 2026
Carasibana），见 LICENSE-FaceRefine.txt；本包内的改动同样以 MIT 发布。
"""

from .xy_face_refine import XYFaceRefine
from .xy_face_steps import STEP_NODES, STEP_DISPLAY

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

# 整体版：检测 → 裁脸 → 像素填充 → 采样 → 解码 → 贴回，全在一个节点里
NODE_CLASS_MAPPINGS["XYFaceRefine"] = XYFaceRefine
NODE_DISPLAY_NAME_MAPPINGS["XYFaceRefine"] = "XY ⑨ 人脸提取 · 局部修复 · 贴回原片"

# 分步版：同一条链路拆成 10 步，每步独立出报告与控制台耗时，用来定位卡在哪一步
NODE_CLASS_MAPPINGS.update(STEP_NODES)
NODE_DISPLAY_NAME_MAPPINGS.update(STEP_DISPLAY)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
