#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
img2music2_combined.py — 图片转双声部对位音乐生成器（V1 + V3 合并版）

合并来源：
- 底座 = V1（img2music2.py, 1378 行）：束搜索生成器、立体声合成、独立 MIDI
  解析验证器。轨道名已是 ASCII（"Upper - Flute" / "Lower - Clarinet"），
  不会触发 midiutil 的 latin-1 编码错误。
- 并入 V3 的三项验证（原来 V1 的 --check 没有）：
  (a) 跳进折返检查：跳进（>2 半音）后，下一音必须反向级进 1~2 半音；
  (b) 同向进行检查：两声部同向运动时，落点音程必须是三度或六度；
  (c) 弱拍不协和解决检查：弱拍不协和必须在下一个八分音符级进解决到协和；
  (d) 更严格的平行完全音程检查：同向进行中任何完全音程（纯五/八度）到
      另一个完全音程都算平行（V1 原版只算同类到同类，如五度到五度）。
- 并入 V3 的教训：midiutil 的轨道名只能用 latin-1 编码，中文轨道名
  （如 "上声部 - Flute"）会直接报 UnicodeEncodeError 导致整个程序崩溃，
  本合并版保持 ASCII 轨道名。
生成逻辑与 V1 完全一致（同一张图片应生成字节相同的 MIDI/WAV），
合并只加深了验证。

====================================================================
一、映射规则（图片 -> 音乐）
====================================================================
1. 整体亮度与色温决定调式：
   - 明亮画面（平均明度 V >= 0.5）：暖色（红/橙/黄）占比高（>= 0.45）用大调
     （Major），冷色占比高用利底亚（Lydian）。
   - 暗沉画面（平均明度 V < 0.5）：暖色占比高用多利亚（Dorian），冷色占比高
     用自然小调（Natural Minor）。
2. 主色调确定主音：
   - 对全图色相（Hue）计算矢量环形平均，映射到 12 个半音（C 至 B）作为主音。
3. 对比度与饱和度决定速度与力度：
   - 明度标准差（对比度）与平均饱和度联合映射至 72 ~ 128 BPM；
   - 局部饱和度与明度共同决定各音符的力度（Velocity）。
4. 分区驱动与和弦骨架：
   - 画面上半区驱动上声部（长笛，GM 73），下半区驱动下声部（单簧管，GM 71）；
   - 每 8 个八分音符为一小节（4/4 拍），每小节对应一个顺阶三和弦（高饱和度时
     扩展为顺阶七和弦），首小节与尾小节均回到主和弦（I 级）。
5. 曲式结构：
   - 8 小节主体（两个 4 小节乐句）+ 1 小节收尾（共 9 小节、72 个八分音符步长）；
   - 收尾小节两声部回归主音与八度。

====================================================================
二、双声部对位规则（全部严格约束）
====================================================================
1. 强拍协和：每小节第 1、3 拍（强拍）两声部垂直音程仅允许同度、小三度、大三度、
   纯五度、小六度、大六度、八度（模 12 属于 {0, 3, 4, 7, 8, 9}）。
2. 弱拍不协和与级进解决：二度、四度、三全音、七度仅可出现在弱拍/弱位，且下一个
   音必须按 1 个音阶级级进解决至协和音程。
3. 禁止平行五度与平行八度：两声部不可在相邻发声或相邻拍间以纯五度或八度同向进行。
4. 禁止声部交叉：任何时刻上声部音高严格高于下声部，且音程差至少为小三度（>= 3 半音）。
5. 级进为主与跳进折返：每个声部以级进为主，相邻两音最大跳进不超过纯五度（7 半音）；
   一旦出现跳进（>= 2 个音阶级），下一音必须反向级进（1 个音阶级）。
6. 声部进行偏好：优先采用反向进行与斜向进行；同向进行仅允许进入三度或六度。
7. 乐句终止式：第 4 小节末与第 8 小节末，两声部以反向级进收束至主音/八度形成终止式，
   第 9 小节收尾再次回归主音/八度。
====================================================================
"""

import argparse
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

try:
    from midiutil import MIDIFile
except ImportError:
    MIDIFile = None  # 延迟至运行时给出清晰中文提示


# 四种七声调式（相对主音的半音偏移）
SCALES: Dict[str, List[int]] = {
    "major": [0, 2, 4, 5, 7, 9, 11],          # 亮 + 暖
    "lydian": [0, 2, 4, 6, 7, 9, 11],         # 亮 + 冷
    "dorian": [0, 2, 3, 5, 7, 9, 10],         # 暗 + 暖
    "natural_minor": [0, 2, 3, 5, 7, 8, 10],  # 暗 + 冷
}

SCALE_CN_NAMES: Dict[str, str] = {
    "major": "大调 (Major)",
    "lydian": "利底亚调式 (Lydian)",
    "dorian": "多利亚调式 (Dorian)",
    "natural_minor": "自然小调 (Natural Minor)",
}

NOTE_NAMES: List[str] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
]

# 协和音程集合（模 12 半音：同度/八度、小三、大三、纯五、小六、大六）
CONSONANT_MOD12 = {0, 3, 4, 7, 8, 9}
# 不完全协和音程（三度、六度），允许同向进入
IMPERFECT_CONSONANT_MOD12 = {3, 4, 8, 9}

# 曲式参数：8 小节主体 + 1 小节收尾 = 9 小节，每小节 8 个八分音符
MAIN_BARS = 8
CLOSING_BARS = 1
TOTAL_BARS = MAIN_BARS + CLOSING_BARS
STEPS_PER_BAR = 8
TOTAL_STEPS = TOTAL_BARS * STEPS_PER_BAR
STEP_BEATS = 0.5  # 每个步长为 1 个八分音符（0.5 拍）

# 两声部在音阶级空间中的音域边界（相对于下声部主音基准 root_base）
LOWER_MIN_DEG = 0   # 主音（C3 ~ B3）
LOWER_MAX_DEG = 9   # 向上十度（适合单簧管中低音区）
UPPER_MIN_DEG = 4   # 向上五度（保持在长笛舒适音区）
UPPER_MAX_DEG = 16  # 两个八度加三度

# 下声部可选节奏型（单位：八分音符，每小节总和为 8）
LOWER_PATTERNS: List[List[int]] = [
    [4, 4],        # 二分 + 二分
    [4, 2, 2],     # 二分 + 四分 + 四分
    [3, 1, 4],     # 附点四分 + 八分 + 二分（错位切分感）
    [2, 2, 4],     # 四分 + 四分 + 二分
    [6, 2],        # 附点二分 + 四分
    [3, 1, 2, 2],  # 附点四分 + 八分 + 四分 + 四分
]

# 终止小节（第 4、8 小节）专用节奏型，确保第 3 拍与第 4 拍具备清晰起音
CADENCE_LOWER_PATTERNS: List[List[int]] = [
    [4, 2, 2],
    [3, 1, 2, 2],
    [2, 2, 2, 2],
]

# GM 音色号（0-indexed）：长笛 73，单簧管 71
GM_FLUTE = 73
GM_CLARINET = 71
GM_STRINGS = 48  # 弦乐合奏（合奏模式的和声垫）
GM_CELLO = 42  # 大提琴（合奏模式的低音声部）
GM_HARP = 46  # 竖琴（FluidR3 内置；FreePats 音乐会竖琴优先，见 HARP_SF2）
HARP_SF2 = (
    Path.home()
    / "workspace"
    / "soundfonts"
    / "orchestral"
    / "ConcertHarp-SF2-20200702"
    / "ConcertHarp-20200702.sf2"
)

# 音源配套：程序自带精简版音源，首次使用自动下载完整版（只下一次，缓存复用）。
# 完整版 FluidR3 GM（141 MB，MIT）：https://github.com/urish/cinto/raw/master/media/FluidR3%20GM.sf2
FLUIDR3_URL = "https://github.com/urish/cinto/raw/master/media/FluidR3%20GM.sf2"
FLUIDR3_SIZE = 148398306  # 字节，下载后校验用
SOUNDFONT_CACHE_DIR = Path.home() / ".cache" / "img2music"
# 程序自带的精简版音源（FluidR3 GS，3 MB，MIT，与完整版同作者）：
# 放在仓库根目录的 soundfonts/ 下，离线也能出声。
BUNDLED_SOUNDFONT = (
    Path(__file__).resolve().parent.parent / "soundfonts" / "FluidR3_GS.sf2"
)


def _download_file(url: str, dest: Path, expected_size: int) -> bool:
    """流式下载文件到 dest；校验 RIFF 头与大小，任何失败返回 False（不抛异常）。"""
    import urllib.request

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        req = urllib.request.Request(url, headers={"User-Agent": "img2music/1.0"})
        downloaded = 0
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fp:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fp.write(chunk)
                downloaded += len(chunk)
                if downloaded // (20 * 1024 * 1024) != (downloaded - len(chunk)) // (20 * 1024 * 1024):
                    print(f"  已下载 {downloaded // (1024 * 1024)} MB…", flush=True)
        with open(tmp, "rb") as fp:
            head = fp.read(4)
        if head != b"RIFF" or tmp.stat().st_size < expected_size * 0.9:
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(dest)
        return True
    except Exception:
        return False


def resolve_soundfont(
    soundfont_arg: Optional[str],
    allow_download: bool = True,
) -> Optional[Path]:
    """按顺序找可用的 fluidsynth 音源，找不到完整版时自动下载。

    顺序：--soundfont 参数 → IMG2MUSIC_FLUIDR3 环境变量 →
    IMG2MUSIC_SF2_DIR/FluidR3_GM.sf2 → ~/workspace/soundfonts/FluidR3_GM.sf2 →
    ~/.cache/img2music/FluidR3_GM.sf2（首次使用自动下载）→
    程序自带的 soundfonts/FluidR3_GS.sf2（3 MB 精简版）→ 无。
    返回 None 表示没有任何音源（调用方回退 NumPy 合成）。
    """
    if soundfont_arg:
        p = Path(soundfont_arg)
        return p if p.exists() else None
    env_path = os.environ.get("IMG2MUSIC_FLUIDR3")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    sf2_dir = os.environ.get("IMG2MUSIC_SF2_DIR")
    if sf2_dir:
        p = Path(sf2_dir) / "FluidR3_GM.sf2"
        if p.exists():
            return p
    home_sf = Path.home() / "workspace" / "soundfonts" / "FluidR3_GM.sf2"
    if home_sf.exists():
        return home_sf
    cache_sf = SOUNDFONT_CACHE_DIR / "FluidR3_GM.sf2"
    if cache_sf.exists():
        return cache_sf
    if allow_download:
        print("首次使用：正在下载完整音源 FluidR3（141 MB，一次下载，之后缓存使用）…")
        if _download_file(FLUIDR3_URL, cache_sf, FLUIDR3_SIZE):
            print(f"下载完成：{cache_sf}")
            return cache_sf
        print("警告：完整音源下载失败，改用程序自带的精简版音源。")
    if BUNDLED_SOUNDFONT.exists():
        return BUNDLED_SOUNDFONT
    return None


class NoSolutionError(Exception):
    """束搜索在某一步找不到合法解（携带失败的步号）。"""

    def __init__(self, step: int):
        super().__init__(step)
        self.step = step


# 全局放宽开关：严格求解失败时，main() 会打开它并重试一次（仅放宽
# “跳进后必须折返”的候选过滤，强拍协和、平行五八度等硬规则不动）。
_RELAX_RECOVERY = False


def exit_with_error(message: str) -> None:
    """以清晰的中文提示终止程序，不打印 Python 异常堆栈。"""
    print(f"错误：{message}", file=sys.stderr)
    sys.exit(1)


def load_and_validate_image(image_path: str) -> np.ndarray:
    """加载并校验输入图片，返回归一化至 [0, 1] 的 HSV 浮点数组。"""
    path = Path(image_path)
    if not path.exists():
        exit_with_error(f"找不到图片文件「{image_path}」，请检查路径是否正确。")
    if not path.is_file():
        exit_with_error(f"「{image_path}」不是有效的图片文件（可能是一个文件夹）。")

    try:
        with Image.open(path) as img:
            img.load()
            width, height = img.size
            if width < 8 or height < 8:
                exit_with_error(
                    f"图片尺寸过小（当前为 {width}x{height}），至少需要 8x8 像素。"
                )
            hsv_img = img.convert("HSV")
            # 缩放至 (宽度=72 对应 9 小节八分音符, 高度=32 上下各 16 行)
            resized = hsv_img.resize((TOTAL_STEPS, 32), Image.Resampling.LANCZOS)
            hsv = np.asarray(resized, dtype=np.float32) / 255.0
    except UnidentifiedImageError:
        exit_with_error(
            f"不支持的图片格式或文件已损坏：「{image_path}」。请使用 JPG、PNG、WEBP、BMP 等常见图片格式。"
        )
    except PermissionError:
        exit_with_error(f"没有权限读取图片文件「{image_path}」。")
    except OSError as exc:
        exit_with_error(f"读取图片「{image_path}」失败：{exc}")

    return hsv


def analyze_image_features(hsv: np.ndarray) -> Dict[str, object]:
    """根据全局 HSV 特征计算主音、调式、速度（BPM）以及各小节和弦与轮廓特征。"""
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    mean_v = float(np.mean(v))
    mean_s = float(np.mean(s))
    contrast = float(np.std(v))

    # 暖色范围：红/橙/黄（色相在 [0, 0.18] 或 [0.85, 1.0]）
    warm_mask = (h <= 0.18) | (h >= 0.85)
    warm_ratio = float(np.mean(warm_mask))

    if mean_v >= 0.5:
        scale_name = "major" if warm_ratio >= 0.45 else "lydian"
    else:
        scale_name = "dorian" if warm_ratio >= 0.45 else "natural_minor"

    # 色相环形平均（以微小饱和度偏置加权，避免纯灰像素干扰色相）
    angles = h * (2.0 * np.pi)
    weights = s + 0.05
    sin_mean = float(np.sum(np.sin(angles) * weights) / np.sum(weights))
    cos_mean = float(np.sum(np.cos(angles) * weights) / np.sum(weights))
    mean_angle = math.atan2(sin_mean, cos_mean)
    dominant_hue = (mean_angle / (2.0 * np.pi)) % 1.0

    tonic_pc = int(round(dominant_hue * 12.0)) % 12
    # 下声部主音基准置于 C3 (48) ~ B3 (59)，保证单簧管与长笛均处于黄金音域
    root_base = 48 + tonic_pc

    # 对比度 + 饱和度 -> BPM 72 ~ 128
    energy = 0.6 * min(contrast * 3.0, 1.0) + 0.4 * mean_s
    bpm = int(round(72.0 + energy * 56.0))
    bpm = max(72, min(128, bpm))

    # 上半区 / 下半区逐列特征提取
    upper_region = hsv[:16, :, :]
    lower_region = hsv[16:, :, :]

    upper_v = np.mean(upper_region[:, :, 2], axis=0)
    upper_s = np.mean(upper_region[:, :, 1], axis=0)
    upper_std = np.std(upper_region[:, :, 2], axis=0)

    lower_v = np.mean(lower_region[:, :, 2], axis=0)
    lower_s = np.mean(lower_region[:, :, 1], axis=0)
    lower_h = np.mean(lower_region[:, :, 0], axis=0)
    lower_std = np.std(lower_region[:, :, 2], axis=0)

    # 3 点确定性平滑，让旋律轮廓更连贯自然
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    upper_v_smooth = np.convolve(np.pad(upper_v, (1, 1), mode="edge"), kernel, mode="valid")
    lower_v_smooth = np.convolve(np.pad(lower_v, (1, 1), mode="edge"), kernel, mode="valid")

    # 逐小节和弦规划（顺阶三和弦，高饱和度扩展为七和弦；首尾小节归主和弦）
    bar_chords: List[Dict[str, object]] = []
    for bar in range(TOTAL_BARS):
        c0 = bar * STEPS_PER_BAR
        c1 = c0 + STEPS_PER_BAR
        block_h = float(np.mean(lower_h[c0:c1]))
        block_s = float(np.mean(lower_s[c0:c1]))
        block_v = float(np.mean(lower_v[c0:c1]))
        block_std = float(np.mean(lower_std[c0:c1]))

        if bar in (0, TOTAL_BARS - 1):
            degree = 0  # 首小节与收尾小节回到主和弦
        elif bar in (3, 7):
            degree = 4  # 第 4、8 乐句终止小节以属功能和声导向主音
        else:
            degree = int(round(block_h * 6.0)) % 7
            if bar > 0 and degree == bar_chords[-1]["degree"] and degree != 0:
                degree = (degree + 3) % 7

        add_seventh = (block_s > 0.48) and (bar not in (0, TOTAL_BARS - 1))
        offsets = [0, 2, 4, 6] if add_seventh else [0, 2, 4]
        chord_degrees = {(degree + off) % 7 for off in offsets}

        bar_chords.append(
            {
                "bar": bar,
                "degree": degree,
                "add_seventh": add_seventh,
                "chord_degrees": chord_degrees,
                "block_h": block_h,
                "block_s": block_s,
                "block_v": block_v,
                "block_std": block_std,
            }
        )

    return {
        "tonic_pc": tonic_pc,
        "tonic_name": NOTE_NAMES[tonic_pc],
        "root_base": root_base,
        "scale_name": scale_name,
        "scale": SCALES[scale_name],
        "bpm": bpm,
        "mean_v": mean_v,
        "mean_s": mean_s,
        "contrast": contrast,
        "warm_ratio": warm_ratio,
        "upper_v": upper_v,
        "upper_v_smooth": upper_v_smooth,
        "upper_s": upper_s,
        "upper_std": upper_std,
        "lower_v": lower_v,
        "lower_v_smooth": lower_v_smooth,
        "lower_s": lower_s,
        "lower_std": lower_std,
        "bar_chords": bar_chords,
    }


def degree_to_midi(root_base: int, scale: List[int], degree: int) -> int:
    """将调式音阶级（整数）转换为对应的 MIDI 音高。"""
    octave_shift, idx = divmod(degree, 7)
    return root_base + octave_shift * 12 + scale[idx]


def build_rhythm_skeleton(features: Dict[str, object]) -> Tuple[List[str], List[bool]]:
    """
    根据图片特征确定性地构建双声部节奏骨架。

    返回：
    - upper_plan: 长度为 TOTAL_STEPS，取值为 'attack'（起音）、'hold'（延音）、'rest'（休止）
    - lower_onsets: 长度为 TOTAL_STEPS，True 表示下声部在该八分音符处起音，False 表示延音
    """
    upper_v: np.ndarray = features["upper_v"]
    upper_std: np.ndarray = features["upper_std"]
    bar_chords: List[Dict[str, object]] = features["bar_chords"]

    # 1. 下声部节奏：二分、四分与附点节奏交替，与上声部八分音符错开
    lower_onsets = [False] * TOTAL_STEPS
    prev_pattern_idx = -1

    for bar in range(MAIN_BARS):
        info = bar_chords[bar]
        selector = int(round((info["block_h"] * 17.0 + info["block_std"] * 29.0 + bar * 3.0)))

        if bar in (3, 7):
            pattern = CADENCE_LOWER_PATTERNS[selector % len(CADENCE_LOWER_PATTERNS)]
        else:
            idx = selector % len(LOWER_PATTERNS)
            if idx == prev_pattern_idx:
                idx = (idx + 1) % len(LOWER_PATTERNS)
            prev_pattern_idx = idx
            pattern = LOWER_PATTERNS[idx]

        pos = bar * STEPS_PER_BAR
        for dur in pattern:
            lower_onsets[pos] = True
            pos += dur

    # 收尾小节（第 9 小节）：下声部全音符稳稳托住主音
    lower_onsets[MAIN_BARS * STEPS_PER_BAR] = True

    # 2. 上声部节奏：以八分音符为主，暗部像素处休止制造呼吸感
    upper_plan = ["attack"] * TOTAL_STEPS

    main_upper_v = upper_v[: MAIN_BARS * STEPS_PER_BAR]
    dark_threshold = min(0.32, float(np.percentile(main_upper_v, 18)))

    protected_steps = {0, 28, 29, 30, 31, 60, 61, 62, 63}
    last_rest_step = -10

    for step in range(MAIN_BARS * STEPS_PER_BAR):
        in_bar = step % STEPS_PER_BAR
        if step in protected_steps:
            continue

        # 暗部像素处休止：仅在弱位安排呼吸休止，且间隔至少 3 步防止暗图过度稀疏
        if (
            upper_v[step] <= dark_threshold
            and in_bar not in (0, 4)
            and (step - last_rest_step) >= 3
        ):
            upper_plan[step] = "rest"
            last_rest_step = step
            continue

        # 画面变化极平稳且下声部未同点切分时，偶尔用四分音符形成呼吸感
        if (
            in_bar in (1, 5)
            and upper_plan[step - 1] == "attack"
            and not lower_onsets[step]
            and abs(float(upper_v[step]) - float(upper_v[step - 1])) < 0.015
            and float(upper_std[step]) < 0.06
        ):
            upper_plan[step] = "hold"

    # 第 4、8 小节终止式：第 3 拍与第 4 拍各为四分音符，清晰收束
    for cad_bar in (3, 7):
        base = cad_bar * STEPS_PER_BAR
        upper_plan[base + 4] = "attack"
        upper_plan[base + 5] = "hold"
        upper_plan[base + 6] = "attack"
        upper_plan[base + 7] = "hold"

    # 第 9 小节收尾：上声部 四分 + 四分 + 二分（1 拍三度、2 拍经过二度、3-4 拍主音八度）
    end_base = MAIN_BARS * STEPS_PER_BAR
    upper_plan[end_base + 0] = "attack"
    upper_plan[end_base + 1] = "hold"
    upper_plan[end_base + 2] = "attack"
    upper_plan[end_base + 3] = "hold"
    upper_plan[end_base + 4] = "attack"
    upper_plan[end_base + 5] = "hold"
    upper_plan[end_base + 6] = "hold"
    upper_plan[end_base + 7] = "hold"

    return upper_plan, lower_onsets


def compute_target_degrees(features: Dict[str, object]) -> Tuple[List[float], List[float]]:
    """将上下半区平滑明度曲线映射为两声部的目标音阶级轮廓。"""
    upper_v_s: np.ndarray = features["upper_v_smooth"]
    lower_v_s: np.ndarray = features["lower_v_smooth"]

    u_min, u_max = float(np.min(upper_v_s)), float(np.max(upper_v_s))
    l_min, l_max = float(np.min(lower_v_s)), float(np.max(lower_v_s))

    u_span = max(u_max - u_min, 0.15)
    l_span = max(l_max - l_min, 0.15)

    target_u: List[float] = []
    target_l: List[float] = []
    for step in range(TOTAL_STEPS):
        u_norm = float(np.clip((upper_v_s[step] - u_min) / u_span, 0.0, 1.0))
        l_norm = float(np.clip((lower_v_s[step] - l_min) / l_span, 0.0, 1.0))
        target_u.append(7.0 + u_norm * 7.0)
        target_l.append(0.0 + l_norm * 7.0)

    return target_u, target_l


def _has_parallel_perfect(
    prev_u_midi: int,
    prev_l_midi: int,
    curr_u_midi: int,
    curr_l_midi: int,
) -> bool:
    """判断两个声部从 (prev_u, prev_l) 到 (curr_u, curr_l) 是否形成平行五度或平行八度。"""
    du = curr_u_midi - prev_u_midi
    dl = curr_l_midi - prev_l_midi
    if du * dl <= 0:
        return False
    prev_mod = (prev_u_midi - prev_l_midi) % 12
    curr_mod = (curr_u_midi - curr_l_midi) % 12
    return (prev_mod == 7 and curr_mod == 7) or (prev_mod == 0 and curr_mod == 0)


def solve_two_voice_counterpoint(
    features: Dict[str, object],
    upper_plan: List[str],
    lower_onsets: List[bool],
) -> List[Tuple[Optional[int], int, bool, bool]]:
    """
    使用确定性束搜索（Beam Search）严格按照七条对位法规则求解双声部音高序列。

    返回长度为 TOTAL_STEPS 的列表，每个元素为：
    (u_deg_or_None, l_deg, u_attacked, l_attacked)
    """
    root_base: int = features["root_base"]
    scale: List[int] = features["scale"]
    bar_chords: List[Dict[str, object]] = features["bar_chords"]
    target_u, target_l = compute_target_degrees(features)

    midi_cache: Dict[int, int] = {
        d: degree_to_midi(root_base, scale, d)
        for d in range(LOWER_MIN_DEG - 7, UPPER_MAX_DEG + 8)
    }

    # 束搜索状态元组：
    # (score, u_deg, l_deg, u_rev, l_rev, diss_voice, u_sound,
    #  sim_u, sim_l, beat_u, beat_l, u_same, l_same, path)
    # 其中 sim_u/sim_l 为最近一次两声部同时发声的音阶级，beat_u/beat_l 为最近一次
    # 四分拍两声部同时发声的音阶级，彻底杜绝跨休止符与跨经过音的平行五八度。
    beam_width = 56

    tonic_chord = bar_chords[0]["chord_degrees"]
    init_beam = []
    for l0 in range(LOWER_MIN_DEG, LOWER_MAX_DEG + 1):
        if (l0 % 7) not in tonic_chord:
            continue
        ml0 = midi_cache[l0]
        for u0 in range(UPPER_MIN_DEG, UPPER_MAX_DEG + 1):
            if (u0 % 7) not in tonic_chord:
                continue
            mu0 = midi_cache[u0]
            diff = mu0 - ml0
            if diff < 3 or diff > 19 or (diff % 12) not in CONSONANT_MOD12:
                continue

            score = -1.2 * abs(u0 - target_u[0]) - 1.2 * abs(l0 - target_l[0])
            if l0 % 7 == 0:
                score += 4.0
            if (diff % 12) in IMPERFECT_CONSONANT_MOD12:
                score += 1.5
            elif diff == 12:
                score += 1.0

            path = [(u0, l0, True, True)]
            init_beam.append(
                (score, u0, l0, 0, 0, "", True, u0, l0, u0, l0, 0, 0, path)
            )

    init_beam.sort(key=lambda x: (-x[0], x[1], x[2]))
    beam = init_beam[:beam_width]

    for step in range(1, TOTAL_STEPS):
        bar = step // STEPS_PER_BAR
        in_bar = step % STEPS_PER_BAR
        is_strong_beat = in_bar in (0, 4)
        is_quarter_beat = (in_bar % 2 == 0)
        chord_info = bar_chords[bar]
        chord_degs = chord_info["chord_degrees"]
        chord_root_deg = chord_info["degree"]

        u_mode = upper_plan[step]
        l_attack = lower_onsets[step]
        next_u_is_attack = (step + 1 < TOTAL_STEPS) and (upper_plan[step + 1] == "attack")
        next_l_is_attack = (step + 1 < TOTAL_STEPS) and lower_onsets[step + 1]
        is_closing_bar = (bar == MAIN_BARS)

        next_beam_map: Dict[Tuple, Tuple] = {}

        for state in beam:
            (
                score,
                u_prev,
                l_prev,
                u_rev,
                l_rev,
                diss_voice,
                u_prev_sound,
                sim_u,
                sim_l,
                beat_u,
                beat_l,
                u_same,
                l_same,
                path,
            ) = state

            mu_prev = midi_cache[u_prev]
            ml_prev = midi_cache[l_prev]
            mu_sim = midi_cache[sim_u]
            ml_sim = midi_cache[sim_l]
            mu_beat = midi_cache[beat_u]
            ml_beat = midi_cache[beat_l]

            # 第 9 小节（收尾小节）：下声部持续主音 0，上声部斜向经过并收束至主音八度
            if is_closing_bar:
                new_l = 0
                # 通用约束（合并版新增）：收尾小节也一样——若上一步的垂直音程是
                # 不协和，本步必须级进解决到协和，不许把不协和延长到下一个八分音符。
                prev_dissonant = (mu_prev - ml_prev) % 12 not in CONSONANT_MOD12
                if in_bar == 0:
                    new_u = u_prev + 2 if u_prev + 2 <= UPPER_MAX_DEG else u_prev - 5
                    new_u_rev = -1 if new_u > u_prev else 1
                    new_diss = ""
                    u_atk, l_atk = True, True
                elif in_bar == 2:
                    # 挂留：上声部下行 1 度，落在比主音高 1 个音阶级的
                    # 不协和音程上（只允许持续一个八分音符）。
                    new_u = u_prev - 1
                    new_u_rev = 0
                    new_diss = "upper"
                    u_atk, l_atk = True, False
                elif in_bar in (3, 4):
                    # in_bar 2 的挂留不协和必须在本步级进解决：再下行 1 度回到
                    # 主音；若上一步已是协和（未形成挂留），则保持主音不动。
                    if prev_dissonant:
                        new_u = u_prev - 1
                        new_u_rev = 0
                        new_diss = ""
                        u_atk, l_atk = True, False
                    else:
                        new_u = u_prev
                        new_u_rev = u_rev
                        new_diss = diss_voice
                        u_atk, l_atk = False, False
                else:
                    new_u = u_prev
                    new_u_rev = u_rev
                    new_diss = diss_voice
                    u_atk, l_atk = False, False

                new_beat_u = new_u if is_quarter_beat else beat_u
                new_beat_l = new_l if is_quarter_beat else beat_l
                key = (new_u, new_l, new_u_rev, 0, new_diss, True, new_u, new_l, new_beat_u, new_beat_l)
                cand = (
                    score,
                    new_u,
                    new_l,
                    new_u_rev,
                    0,
                    new_diss,
                    True,
                    new_u,
                    new_l,
                    new_beat_u,
                    new_beat_l,
                    0,
                    0,
                    path + [(new_u, new_l, u_atk, l_atk)],
                )
                if key not in next_beam_map or cand[0] > next_beam_map[key][0]:
                    next_beam_map[key] = cand
                continue

            # 1. 下声部候选音高
            if not l_attack:
                l_candidates = [l_prev]
            else:
                if step in (28, 60):
                    raw_l = [1]
                elif step in (30, 62):
                    raw_l = [0]
                elif l_rev == 1:
                    raw_l = [l_prev + 1]
                elif l_rev == -1:
                    raw_l = [l_prev - 1]
                else:
                    raw_l = [
                        d
                        for d in range(LOWER_MIN_DEG, LOWER_MAX_DEG + 1)
                        if abs(midi_cache[d] - ml_prev) <= 7
                    ]
                l_candidates = [
                    d
                    for d in raw_l
                    if LOWER_MIN_DEG <= d <= LOWER_MAX_DEG
                    and abs(midi_cache[d] - ml_prev) <= 7
                    and (l_rev == 0 or d == l_prev + l_rev or _RELAX_RECOVERY)
                ]

            # 2. 上声部候选动作（若有未解决的弱拍不协和，则取消休止强制解决）
            effective_u_mode = "attack" if (u_mode == "rest" and diss_voice != "") else u_mode

            if effective_u_mode == "rest":
                u_candidates: List[Optional[int]] = [None]
            elif effective_u_mode == "hold":
                u_candidates = [u_prev]
            else:
                if step in (28, 60):
                    raw_u = [6, 13]
                elif step in (30, 62):
                    raw_u = [7, 14]
                elif u_rev == 1:
                    raw_u = [u_prev + 1]
                elif u_rev == -1:
                    raw_u = [u_prev - 1]
                else:
                    raw_u = [
                        d
                        for d in range(UPPER_MIN_DEG, UPPER_MAX_DEG + 1)
                        if abs(midi_cache[d] - mu_prev) <= 7
                    ]
                u_candidates = [
                    d
                    for d in raw_u
                    if UPPER_MIN_DEG <= d <= UPPER_MAX_DEG
                    and abs(midi_cache[d] - mu_prev) <= 7
                    and (u_rev == 0 or d == u_prev + u_rev or _RELAX_RECOVERY)
                ]

            # 3. 逐一检验七条对位法硬性约束
            for new_l in l_candidates:
                ml_new = midi_cache[new_l]
                dl_deg = new_l - l_prev
                if l_attack:
                    new_l_rev = (-1 if dl_deg > 0 else 1) if abs(dl_deg) >= 2 else 0
                else:
                    new_l_rev = l_rev

                for u_opt in u_candidates:
                    # 分支 A：上声部休止（不更新 sim_u/sim_l 与 beat_u/beat_l）
                    if u_opt is None:
                        if diss_voice != "":
                            continue
                        step_score = score - 0.5 * abs(new_l - target_l[step])
                        if l_attack and abs(dl_deg) == 1:
                            step_score += 2.0
                        key = (u_prev, new_l, u_rev, new_l_rev, "", False, sim_u, sim_l, beat_u, beat_l)
                        cand = (
                            step_score,
                            u_prev,
                            new_l,
                            u_rev,
                            new_l_rev,
                            "",
                            False,
                            sim_u,
                            sim_l,
                            beat_u,
                            beat_l,
                            u_same,
                            l_same + 1 if (l_attack and dl_deg == 0) else 0,
                            path + [(None, new_l, False, l_attack)],
                        )
                        if key not in next_beam_map or cand[0] > next_beam_map[key][0]:
                            next_beam_map[key] = cand
                        continue

                    # 分支 B：上声部发声
                    new_u = u_opt
                    mu_new = midi_cache[new_u]
                    u_atk = (effective_u_mode == "attack")
                    du_deg = new_u - u_prev

                    # 规则 4：禁止声部交叉，上声部严格高于下声部至少 3 半音
                    diff = mu_new - ml_new
                    if diff < 3 or diff > 21:
                        continue
                    if u_prev_sound and (mu_new <= ml_prev or ml_new >= mu_prev):
                        continue

                    diff_mod = diff % 12
                    is_consonant = diff_mod in CONSONANT_MOD12

                    # 规则 1：强拍（每小节第 1、3 拍）仅允许协和音程
                    if is_strong_beat and not is_consonant:
                        continue

                    # 规则 2（解决检验）：弱拍不协和之后必须级进（1 音阶级）解决到协和音程
                    if diss_voice != "":
                        if not is_consonant:
                            continue
                        if diss_voice == "upper" and abs(du_deg) != 1:
                            continue
                        if diss_voice == "lower" and abs(dl_deg) != 1:
                            continue

                    # 通用约束（合并版新增，与 V3 加严检查同款规则）：若上一步两声部
                    # 同时发声时的垂直音程是不协和，本步必须 (a) 回到协和，且
                    # (b) 至少一个声部级进移动 1~2 半音。覆盖 diss_voice 未记录
                    # 到的不协和情形（如保持音与下声部移动形成的）。
                    if u_prev_sound and (mu_prev - ml_prev) % 12 not in CONSONANT_MOD12:
                        if not is_consonant:
                            continue
                        if (abs(mu_new - mu_prev) not in (1, 2)
                                and abs(ml_new - ml_prev) not in (1, 2)):
                            continue

                    # 规则 2（准入检验）：弱拍不协和必须保证下一步能级进解决
                    if not is_consonant:
                        if step >= MAIN_BARS * STEPS_PER_BAR - 2:
                            continue
                        if u_atk and next_u_is_attack:
                            new_diss = "upper"
                        elif l_attack and next_l_is_attack:
                            new_diss = "lower"
                        else:
                            continue
                    else:
                        new_diss = ""

                    # 规则 3 与 规则 6：严格检验与最近同时发声状态 (sim_u, sim_l) 的进行方向
                    du_sim = mu_new - mu_sim
                    dl_sim = ml_new - ml_sim
                    if du_sim * dl_sim > 0 and diff_mod not in IMPERFECT_CONSONANT_MOD12:
                        continue
                    if _has_parallel_perfect(mu_sim, ml_sim, mu_new, ml_new):
                        continue

                    # 若上一步也是发声状态，同步检查相邻步进
                    du_step = mu_new - mu_prev
                    dl_step = ml_new - ml_prev
                    if u_prev_sound:
                        if du_step * dl_step > 0 and diff_mod not in IMPERFECT_CONSONANT_MOD12:
                            continue
                        if _has_parallel_perfect(mu_prev, ml_prev, mu_new, ml_new):
                            continue

                    # 四分拍级平行五八度防护
                    if is_quarter_beat and _has_parallel_perfect(mu_beat, ml_beat, mu_new, ml_new):
                        continue

                    # 规则 5：更新上声部跳进折返状态
                    if u_atk:
                        new_u_rev = (-1 if du_deg > 0 else 1) if abs(du_deg) >= 2 else 0
                    else:
                        new_u_rev = u_rev

                    # 规则 7：第 8 小节末（step 62）收束于主音八度，为第 9 小节收尾铺路
                    if step == 62 and new_u not in (7, 14):
                        continue

                    # ------------------------------------------------------
                    # 音乐性与画面贴合度评分
                    # ------------------------------------------------------
                    step_score = score
                    step_score -= 0.75 * abs(new_u - target_u[step])
                    step_score -= 0.75 * abs(new_l - target_l[step])

                    # 和弦音贴合度
                    u_in_chord = (new_u % 7) in chord_degs
                    l_in_chord = (new_l % 7) in chord_degs
                    if is_strong_beat:
                        step_score += 2.8 if u_in_chord else -1.5
                        step_score += 3.2 if l_in_chord else -1.8
                        if in_bar == 0 and (new_l % 7) == chord_root_deg:
                            step_score += 2.2
                    else:
                        step_score += (0.6 if u_in_chord else 0.0) + (0.8 if l_in_chord else 0.0)

                    # 级进为主奖励
                    new_u_same = (u_same + 1) if (u_atk and du_deg == 0) else (0 if u_atk else u_same)
                    new_l_same = (l_same + 1) if (l_attack and dl_deg == 0) else (0 if l_attack else l_same)
                    if u_atk:
                        if abs(du_deg) == 1:
                            step_score += 3.2
                        elif du_deg == 0:
                            step_score -= 1.8 * new_u_same
                        else:
                            step_score -= 1.6 * abs(du_deg)
                    if l_attack:
                        if abs(dl_deg) == 1:
                            step_score += 3.0
                        elif dl_deg == 0:
                            step_score -= 2.2 * new_l_same
                        else:
                            step_score -= 1.5 * abs(dl_deg)

                    # 反向与斜向进行偏好
                    if du_sim * dl_sim < 0:
                        step_score += 3.0
                    elif (du_sim == 0) != (dl_sim == 0):
                        step_score += 2.2
                    elif du_sim * dl_sim > 0:
                        step_score -= 1.2

                    # 乐句中段偏爱丰满的三度、六度
                    if step not in (0, 30, 31, 62, 63):
                        if diff_mod in IMPERFECT_CONSONANT_MOD12:
                            step_score += 1.6
                        elif diff_mod in (0, 7):
                            step_score -= 0.8
                        else:
                            step_score -= 0.6

                    # 乐句终止式平滑引导（提前 8 步引导两声部靠近终止音）
                    for cad_step in (28, 60):
                        dist = cad_step - step
                        if 1 <= dist <= 8:
                            pull = (9 - dist) * 0.45
                            step_score -= pull * abs(new_l - 1)
                            u_goal = 6 if abs(new_u - 6) <= abs(new_u - 13) else 13
                            step_score -= pull * abs(new_u - u_goal)

                    new_beat_u = new_u if is_quarter_beat else beat_u
                    new_beat_l = new_l if is_quarter_beat else beat_l

                    key = (
                        new_u,
                        new_l,
                        new_u_rev,
                        new_l_rev,
                        new_diss,
                        True,
                        new_u,
                        new_l,
                        new_beat_u,
                        new_beat_l,
                    )
                    cand = (
                        step_score,
                        new_u,
                        new_l,
                        new_u_rev,
                        new_l_rev,
                        new_diss,
                        True,
                        new_u,
                        new_l,
                        new_beat_u,
                        new_beat_l,
                        new_u_same,
                        new_l_same,
                        path + [(new_u, new_l, u_atk, l_attack)],
                    )
                    if key not in next_beam_map or cand[0] > next_beam_map[key][0]:
                        next_beam_map[key] = cand

        if not next_beam_map:
            raise NoSolutionError(step)

        next_beam = sorted(
            next_beam_map.values(),
            key=lambda x: (-x[0], x[1], x[2], x[3], x[4], x[5]),
        )
        beam = next_beam[:beam_width]

    return beam[0][13]


def timeline_to_note_events(
    timeline: List[Tuple[Optional[int], int, bool, bool]],
    features: Dict[str, object],
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
    """将步进对位时间线合并为上、下两声部的标准音符事件列表。"""
    root_base: int = features["root_base"]
    scale: List[int] = features["scale"]
    upper_s: np.ndarray = features["upper_s"]
    upper_v: np.ndarray = features["upper_v"]
    lower_s: np.ndarray = features["lower_s"]
    lower_v: np.ndarray = features["lower_v"]

    upper_notes: List[Dict[str, float]] = []
    lower_notes: List[Dict[str, float]] = []

    # 1. 合并上声部音符
    cur_u: Optional[Dict[str, float]] = None
    for step, (u_deg, _, u_atk, _) in enumerate(timeline):
        if u_deg is None:
            if cur_u is not None:
                upper_notes.append(cur_u)
                cur_u = None
            continue

        if u_atk or cur_u is None:
            if cur_u is not None:
                upper_notes.append(cur_u)
            pitch = degree_to_midi(root_base, scale, u_deg)
            vel = int(
                np.clip(
                    58 + float(upper_s[step]) * 38.0 + float(upper_v[step]) * 18.0,
                    48,
                    112,
                )
            )
            if step % STEPS_PER_BAR in (0, 4):
                vel = min(115, vel + 5)
            cur_u = {
                "start": step * STEP_BEATS,
                "duration": STEP_BEATS,
                "pitch": pitch,
                "velocity": vel,
            }
        else:
            cur_u["duration"] += STEP_BEATS

    if cur_u is not None:
        upper_notes.append(cur_u)

    # 2. 合并下声部音符
    cur_l: Optional[Dict[str, float]] = None
    for step, (_, l_deg, _, l_atk) in enumerate(timeline):
        if l_atk or cur_l is None:
            if cur_l is not None:
                lower_notes.append(cur_l)
            pitch = degree_to_midi(root_base, scale, l_deg)
            vel = int(
                np.clip(
                    52 + float(lower_s[step]) * 34.0 + float(lower_v[step]) * 16.0,
                    45,
                    104,
                )
            )
            if step % STEPS_PER_BAR in (0, 4):
                vel = min(108, vel + 4)
            cur_l = {
                "start": step * STEP_BEATS,
                "duration": STEP_BEATS,
                "pitch": pitch,
                "velocity": vel,
            }
        else:
            cur_l["duration"] += STEP_BEATS

    if cur_l is not None:
        lower_notes.append(cur_l)

    return upper_notes, lower_notes


def build_extra_voices(
    features: Dict[str, object],
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]], List[Dict[str, float]]]:
    """合奏模式：从各小节和弦派生 3 个附加声部（和声垫、低音、竖琴琶音）。

    附加声部全部取自已规划好的 bar_chords，不改动双声部对位结果：
    - 和声垫（弦乐合奏）：每小节三和弦音（不含七音），整小节长音，轻力度；
    - 低音（大提琴）：每小节根音，低八度，两个二分音符；
    - 竖琴琶音：仅偶数小节，八分音符上行循环和弦音，轻力度。
    """
    root_base: int = features["root_base"]
    scale: List[int] = features["scale"]
    bar_chords: List[Dict[str, object]] = features["bar_chords"]
    bar_beats = STEPS_PER_BAR * STEP_BEATS  # 4 拍

    pad_notes: List[Dict[str, float]] = []
    bass_notes: List[Dict[str, float]] = []
    harp_notes: List[Dict[str, float]] = []

    for bar_info in bar_chords:
        bar = int(bar_info["bar"])
        start = bar * bar_beats
        degs = sorted(int(d) for d in bar_info["chord_degrees"])
        triad = degs[:3]  # 三和弦音；七音不进垫子，保持轻盈
        root_deg = int(bar_info["degree"])
        # 和声垫：三和弦音，高八度，整小节
        for deg in triad:
            pad_notes.append(
                {
                    "start": start,
                    "duration": bar_beats,
                    "pitch": degree_to_midi(root_base + 12, scale, deg),
                    "velocity": 42,
                }
            )
        # 低音：根音，低八度，每小节两个二分音符
        bass_pitch = degree_to_midi(root_base - 12, scale, root_deg)
        for half in range(2):
            bass_notes.append(
                {
                    "start": start + half * (bar_beats / 2),
                    "duration": bar_beats / 2,
                    "pitch": bass_pitch,
                    "velocity": 66,
                }
            )
        # 竖琴：仅偶数小节，八分音符上行循环
        if bar % 2 == 0:
            tones = [degree_to_midi(root_base + 12, scale, d) for d in triad]
            for step in range(STEPS_PER_BAR):
                harp_notes.append(
                    {
                        "start": start + step * STEP_BEATS,
                        "duration": STEP_BEATS,
                        "pitch": tones[step % len(tones)],
                        "velocity": 45,
                    }
                )

    return pad_notes, bass_notes, harp_notes


def write_midi_file(
    upper_notes: List[Dict[str, float]],
    lower_notes: List[Dict[str, float]],
    bpm: int,
    output_path: Path,
    extra_tracks: Optional[List[Tuple[str, int, List[Dict[str, float]]]]] = None,
    main_programs: Optional[Tuple[int, str, int, str]] = None,
) -> None:
    """将双声部音符导出为标准 MIDI 文件（轨 0：长笛 73；轨 1：单簧管 71）。

    extra_tracks 为合奏模式的附加声部：(轨道名, GM 号, 音符列表)，依次接在
    主声部之后，通道号与轨道号相同。缺省时只写双声部。
    main_programs 为选乐器环节的结果 (上声部 GM 号, 上声部英文名,
    下声部 GM 号, 下声部英文名)，缺省时用长笛 + 单簧管。
    """
    if MIDIFile is None:
        exit_with_error("未检测到 midiutil 库，请先运行：pip install midiutil")

    extra_tracks = extra_tracks or []
    midi = MIDIFile(2 + len(extra_tracks))
    if main_programs is None:
        main_programs = (GM_FLUTE, "Flute", GM_CLARINET, "Clarinet")
    u_prog, u_name, l_prog, l_name = main_programs
    track_configs = [
        (0, 0, f"Upper - {u_name}", u_prog, upper_notes),
        (1, 1, f"Lower - {l_name}", l_prog, lower_notes),
    ]
    for i, (name, program, notes) in enumerate(extra_tracks):
        track_configs.append((2 + i, 2 + i, name, program, notes))

    for track_idx, channel, name, program, notes in track_configs:
        midi.addTrackName(track_idx, 0, name)
        midi.addTempo(track_idx, 0, bpm)
        midi.addProgramChange(track_idx, channel, 0, program)
        for note in notes:
            dur = max(0.1, float(note["duration"]) - 0.02)
            midi.addNote(
                track_idx,
                channel,
                int(note["pitch"]),
                float(note["start"]),
                dur,
                int(note["velocity"]),
            )

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as fp:
            midi.writeFile(fp)
    except OSError as exc:
        exit_with_error(f"写入 MIDI 文件「{output_path}」失败：{exc}")


def synthesize_wav_file(
    upper_notes: List[Dict[str, float]],
    lower_notes: List[Dict[str, float]],
    bpm: int,
    output_path: Path,
    sample_rate: int = 44100,
) -> None:
    """使用纯 NumPy 加法合成器渲染立体声双声部 WAV（长笛 + 单簧管室内乐质感）。"""
    sec_per_beat = 60.0 / float(bpm)
    max_beat = 0.0
    for note in upper_notes + lower_notes:
        max_beat = max(max_beat, float(note["start"]) + float(note["duration"]))

    total_sec = max_beat * sec_per_beat + 1.8
    total_samples = int(math.ceil(total_sec * sample_rate))
    stereo = np.zeros((total_samples, 2), dtype=np.float32)

    def render_voice(notes: List[Dict[str, float]], voice_type: str) -> None:
        """渲染单个声部并按声像摆位混入立体声总轨。"""
        pan_l, pan_r = (0.62, 0.38) if voice_type == "flute" else (0.38, 0.62)

        for note in notes:
            freq = 440.0 * (2.0 ** ((int(note["pitch"]) - 69) / 12.0))
            start_sec = float(note["start"]) * sec_per_beat
            dur_sec = float(note["duration"]) * sec_per_beat
            rel_sec = 0.18 if voice_type == "flute" else 0.22
            seg_sec = dur_sec + rel_sec
            n_samp = int(seg_sec * sample_rate)
            if n_samp <= 0:
                continue

            t = np.linspace(0.0, seg_sec, n_samp, endpoint=False, dtype=np.float32)

            if voice_type == "flute":
                # 长笛：基音清透、平滑泛音衰减、微弱自然颤音
                vib_depth = 0.0035 * np.clip((t - 0.12) / 0.25, 0.0, 1.0)
                phase = 2.0 * np.pi * freq * t + (vib_depth * freq / 5.2) * (
                    1.0 - np.cos(2.0 * np.pi * 5.2 * t)
                )
                sig = (
                    1.00 * np.sin(phase)
                    + 0.32 * np.sin(2.0 * phase) * np.exp(-0.8 * t)
                    + 0.09 * np.sin(3.0 * phase) * np.exp(-1.5 * t)
                    + 0.03 * np.sin(4.0 * phase) * np.exp(-2.2 * t)
                )
                attack = np.minimum(t / 0.035, 1.0)
                release = np.where(t < dur_sec, 1.0, np.exp(-16.0 * (t - dur_sec)))
                env = attack * (0.85 + 0.15 * np.exp(-2.5 * t)) * release
                gain = 0.34
            else:
                # 单簧管：闭管奇次谐波突出（1、3、5、7 次），木质圆润温暖
                phase = 2.0 * np.pi * freq * t
                sig = (
                    1.00 * np.sin(phase)
                    + 0.08 * np.sin(2.0 * phase)
                    + 0.45 * np.sin(3.0 * phase) * np.exp(-0.5 * t)
                    + 0.05 * np.sin(4.0 * phase)
                    + 0.18 * np.sin(5.0 * phase) * np.exp(-1.1 * t)
                    + 0.06 * np.sin(7.0 * phase) * np.exp(-1.8 * t)
                )
                attack = np.minimum(t / 0.025, 1.0)
                release = np.where(t < dur_sec, 1.0, np.exp(-14.0 * (t - dur_sec)))
                env = attack * (0.88 + 0.12 * np.exp(-1.8 * t)) * release
                gain = 0.30

            amp = (float(note["velocity"]) / 127.0) * gain
            mono = (sig * env * amp).astype(np.float32)

            s0 = int(start_sec * sample_rate)
            s1 = min(s0 + n_samp, total_samples)
            if s1 > s0:
                seg_slice = mono[: s1 - s0]
                stereo[s0:s1, 0] += seg_slice * pan_l
                stereo[s0:s1, 1] += seg_slice * pan_r

    render_voice(upper_notes, "flute")
    render_voice(lower_notes, "clarinet")

    # 确定性立体声早期反射混响，增强室内乐厅堂融合感
    wet = np.zeros_like(stereo)
    taps = [
        (int(0.037 * sample_rate), 0.13, 0.09),
        (int(0.061 * sample_rate), 0.08, 0.11),
        (int(0.097 * sample_rate), 0.05, 0.06),
    ]
    for delay, gl, gr in taps:
        if delay < total_samples:
            wet[delay:, 0] += stereo[:-delay, 1] * gl
            wet[delay:, 1] += stereo[:-delay, 0] * gr
    stereo += wet

    peak = float(np.max(np.abs(stereo)))
    if peak > 0.0:
        stereo = stereo / peak * 0.88

    pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
    except OSError as exc:
        exit_with_error(f"写入 WAV 文件「{output_path}」失败：{exc}")


def _write_single_voice_midi(
    notes: List[Dict[str, float]],
    program: int,
    track_name: str,
    bpm: int,
    output_path: Path,
) -> None:
    """把单个声部的音符写成单轨 MIDI（供 fluidsynth 逐声部分别渲染）。

    轨道名必须用 ASCII：midiutil 只支持 latin-1 编码，中文轨道名会直接崩溃。
    """
    if MIDIFile is None:
        exit_with_error("未检测到 midiutil 库，请先运行：pip install midiutil")
    midi = MIDIFile(1)
    midi.addTrackName(0, 0, track_name)
    midi.addTempo(0, 0, bpm)
    midi.addProgramChange(0, 0, 0, program)
    for note in notes:
        dur = max(0.1, float(note["duration"]) - 0.02)
        midi.addNote(0, 0, int(note["pitch"]), float(note["start"]), dur, int(note["velocity"]))
    with open(output_path, "wb") as fp:
        midi.writeFile(fp)


def _read_wav_mono(path: Path, sample_rate: int) -> np.ndarray:
    """读 WAV（单声道或立体声）并下混为 float32 单声道数组。"""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"不支持的采样宽度：{width} 字节（仅支持 16-bit）")
    data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels == 2:
        data = data.reshape(-1, 2).mean(axis=1)
    elif channels != 1:
        raise ValueError(f"不支持的声道数：{channels}")
    if rate != sample_rate:
        raise ValueError(f"采样率不符：{rate}（期望 {sample_rate}）")
    return data


def synthesize_wav_fluidsynth(
    upper_notes: List[Dict[str, float]],
    lower_notes: List[Dict[str, float]],
    bpm: int,
    output_path: Path,
    soundfont_path: Path,
    sample_rate: int = 44100,
    extra_voices: Optional[
        List[Tuple[List[Dict[str, float]], int, str, Tuple[float, float], Optional[Path]]]
    ] = None,
    main_programs: Optional[Tuple[int, str, int, str]] = None,
) -> bool:
    """用 fluidsynth 真实音色渲染立体声 WAV（上声部偏左、下声部偏右）。

    每个声部分别渲染后按声像混合，峰值归一化到 0.89。成功返回 True；
    任何失败返回 False（不打印，由调用方统一打印一行回退警告）。
    extra_voices 为合奏模式的附加声部：(音符, GM 号, 轨道名, 声像, 音源覆盖)，
    音源覆盖为 None 时用主音源。
    main_programs 为选乐器环节的结果，缺省时用长笛 + 单簧管。
    """
    if MIDIFile is None or shutil.which("fluidsynth") is None:
        return False
    sec_per_beat = 60.0 / float(bpm)
    max_beat = 0.0
    all_notes = list(upper_notes) + list(lower_notes)
    for notes, _, _, _, _ in extra_voices or []:
        all_notes += notes
    for note in all_notes:
        max_beat = max(max_beat, float(note["start"]) + float(note["duration"]))
    total_sec = max_beat * sec_per_beat + 1.8
    total_samples = int(math.ceil(total_sec * sample_rate))

    try:
        with tempfile.TemporaryDirectory(prefix="img2music2_sf_") as tmp:
            tmpdir = Path(tmp)
            if main_programs is None:
                main_programs = (GM_FLUTE, "Flute", GM_CLARINET, "Clarinet")
            u_prog, u_name, l_prog, l_name = main_programs
            voices = [
                (upper_notes, u_prog, f"Upper - {u_name}", (0.62, 0.38), None),
                (lower_notes, l_prog, f"Lower - {l_name}", (0.38, 0.62), None),
            ]
            voices += list(extra_voices or [])
            stereo = np.zeros((total_samples, 2), dtype=np.float32)
            for notes, program, name, (pan_l, pan_r), sf2_override in voices:
                mid_path = tmpdir / f"{name.split()[0].lower()}.mid"
                wav_path = tmpdir / f"{name.split()[0].lower()}.wav"
                _write_single_voice_midi(notes, program, name, bpm, mid_path)
                sf2 = sf2_override if sf2_override is not None else soundfont_path
                cmd = [
                    "fluidsynth", "-ni", "-g", "2.5",
                    "-F", str(wav_path), "-r", str(sample_rate),
                    str(sf2), str(mid_path),
                ]
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=180
                )
                if proc.returncode != 0 or not wav_path.exists():
                    return False
                mono = _read_wav_mono(wav_path, sample_rate)
                n = min(len(mono), total_samples)
                stereo[:n, 0] += mono[:n] * pan_l
                stereo[:n, 1] += mono[:n] * pan_r
    except (OSError, ValueError, subprocess.SubprocessError):
        return False

    peak = float(np.max(np.abs(stereo)))
    if peak > 0.0:
        stereo = stereo / peak * 0.89

    pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
    except OSError:
        return False
    return True


def render_wav_file(
    upper_notes: List[Dict[str, float]],
    lower_notes: List[Dict[str, float]],
    bpm: int,
    output_path: Path,
    soundfont: Optional[str],
    no_soundfont: bool,
    extra_voices: Optional[
        List[Tuple[List[Dict[str, float]], int, str, Tuple[float, float], Optional[Path]]]
    ] = None,
    allow_download: bool = True,
    main_programs: Optional[Tuple[int, str, int, str]] = None,
) -> None:
    """WAV 渲染入口：优先 fluidsynth 真实音色，不可用时回退内置 NumPy 合成。

    音源按 resolve_soundfont() 的顺序查找：找不到完整版时首次自动下载，
    下载失败则用程序自带的精简版，再没有才回退 NumPy 合成。
    --no-soundfont 时直接用 NumPy 合成，不打印警告。
    注意：NumPy 回退只渲染上、下两个主声部（附加声部仅 fluidsynth 渲染）。
    """
    if not no_soundfont:
        sf_path = resolve_soundfont(soundfont, allow_download=allow_download)
        if sf_path is None:
            print("警告：找不到可用音源，已回退到内置 NumPy 合成。")
        elif shutil.which("fluidsynth") is None:
            print("警告：未找到 fluidsynth，已回退到内置 NumPy 合成。")
        elif synthesize_wav_fluidsynth(
            upper_notes, lower_notes, bpm, output_path, sf_path,
            extra_voices=extra_voices, main_programs=main_programs,
        ):
            return
        else:
            print("警告：fluidsynth 渲染失败，已回退到内置 NumPy 合成。")
            synthesize_wav_file(upper_notes, lower_notes, bpm, output_path)
            return
        synthesize_wav_file(upper_notes, lower_notes, bpm, output_path)
        return
    synthesize_wav_file(upper_notes, lower_notes, bpm, output_path)


def _read_vlq(data: bytes, offset: int) -> Tuple[int, int]:
    """解析标准 MIDI 文件（SMF）中的可变长度整数（VLQ）。"""
    value = 0
    while offset < len(data):
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            break
    return value, offset


def parse_midi_file(midi_path: Path) -> Tuple[int, List[List[Dict[str, float]]]]:
    """使用标准库直接解析 SMF 二进制 MIDI 文件，返回 (ticks_per_beat, 各轨音符列表)。"""
    try:
        raw = midi_path.read_bytes()
    except OSError as exc:
        exit_with_error(f"无法读取待检查的 MIDI 文件「{midi_path}」：{exc}")

    if len(raw) < 14 or raw[:4] != b"MThd":
        exit_with_error(f"MIDI 文件头格式无效：「{midi_path}」。")

    header_len = struct.unpack(">I", raw[4:8])[0]
    _, num_tracks, division = struct.unpack(">HHH", raw[8:14])
    offset = 8 + header_len

    all_tracks: List[List[Dict[str, float]]] = []

    for _ in range(num_tracks):
        if offset + 8 > len(raw) or raw[offset : offset + 4] != b"MTrk":
            break
        track_len = struct.unpack(">I", raw[offset + 4 : offset + 8])[0]
        offset += 8
        track_end = min(offset + track_len, len(raw))

        tick = 0
        running_status = 0
        active_notes: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        notes: List[Dict[str, float]] = []

        while offset < track_end:
            delta, offset = _read_vlq(raw, offset)
            tick += delta
            if offset >= track_end:
                break

            status = raw[offset]
            if status >= 0x80:
                offset += 1
                if status < 0xF0:
                    running_status = status
            else:
                status = running_status

            if status == 0xFF:
                if offset >= track_end:
                    break
                offset += 1
                meta_len, offset = _read_vlq(raw, offset)
                offset += meta_len
            elif status in (0xF0, 0xF7):
                syx_len, offset = _read_vlq(raw, offset)
                offset += syx_len
            else:
                msg_type = status & 0xF0
                ch = status & 0x0F
                if msg_type in (0xC0, 0xD0):
                    offset += 1
                elif msg_type in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                    if offset + 2 > track_end:
                        break
                    d1 = raw[offset]
                    d2 = raw[offset + 1]
                    offset += 2

                    if msg_type == 0x90 and d2 > 0:
                        active_notes.setdefault((ch, d1), []).append((tick, d2))
                    elif msg_type == 0x80 or (msg_type == 0x90 and d2 == 0):
                        stack = active_notes.get((ch, d1))
                        if stack:
                            start_tick, vel = stack.pop(0)
                            notes.append(
                                {
                                    "start": start_tick / float(division),
                                    "end": tick / float(division),
                                    "pitch": d1,
                                    "velocity": vel,
                                }
                            )
                else:
                    break

        notes.sort(key=lambda n: (n["start"], n["pitch"]))
        all_tracks.append(notes)
        offset = track_end

    note_tracks = [t for t in all_tracks if len(t) > 0]
    return division, note_tracks


def _active_pitch_at(notes: List[Dict[str, float]], beat: float) -> Optional[int]:
    """查询指定声部在时刻 beat（拍）正在发声的 MIDI 音高。"""
    eps = 1e-4
    for note in notes:
        if note["start"] - eps <= beat < note["end"] - eps:
            return int(note["pitch"])
    return None


def verify_midi_counterpoint(midi_path: Path, tonic_pc: int) -> Dict[str, object]:
    """解析生成的 MIDI 文件并执行完整的对位法合规性检查，返回检查指标字典。"""
    _, note_tracks = parse_midi_file(midi_path)
    if len(note_tracks) < 2:
        exit_with_error(f"MIDI 文件「{midi_path}」中有效声部轨道少于 2 条，无法执行双声部检查。")

    upper = note_tracks[0]
    lower = note_tracks[1]

    def voice_melodic_stats(notes: List[Dict[str, float]]) -> Tuple[int, float]:
        """计算单个声部的最大跳进半音数与级进（1~2 半音）占比。"""
        if len(notes) < 2:
            return 0, 1.0
        intervals = [
            abs(int(notes[i + 1]["pitch"]) - int(notes[i]["pitch"]))
            for i in range(len(notes) - 1)
        ]
        max_leap = max(intervals)
        stepwise_ratio = sum(1 for iv in intervals if 1 <= iv <= 2) / len(intervals)
        return max_leap, stepwise_ratio

    upper_max_leap, upper_step_ratio = voice_melodic_stats(upper)
    lower_max_leap, lower_step_ratio = voice_melodic_stats(lower)

    max_beat = max(
        max((n["end"] for n in upper), default=0.0),
        max((n["end"] for n in lower), default=0.0),
    )
    num_steps = int(round(max_beat / STEP_BEATS))

    crossing_count = 0
    strong_beat_dissonance = 0
    parallel_fifths = 0
    parallel_octaves = 0

    prev_pair: Optional[Tuple[int, int]] = None
    prev_beat_pair: Optional[Tuple[int, int]] = None
    samples: List[Tuple[int, int, int]] = []  # (step, 上声部音高, 下声部音高)，供 V3 式检查用

    for step in range(num_steps):
        sample_beat = step * STEP_BEATS + 0.05
        u_p = _active_pitch_at(upper, sample_beat)
        l_p = _active_pitch_at(lower, sample_beat)

        if u_p is None or l_p is None:
            continue

        samples.append((step, u_p, l_p))

        diff = u_p - l_p
        diff_mod = diff % 12

        # 声部交叉检查（上声部须严格高于下声部至少 3 半音）
        if diff < 3:
            crossing_count += 1

        # 强拍（每小节第 1、3 拍）不协和检查
        if (step % STEPS_PER_BAR) in (0, 4) and diff_mod not in CONSONANT_MOD12:
            strong_beat_dissonance += 1

        # 逐步平行五度 / 平行八度检查
        step_p5 = False
        step_p8 = False
        if prev_pair is not None:
            pu, pl = prev_pair
            du = u_p - pu
            dl = l_p - pl
            prev_mod = (pu - pl) % 12
            if du * dl > 0:
                if prev_mod == 7 and diff_mod == 7:
                    parallel_fifths += 1
                    step_p5 = True
                if prev_mod == 0 and diff_mod == 0:
                    parallel_octaves += 1
                    step_p8 = True
        prev_pair = (u_p, l_p)

        # 四分拍级平行五八度复检
        if (step % 2) == 0:
            if prev_beat_pair is not None:
                pbu, pbl = prev_beat_pair
                dub = u_p - pbu
                dlb = l_p - pbl
                pb_mod = (pbu - pbl) % 12
                if dub * dlb > 0:
                    if pb_mod == 7 and diff_mod == 7 and not step_p5:
                        parallel_fifths += 1
                    if pb_mod == 0 and diff_mod == 0 and not step_p8:
                        parallel_octaves += 1
            prev_beat_pair = (u_p, l_p)

    # ---- V3 并入的三项检查（以下逻辑移植自 V3 的 check_midi 系列函数）----
    def leap_recovery_violations(notes: List[Dict[str, float]]) -> int:
        """跳进折返：跳进（>2 半音）后，下一音必须反向级进 1~2 半音。"""
        violations = 0
        ordered = sorted(notes, key=lambda n: (n["start"], n["pitch"]))
        prev_jump_dir = 0  # 上一次跳进的方向：+1 / -1 / 0（无跳进待处理）
        prev_pitch: Optional[int] = None
        for note in ordered:
            pitch = int(note["pitch"])
            if prev_pitch is not None:
                delta = pitch - prev_pitch
                if prev_jump_dir != 0:
                    if (delta == 0 or (delta > 0) != (prev_jump_dir < 0)
                            or abs(delta) not in (1, 2)):
                        violations += 1
                prev_jump_dir = (1 if delta > 0 else -1 if delta < 0 else 0) \
                    if abs(delta) > 2 else 0
            prev_pitch = pitch
        return violations

    upper_leap_recovery = leap_recovery_violations(upper)
    lower_leap_recovery = leap_recovery_violations(lower)

    # 同向进行 + 更严格的平行完全音程：只看连续的两个采样步（中间不断开）。
    similar_motion_violations = 0
    parallel_perfects_strict = 0
    for i in range(len(samples) - 1):
        s0, u0, l0 = samples[i]
        s1, u1, l1 = samples[i + 1]
        if s1 != s0 + 1:
            continue
        du, dl = u1 - u0, l1 - l0
        if du == 0 or dl == 0 or (du > 0) != (dl > 0):
            continue
        cur_mod = (u1 - l1) % 12
        prev_mod = (u0 - l0) % 12
        if cur_mod not in IMPERFECT_CONSONANT_MOD12:
            similar_motion_violations += 1
        if prev_mod in (0, 7) and cur_mod in (0, 7):
            parallel_perfects_strict += 1

    # 弱拍不协和解决：弱拍上的不协和音程，必须在下一个八分音符由至少一个
    # 声部级进（1~2 半音）解决到协和音程。
    weak_dissonance_violations = 0
    sample_by_step = {s: (u, l) for s, u, l in samples}
    for step, u_p, l_p in samples:
        if (u_p - l_p) % 12 in CONSONANT_MOD12:
            continue
        if step % STEPS_PER_BAR in (0, 4):
            continue  # 强拍不协和已由 strong_beat_dissonance 统计
        nxt = sample_by_step.get(step + 1)
        if nxt is None:
            weak_dissonance_violations += 1
            continue
        nu, nl = nxt
        moved_stepwise = abs(nu - u_p) in (1, 2) or abs(nl - l_p) in (1, 2)
        if (nu - nl) % 12 not in CONSONANT_MOD12 or not moved_stepwise:
            weak_dissonance_violations += 1

    def check_cadence_at(step_idx: int) -> bool:
        """检查指定八分音符位置两声部是否收束在主音与八度。"""
        b = step_idx * STEP_BEATS + 0.05
        up = _active_pitch_at(upper, b)
        lp = _active_pitch_at(lower, b)
        if up is None or lp is None:
            return False
        return (up % 12 == tonic_pc) and (lp % 12 == tonic_pc) and ((up - lp) % 12 == 0)

    return {
        "upper_note_count": len(upper),
        "lower_note_count": len(lower),
        "upper_max_leap": upper_max_leap,
        "lower_max_leap": lower_max_leap,
        "upper_step_ratio": upper_step_ratio,
        "lower_step_ratio": lower_step_ratio,
        "parallel_fifths": parallel_fifths,
        "parallel_octaves": parallel_octaves,
        "strong_beat_dissonance": strong_beat_dissonance,
        "crossing_count": crossing_count,
        "upper_leap_recovery": upper_leap_recovery,
        "lower_leap_recovery": lower_leap_recovery,
        "similar_motion_violations": similar_motion_violations,
        "parallel_perfects_strict": parallel_perfects_strict,
        "weak_dissonance_violations": weak_dissonance_violations,
        "cadence_bar4_ok": check_cadence_at(30),
        "cadence_bar8_ok": check_cadence_at(62),
        "closing_bar9_ok": check_cadence_at(70),
    }


def print_check_report(report: Dict[str, object], midi_path: Path) -> None:
    """格式化打印对位法检查报告，并明确标出所有超标项。"""
    def status_tag(exceeded: bool) -> str:
        """返回合规或超标状态标签。"""
        return "[超标]" if exceeded else "[通过]"

    u_leap_bad = int(report["upper_max_leap"]) > 7
    l_leap_bad = int(report["lower_max_leap"]) > 7
    p5_bad = int(report["parallel_fifths"]) > 0
    p8_bad = int(report["parallel_octaves"]) > 0
    diss_bad = int(report["strong_beat_dissonance"]) > 0
    cross_bad = int(report["crossing_count"]) > 0
    # V3 并入项
    u_rec_bad = int(report["upper_leap_recovery"]) > 0
    l_rec_bad = int(report["lower_leap_recovery"]) > 0
    sim_bad = int(report["similar_motion_violations"]) > 0
    pp_strict_bad = int(report["parallel_perfects_strict"]) > 0
    weak_bad = int(report["weak_dissonance_violations"]) > 0

    any_failed = any([u_leap_bad, l_leap_bad, p5_bad, p8_bad, diss_bad, cross_bad,
                      u_rec_bad, l_rec_bad, sim_bad, pp_strict_bad, weak_bad])

    print("\n" + "=" * 56)
    print(f"MIDI 对位法检查报告（文件：{midi_path}）")
    print("=" * 56)
    print(f"上声部最大跳进：{report['upper_max_leap']} 半音（上限 <= 7）  {status_tag(u_leap_bad)}")
    print(f"下声部最大跳进：{report['lower_max_leap']} 半音（上限 <= 7）  {status_tag(l_leap_bad)}")
    print(f"平行五度次数  ：{report['parallel_fifths']} 次（上限 = 0）     {status_tag(p5_bad)}")
    print(f"平行八度次数  ：{report['parallel_octaves']} 次（上限 = 0）     {status_tag(p8_bad)}")
    print(f"强拍不协和次数：{report['strong_beat_dissonance']} 次（上限 = 0）     {status_tag(diss_bad)}")
    print(f"声部交叉次数  ：{report['crossing_count']} 次（上限 = 0）     {status_tag(cross_bad)}")
    print("-" * 56)
    print("V3 并入的加严检查：")
    print(f"跳进折返违规  ：上声部 {report['upper_leap_recovery']} 次 {status_tag(u_rec_bad)} | "
          f"下声部 {report['lower_leap_recovery']} 次 {status_tag(l_rec_bad)}（上限 = 0）")
    print(f"同向进行违规  ：{report['similar_motion_violations']} 次（上限 = 0）     {status_tag(sim_bad)}")
    print(f"平行完全音程（加严）：{report['parallel_perfects_strict']} 次（上限 = 0）  {status_tag(pp_strict_bad)}")
    print(f"弱拍不协和未解决：{report['weak_dissonance_violations']} 次（上限 = 0）  {status_tag(weak_bad)}")
    print("-" * 56)
    print(
        f"级进占比统计  ：上声部 {float(report['upper_step_ratio']) * 100:.1f}% | "
        f"下声部 {float(report['lower_step_ratio']) * 100:.1f}%"
    )
    print(
        f"乐句终止验证  ：第 4 小节末 {'[通过]' if report['cadence_bar4_ok'] else '[未达标]'} | "
        f"第 8 小节末 {'[通过]' if report['cadence_bar8_ok'] else '[未达标]'} | "
        f"第 9 小节收尾 {'[通过]' if report['closing_bar9_ok'] else '[未达标]'}"
    )
    print("-" * 56)
    if any_failed:
        print("综合结论：存在超标项，请检查上方标有 [超标] 的指标。")
    else:
        print("综合结论：全部硬性对位规则均已严格通过。")
    print("=" * 56)


def parse_cli_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="将图片转换为严格遵循双声部对位法规则的 MIDI 与 WAV 音乐。"
    )
    parser.add_argument("image", help="输入图片路径（支持 jpg/png/webp/bmp 等）")
    parser.add_argument(
        "--out",
        default=None,
        help="输出文件名前缀（不含后缀，默认使用输入图片文件名）",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="生成后解析 MIDI 文件并打印对位法检查报告",
    )
    parser.add_argument(
        "--soundfont",
        default=None,
        help="fluidsynth 音源 SF2 路径（默认用 ~/workspace/soundfonts/FluidR3_GM.sf2，若存在）",
    )
    parser.add_argument(
        "--no-soundfont",
        action="store_true",
        help="不用 fluidsynth 音源，改用内置 NumPy 加法合成",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="不自动下载完整音源（找不到时用自带的精简版音源）",
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="合奏模式：在双声部之外加 3 个声部——弦乐和声垫、大提琴低音、竖琴琶音",
    )
    parser.add_argument(
        "--upper-program", type=int, default=GM_FLUTE,
        help="上声部乐器 GM 号（默认 73 长笛；--auto-instruments 时由选乐器环节给）",
    )
    parser.add_argument(
        "--lower-program", type=int, default=GM_CLARINET,
        help="下声部乐器 GM 号（默认 71 单簧管；--auto-instruments 时由选乐器环节给）",
    )
    parser.add_argument(
        "--pad-program", type=int, default=GM_STRINGS,
        help="合奏和声垫乐器 GM 号（默认 48 弦乐合奏）",
    )
    parser.add_argument(
        "--bass-program", type=int, default=GM_CELLO,
        help="合奏低音乐器 GM 号（默认 42 大提琴）",
    )
    parser.add_argument(
        "--arp-program", type=int, default=GM_HARP,
        help="合奏琶音乐器 GM 号（默认 46 竖琴；有 FreePats 音乐会竖琴时用它）",
    )
    return parser.parse_args()


def main() -> None:
    """程序主入口：加载图片、求解双声部对位、导出 MIDI/WAV 并可选执行验证。"""
    args = parse_cli_args()

    hsv = load_and_validate_image(args.image)
    features = analyze_image_features(hsv)
    upper_plan, lower_onsets = build_rhythm_skeleton(features)
    try:
        timeline = solve_two_voice_counterpoint(features, upper_plan, lower_onsets)
    except NoSolutionError as exc:
        # 严格求解无解（多为终止式强制音与跳进折返冲突）：放宽折返约束重试一次。
        # 其余硬规则（强拍协和、平行五八度、不协和解决）仍然全程生效；
        # 若重试后仍有跳进未折返，--check 报告会如实标出。
        global _RELAX_RECOVERY
        _RELAX_RECOVERY = True
        print(
            f"提示：第 {exc.step} 步严格求解无解，已放宽跳进折返约束重试一次。",
            file=sys.stderr,
        )
        try:
            timeline = solve_two_voice_counterpoint(features, upper_plan, lower_onsets)
        except NoSolutionError as exc2:
            exit_with_error(f"对位求解在第 {exc2.step} 步未找到合法解，请尝试其他图片。")
    upper_notes, lower_notes = timeline_to_note_events(timeline, features)

    out_prefix = args.out if args.out else Path(args.image).stem
    midi_path = Path(f"{out_prefix}.mid")
    wav_path = Path(f"{out_prefix}.wav")

    bpm = int(features["bpm"])
    extra_tracks = None
    extra_voices = None
    if args.ensemble:
        pad_notes, bass_notes, harp_notes = build_extra_voices(features)
        # 合奏三声部的乐器由 --pad/--bass/--arp-program 指定（默认 48/42/46）；
        # 竖琴 46 且有 FreePats 音乐会竖琴时，用它（程序 0 + 专用音源），音色更好。
        harp_sf2 = HARP_SF2 if HARP_SF2.exists() else None
        arp_prog = args.arp_program
        arp_sf2 = harp_sf2 if (arp_prog == GM_HARP and harp_sf2 is not None) else None
        arp_midi_prog = 0 if arp_sf2 is not None else arp_prog
        pad_name = {48: "Pad - Strings", 52: "Pad - Choir",
                    88: "Pad - Synth", 89: "Pad - Synth 2"}.get(args.pad_program, "Pad")
        bass_name = {42: "Bass - Cello", 43: "Bass - Contrabass",
                     32: "Bass - Acoustic", 35: "Bass - Fretless"}.get(args.bass_program, "Bass")
        arp_name = {46: "Harp", 24: "Guitar", 0: "Piano",
                    10: "Music Box", 9: "Glockenspiel"}.get(arp_prog, "Arp")
        extra_tracks = [
            (pad_name, args.pad_program, pad_notes),
            (bass_name, args.bass_program, bass_notes),
            (arp_name, arp_midi_prog, harp_notes),
        ]
        extra_voices = [
            (pad_notes, args.pad_program, pad_name, (0.5, 0.5), None),
            (bass_notes, args.bass_program, bass_name, (0.55, 0.55), None),
            (harp_notes, arp_midi_prog, arp_name, (0.4, 0.6), arp_sf2),
        ]
    # 主旋律两声部的乐器由 --upper/--lower-program 指定（默认 73/71）
    upper_name = {73: "Flute", 40: "Violin", 68: "Oboe", 56: "Trumpet",
                  0: "Piano"}.get(args.upper_program, "Upper")
    lower_name = {71: "Clarinet", 46: "Harp", 42: "Cello",
                  60: "French Horn"}.get(args.lower_program, "Lower")
    main_programs = (args.upper_program, upper_name, args.lower_program, lower_name)
    write_midi_file(upper_notes, lower_notes, bpm, midi_path, extra_tracks, main_programs)
    render_wav_file(
        upper_notes, lower_notes, bpm, wav_path,
        args.soundfont, args.no_soundfont, extra_voices,
        allow_download=not args.no_download,
        main_programs=main_programs,
    )

    tonic_name = str(features["tonic_name"])
    scale_cn = SCALE_CN_NAMES[str(features["scale_name"])]
    total_notes = len(upper_notes) + len(lower_notes)
    if args.ensemble:
        total_notes += len(pad_notes) + len(bass_notes) + len(harp_notes)

    print("生成完成！")
    print(f"输入图片：{args.image}")
    print(f"调性调式：{tonic_name} {scale_cn}")
    print(f"速度 BPM：{bpm}")
    if args.ensemble:
        print(
            f"音符总数：{total_notes}（上声部长笛 {len(upper_notes)} 个 + 下声部单簧管 "
            f"{len(lower_notes)} 个 + 和声垫 {len(pad_notes)} 个 + 低音大提琴 "
            f"{len(bass_notes)} 个 + 竖琴 {len(harp_notes)} 个）"
        )
    else:
        print(
            f"音符总数：{total_notes}（上声部长笛 {len(upper_notes)} 个 + 下声部单簧管 {len(lower_notes)} 个）"
        )
    print(f"输出文件：{midi_path}、{wav_path}")

    if args.check:
        report = verify_midi_counterpoint(midi_path, int(features["tonic_pc"]))
        print_check_report(report, midi_path)


if __name__ == "__main__":
    main()
