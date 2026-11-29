#!/usr/bin/env python3
"""把双声部 MIDI 用指定乐器组合重新渲染（fluidsynth 真实音色）。

用法：python3 render_pairs.py <mid文件> <bpm> <输出前缀>
按 PAIRS 表里的乐器组合逐个渲染：每声部分别用 fluidsynth 渲染，
再按声像混合（上声部偏左、下声部偏右），峰值归一化到 0.89，
输出立体声 WAV + MP3。
"""
import os
import subprocess
import sys
import wave
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from verify_two_voice import parse_midi  # noqa: E402

# 音源路径：可用环境变量覆盖；默认放在 ~/workspace/soundfonts/（见 README）。
# 找不到完整版时依次用缓存（自动下载的）与程序自带的精简版。
SF2_DIR = Path(os.environ.get("IMG2MUSIC_SF2_DIR", Path.home() / "workspace" / "soundfonts"))
_CACHE_DIR = Path.home() / ".cache" / "img2music"
_BUNDLED_DIR = Path(__file__).resolve().parent.parent / "soundfonts"


def _resolve_sf2(name: str) -> Optional[str]:
    """找一个音源文件：环境变量 → ~/workspace/soundfonts → 缓存 → 自带精简版。"""
    env = os.environ.get(f"IMG2MUSIC_{name}")
    if env and os.path.exists(env):
        return env
    for cand in (
        SF2_DIR / name,
        _CACHE_DIR / name,
        _BUNDLED_DIR / name,
    ):
        if cand.exists():
            return str(cand)
    return None


FLUIDR3 = _resolve_sf2("FluidR3_GM.sf2") or _resolve_sf2("FluidR3_GS.sf2") or str(
    SF2_DIR / "FluidR3_GM.sf2"
)
_HARP_PATH = os.environ.get(
    "IMG2MUSIC_HARP",
    str(SF2_DIR / "orchestral" / "ConcertHarp-SF2-20200702" / "ConcertHarp-20200702.sf2"),
)
# FreePats 音乐会竖琴缺失时用 FluidR3 自带的竖琴（GM 46）代替
HARP = _HARP_PATH if os.path.exists(_HARP_PATH) else FLUIDR3
HARP_PROGRAM = 0 if os.path.exists(_HARP_PATH) else 46

# (名字, 上声部音源, 上声部 GM 号, 下声部音源, 下声部 GM 号)
PAIRS = [
    ("flute-harp", FLUIDR3, 73, HARP, HARP_PROGRAM),  # 长笛 + 音乐会竖琴：田园日落
    ("violin-cello", FLUIDR3, 40, FLUIDR3, 42),  # 小提琴 + 大提琴：温暖弦乐二重奏
    ("oboe-clarinet", FLUIDR3, 68, FLUIDR3, 71),  # 双簧管 + 单簧管：木管二重奏
]


def write_voice_midi(notes, ppq, program, bpm, path):
    """用 midiutil 写单声部单轨 MIDI（轨道名 ASCII，midiutil 只认 latin-1）。"""
    from midiutil import MIDIFile

    midi = MIDIFile(1)
    midi.addTrackName(0, 0, "Voice")
    midi.addTempo(0, 0, bpm)
    midi.addProgramChange(0, 0, 0, program)
    for start, end, pitch, vel in notes:
        dur = max(0.1, (end - start) / ppq - 0.02)
        midi.addNote(0, 0, int(pitch), float(start) / ppq, dur, int(vel))
    with open(path, "wb") as f:
        midi.writeFile(f)


def render_voice(sf2, midi_path, wav_path):
    cmd = ["fluidsynth", "-ni", "-g", "2.5", "-F", wav_path, "-r", "44100", sf2, midi_path]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not os.path.exists(wav_path):
        raise RuntimeError(f"fluidsynth 渲染失败 ({sf2}): {r.stderr.strip()[:200]}")


def read_wav_mono(path):
    with wave.open(path, "rb") as w:
        n, ch, rate = w.getnframes(), w.getnchannels(), w.getframerate()
        data = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float64) / 32768.0
    if ch == 2:
        data = data.reshape(-1, 2).mean(axis=1)
    return data, rate


def main():
    import argparse

    ap = argparse.ArgumentParser(description="把双声部 MIDI 用指定乐器组合重新渲染。")
    ap.add_argument("mid", help="输入 MIDI 文件")
    ap.add_argument("bpm", type=int, help="速度 BPM")
    ap.add_argument("out_prefix", help="输出文件名前缀")
    ap.add_argument(
        "--pair",
        choices=[p[0] for p in PAIRS] + ["all"],
        default="all",
        help="只渲染指定乐器组合（默认全部）",
    )
    args = ap.parse_args()
    mid_path, bpm, out_prefix = args.mid, args.bpm, args.out_prefix
    ppq, tracks = parse_midi(mid_path)
    voices = [t for t in tracks if t]
    if len(voices) < 2:
        print("错误：MIDI 里不到两个声部", file=sys.stderr)
        sys.exit(1)
    upper, lower = voices[0], voices[1]
    tmp = "/tmp/render_pairs"
    os.makedirs(tmp, exist_ok=True)

    pairs = PAIRS if args.pair == "all" else [p for p in PAIRS if p[0] == args.pair]
    for name, sf_u, prog_u, sf_l, prog_l in pairs:
        up_mid = f"{tmp}/{name}-upper.mid"
        lo_mid = f"{tmp}/{name}-lower.mid"
        write_voice_midi(upper, ppq, prog_u, bpm, up_mid)
        write_voice_midi(lower, ppq, prog_l, bpm, lo_mid)
        up_wav = f"{tmp}/{name}-upper.wav"
        lo_wav = f"{tmp}/{name}-lower.wav"
        render_voice(sf_u, up_mid, up_wav)
        render_voice(sf_l, lo_mid, lo_wav)
        u, rate = read_wav_mono(up_wav)
        l, _ = read_wav_mono(lo_wav)
        n = max(len(u), len(l))
        u = np.pad(u, (0, n - len(u)))
        l = np.pad(l, (0, n - len(l)))
        # 声像：上声部偏左 (0.62/0.38)，下声部偏右 (0.38/0.62)
        stereo = np.stack([u * 0.62 + l * 0.38, u * 0.38 + l * 0.62], axis=1)
        peak = np.max(np.abs(stereo))
        if peak > 0:
            stereo = stereo / peak * 0.89
        out_wav = f"{out_prefix}-{name}.wav"
        pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
        with wave.open(out_wav, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm.tobytes())
        out_mp3 = f"{out_prefix}-{name}.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out_wav, out_mp3], check=True)
        rms = float(np.sqrt(np.mean(stereo ** 2)))
        print(f"{name}: {out_mp3}  dur={len(stereo)/rate:.1f}s peak=0.89 rms={rms:.3f}")


if __name__ == "__main__":
    main()
