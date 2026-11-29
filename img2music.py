#!/usr/bin/env python3
"""图片转音乐 · 一键入口（img2music）

把一张图片变成五声部（或双声部）音乐：对位法作曲 + fluidsynth 真实音色。
以后只用这一条命令，不用再记路径、PYTHONPATH 和各个参数。

用法：
  img2music 照片.jpg                                  # 默认：五声部 + 长笛/单簧管 + 检查报告
  img2music 照片.jpg --voices 2                       # 只要双声部（长笛 + 单簧管）
  img2music 照片.jpg --instruments flute-harp        # 换乐器组合（见下）
  img2music 照片.jpg --instruments violin-cello
  img2music 照片.jpg --instruments oboe-clarinet
  img2music 照片.jpg --auto-instruments              # 按图片内容自动选乐器（暖->柔和，冷->凌厉）
  img2music 照片.jpg --out-dir ~/Desktop              # 换输出目录（默认 outputs/）
  img2music 照片.jpg --no-check                       # 跳过对位法检查报告
  img2music 照片.jpg --no-soundfont                   # 不用真实音源，改用内置合成

乐器组合（--instruments）：
  flute-clarinet   长笛 + 单簧管（默认，程序内置渲染）
  flute-harp       长笛 + 音乐会竖琴（田园、落日、花）
  violin-cello     小提琴 + 大提琴（温暖、抒情）
  oboe-clarinet    双簧管 + 单簧管（木管二重奏）
  trumpet-horn     小号 + 圆号（冷、暗、凌厉）
  piano-cello      钢琴 + 大提琴（暗、沉稳安静）

自动选乐器（--auto-instruments，2026-11-29 新增）：
  先量图片的暖色/冷色占比、亮度、饱和度、对比度、暗部占比，再按规则选组合，
  见 combined/select_instruments.py。不只选两个乐器：主旋律对子 +
  合奏三声部（和声垫、低音、琶音）一共 5 件乐器都按图片配好，做进主版本里。
  暖 76% 的菊花图选长笛 + 竖琴、弦乐垫 + 大提琴 + 竖琴；
  冷 69% 的绝区零图选小号 + 圆号、合唱垫 + 低音提琴 + 钢琴。
  想再加 AI 视觉复核时，密钥只从环境变量 IMG2MUSIC_AI_API_KEY 读
  （见 select_instruments.py 说明），绝不写进代码或仓库；
  没配密钥就只用规则选，不报错。

输出（都在输出目录里，以图片文件名命名）：
  <名字>.mid / .wav / .mp3        主版本（五声部加 -ens 后缀）
  <名字>-<乐器组合>.mp3           换乐器组合时的版本

音源配套：程序自带精简版音源 soundfonts/FluidR3_GS.sf2（3 MB），离线也能出声；
首次使用会自动下载完整版 FluidR3（141 MB）到 ~/.cache/img2music/，之后缓存复用。
不想下载就加 --no-download。也可以自己放音源文件，见 combined/ 程序里的
resolve_soundfont() 顺序说明。

内部调用：combined/img2music2_combined.py（作曲 + 检查）与
combined/render_pairs.py（换乐器组合重渲染）。生成是确定性的：
同一张图、同一组选项，跑多少次结果都一样。
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMBINED = HERE / "combined" / "img2music2_combined.py"
RENDER_PAIRS = HERE / "combined" / "render_pairs.py"
DEFAULT_OUT = HERE / "outputs"


def user_site() -> str:
    """当前 Python 的用户 site-packages（midiutil 装在那里的情况）。"""
    try:
        out = subprocess.run(
            [sys.executable, "-m", "site", "--user-site"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return str(Path.home() / ".local" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")

INSTRUMENTS = ["flute-clarinet", "flute-harp", "violin-cello", "oboe-clarinet",
               "trumpet-horn", "piano-cello"]
SELECT_INSTRUMENTS = HERE / "combined" / "select_instruments.py"


def fail(message: str) -> "SystemExit":
    print(f"错误：{message}", file=sys.stderr)
    return SystemExit(1)


def run(cmd, env):
    """跑一条子命令；失败时把它的输出打印出来并退出。

    stderr 只要有内容就打印（作曲程序把“放宽约束重试”这类提示写在 stderr）。
    """
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return proc.stdout


def main() -> None:
    parser = argparse.ArgumentParser(
        description="一张图片，一条命令，变成五声部音乐。",
    )
    parser.add_argument("image", help="输入图片路径（jpg/png/webp/bmp 等）")
    parser.add_argument(
        "--voices",
        type=int,
        choices=[2, 5],
        default=5,
        help="声部数：2（双声部）或 5（合奏，默认）",
    )
    parser.add_argument(
        "--instruments",
        choices=INSTRUMENTS,
        default=None,
        help="主旋律乐器组合（默认长笛 + 单簧管；与 --auto-instruments 同给时以它为准）",
    )
    parser.add_argument(
        "--auto-instruments",
        action="store_true",
        help="按图片内容自动选乐器（暖->柔和，冷->凌厉），见 select_instruments.py",
    )
    parser.add_argument(
        "--auto-ai",
        action="store_true",
        help="自动选乐器时再加 AI 视觉复核（需配好 IMG2MUSIC_AI_API_KEY 等环境变量）",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT),
        help=f"输出目录（默认 {DEFAULT_OUT}）",
    )
    parser.add_argument("--no-check", action="store_true", help="跳过对位法检查报告")
    parser.add_argument(
        "--no-soundfont", action="store_true", help="不用 fluidsynth 真实音源"
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="不自动下载完整音源（找不到时用自带的精简版音源）",
    )
    args = parser.parse_args()

    image = Path(args.image).expanduser()
    if not image.exists():
        raise fail(f"找不到图片：{image}")
    if not COMBINED.exists():
        raise fail(f"找不到作曲程序：{COMBINED}")
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 选乐器：显式 --instruments 优先；否则 --auto-instruments 按图片内容选；否则默认
    # 自动选乐器会把整套 5 件乐器都配好（主旋律对子 + 合奏三声部），不只两个。
    instruments = args.instruments or "flute-clarinet"
    auto_casting = None
    if args.auto_instruments and not args.instruments:
        if not SELECT_INSTRUMENTS.exists():
            raise fail(f"找不到自动选乐器程序：{SELECT_INSTRUMENTS}")
        sel_cmd = [sys.executable, str(SELECT_INSTRUMENTS), str(image), "--json"]
        if args.auto_ai:
            sel_cmd.append("--ai")
        sel = subprocess.run(sel_cmd, capture_output=True, text=True)
        if sel.returncode != 0:
            print(f"警告：自动选乐器失败（{sel.stderr.strip()[:200]}），改用默认长笛 + 单簧管",
                  file=sys.stderr)
        else:
            import json as _json
            picked = _json.loads(sel.stdout)
            instruments = picked["pair"]
            auto_casting = {c["voice"]: c["program"] for c in picked["casting"]}
            casting_cn = (f"{picked['pair_name']} + {picked['trio_name']}")
            print(f"自动选乐器（5 件）：{casting_cn}—— {picked['reason']}")
            if picked["ai"]["used"]:
                print(f"AI 复核：{picked['ai']['reason']}")

    stem = image.stem
    prefix = out_dir / (stem + ("-ens" if args.voices == 5 else ""))

    env = dict(os.environ)
    user_site_path = user_site()
    env["PYTHONPATH"] = (
        user_site_path + os.pathsep + env.get("PYTHONPATH", "")
        if env.get("PYTHONPATH")
        else user_site_path
    )

    cmd = [sys.executable, str(COMBINED), str(image), "--out", str(prefix)]
    if args.voices == 5:
        cmd.append("--ensemble")
    if not args.no_check:
        cmd.append("--check")
    if args.no_soundfont:
        cmd.append("--no-soundfont")
    if args.no_download:
        cmd.append("--no-download")
    if auto_casting is not None:
        # 自动选乐器的整套配器直接做进主版本（主旋律对子 + 合奏三声部）
        cmd += ["--upper-program", str(auto_casting["upper"]),
                "--lower-program", str(auto_casting["lower"])]
        if args.voices == 5:
            cmd += ["--pad-program", str(auto_casting["pad"]),
                    "--bass-program", str(auto_casting["bass"]),
                    "--arp-program", str(auto_casting["arp"])]
    combined_out = run(cmd, env)

    bpm_match = re.search(r"速度 BPM：(\d+)", combined_out)
    if bpm_match is None:
        raise fail("作曲程序没有输出速度（BPM），无法继续渲染。")
    bpm = int(bpm_match.group(1))

    made = [prefix.with_suffix(".mid"), prefix.with_suffix(".wav")]
    # 自动选乐器时主版本已经是整套配器，不用再单独渲对子版；
    # 显式 --instruments 才把对子版另渲一份 MP3。
    if instruments != "flute-clarinet" and auto_casting is None:
        if not RENDER_PAIRS.exists():
            raise fail(f"找不到换乐器程序：{RENDER_PAIRS}")
        run(
            [
                sys.executable,
                str(RENDER_PAIRS),
                str(prefix.with_suffix(".mid")),
                str(bpm),
                str(prefix),
                "--pair",
                instruments,
            ],
            env,
        )
        made.append(Path(f"{prefix}-{instruments}.mp3"))
    else:
        # 主版本也转一份 MP3，方便直接听
        mp3 = prefix.with_suffix(".mp3")
        proc = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(prefix.with_suffix(".wav")), str(mp3)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(f"警告：MP3 转码失败：{proc.stderr.strip()[:200]}", file=sys.stderr)
        else:
            made.append(mp3)

    print("—" * 40)
    print("输出文件：")
    for path in made:
        size = path.stat().st_size if path.exists() else 0
        print(f"  {path}  ({size / 1024:.0f} KB)")
    print(f"下次直接用：img2music {image}")


if __name__ == "__main__":
    main()
