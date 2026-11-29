#!/usr/bin/env python3
"""按图片内容自动选乐器（img2music 的筛选乐器环节）。

两层设计，用户 2026-11-29 13:02（CST）要的就是这个：
  暖色调 -> 柔和，冷色调 -> 凌厉，再综合亮度 / 饱和度 / 对比度 / 明暗来判断。

第 1 层（默认，已实现、已验证）：确定性规则。
  复用作曲程序自己的 HSV 特征（warm_ratio / mean_v / mean_s / contrast），
  再补算冷色占比、暗部占比、细节量。不用任何 API 密钥，离线可跑，
  同一张图永远选同一组乐器。
第 2 层（可选，未接通）：AI 视觉复核。
  见 select_with_ai()：只读环境变量里的密钥，绝不把密钥写进代码或仓库。
  密钥未配置时自动跳过，只用第 1 层的结果，并明确告诉用户。

乐器组合与气质（GM 号见 render_pairs.py）：
  flute-harp      长笛 + 音乐会竖琴：暖、亮、柔和 —— 落日、花、田园
  violin-cello    小提琴 + 大提琴：暖、抒情 —— 人像、暖色故事感
  flute-clarinet  长笛 + 单簧管：干净、通用默认 —— 浅色、低饱和、低对比
  oboe-clarinet   双簧管 + 单簧管：木管、明亮带棱角 —— 冷色、中等对比
  trumpet-horn    小号 + 圆号：铜管、凌厉 —— 冷、暗、高对比（夜景、机甲、燃）
  piano-cello     钢琴 + 大提琴：沉稳、安静 —— 暗、低能量、夜 / 独处

用法：
  python3 select_instruments.py 图片.png
  python3 select_instruments.py 图片.png --json        # 只输出 JSON
  python3 select_instruments.py 图片.png --ai          # 有密钥时再加 AI 复核
"""
import base64
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from img2music2_combined import (  # noqa: E402
    analyze_image_features,
    load_and_validate_image,
)

import numpy as np  # noqa: E402

# (组合名, 中文名, 气质)
PAIR_INFO = {
    "flute-harp": ("长笛 + 音乐会竖琴", "暖、亮、柔和"),
    "violin-cello": ("小提琴 + 大提琴", "暖、抒情"),
    "flute-clarinet": ("长笛 + 单簧管", "干净、通用"),
    "oboe-clarinet": ("双簧管 + 单簧管", "冷、明亮带棱角"),
    "trumpet-horn": ("小号 + 圆号", "冷、暗、凌厉"),
    "piano-cello": ("钢琴 + 大提琴", "暗、沉稳安静"),
}

# 组合名 -> (上声部 GM 号, 下声部 GM 号)，供包装器直接传给作曲程序
PAIR_PROGRAMS = {
    "flute-harp": (73, 46),
    "violin-cello": (40, 42),
    "flute-clarinet": (73, 71),
    "oboe-clarinet": (68, 71),
    "trumpet-horn": (56, 60),
    "piano-cello": (0, 42),
}

# 合奏三声部的可选乐器（GM 号）：(英文名, 中文名)
# 不必只用两个乐器：自动选乐器会把主旋律对子 + 合奏三声部一共 5 件乐器都配好。
PAD_OPTIONS = {
    48: ("Strings", "弦乐合奏"),
    52: ("Choir", "合唱"),
    88: ("Synth Pad", "合成垫"),
    89: ("Synth Pad 2", "合成垫 2"),
}
BASS_OPTIONS = {
    42: ("Cello", "大提琴"),
    43: ("Contrabass", "低音提琴"),
    32: ("Acoustic Bass", "原声贝斯"),
    35: ("Fretless Bass", "无品贝斯"),
}
ARP_OPTIONS = {
    46: ("Harp", "竖琴"),
    24: ("Acoustic Guitar", "原声吉他"),
    0: ("Piano", "钢琴"),
    10: ("Music Box", "八音盒"),
    9: ("Glockenspiel", "钟琴"),
}


def measure(image_path: str) -> dict:
    """量图片：复用作曲特征 + 补算冷色 / 暗部 / 细节。"""
    hsv = load_and_validate_image(image_path)
    f = analyze_image_features(hsv)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    cool_mask = (h >= 0.45) & (h <= 0.75)  # 蓝 / 青
    dark_mask = v < 0.35
    detail = float(np.mean(f["upper_std"]) + np.mean(f["lower_std"])) / 2.0
    return {
        "warm_ratio": round(f["warm_ratio"], 3),
        "cool_ratio": round(float(np.mean(cool_mask)), 3),
        "mean_v": round(f["mean_v"], 3),
        "mean_s": round(f["mean_s"], 3),
        "contrast": round(f["contrast"], 3),
        "dark_ratio": round(float(np.mean(dark_mask)), 3),
        "detail": round(detail, 3),
        "scale_name": f["scale_name"],
        "bpm": f["bpm"],
    }


def pick(m: dict) -> tuple:
    """确定性规则：返回 (组合名, 理由)。顺序即优先级，第一条命中即定。"""
    warm, cool = m["warm_ratio"], m["cool_ratio"]
    bright, sat, con = m["mean_v"], m["mean_s"], m["contrast"]
    dark = m["dark_ratio"]
    if warm >= 0.45 and bright >= 0.5:
        if con >= 0.22 and sat >= 0.45:
            return "violin-cello", f"暖色占{warm:.0%}、亮度{bright:.2f}、对比{con:.2f}：暖而有张力，弦乐抒情最对味"
        return "flute-harp", f"暖色占{warm:.0%}、亮度{bright:.2f}：暖色落日 / 花的柔和感，长笛 + 竖琴"
    if cool >= 0.30 and dark >= 0.30 and con >= 0.18:
        return "trumpet-horn", f"冷色占{cool:.0%}、暗部{dark:.0%}、对比{con:.2f}：冷暗高对比，小号 + 圆号最凌厉"
    if dark >= 0.45 and con < 0.22:
        return "piano-cello", f"暗部{dark:.0%}、对比{con:.2f}：暗而平静，钢琴 + 大提琴沉稳"
    if cool >= 0.30:
        return "oboe-clarinet", f"冷色占{cool:.0%}：冷色调但不算暗，双簧管 + 单簧管明亮带棱角"
    if warm >= 0.45:
        return "flute-harp", f"暖色占{warm:.0%}但偏暗：仍走柔和路线，长笛 + 竖琴"
    return "flute-clarinet", f"暖{ warm:.0%} / 冷{cool:.0%}都不突出、饱和度{sat:.2f}：用干净通用的长笛 + 单簧管"


def cast_trio(m: dict) -> tuple:
    """合奏三声部的确定性规则：返回 (pad GM 号, bass GM 号, arp GM 号, 理由)。"""
    warm, cool = m["warm_ratio"], m["cool_ratio"]
    bright, con = m["mean_v"], m["contrast"]
    dark = m["dark_ratio"]
    if warm >= 0.45 and bright >= 0.5:
        return 48, 42, 46, "暖而明亮：弦乐垫 + 大提琴低音 + 竖琴琶音，柔和通透"
    if cool >= 0.30 and dark >= 0.30 and con >= 0.18:
        return 52, 43, 0, "冷暗高对比：合唱垫 + 低音提琴 + 钢琴琶音，冷峻空旷"
    if dark >= 0.45 and con < 0.22:
        return 88, 35, 10, "暗而平静：合成垫 + 无品贝斯 + 八音盒，沉稳安静"
    if cool >= 0.30:
        return 48, 42, 24, "冷色但不算暗：弦乐垫 + 大提琴低音 + 吉他琶音，明亮带棱角"
    return 48, 42, 46, "中性：弦乐垫 + 大提琴低音 + 竖琴琶音，通用"


def trio_names(trio: dict) -> str:
    """三声部配器写成一句中文，如“弦乐垫 + 大提琴 + 竖琴”。"""
    pad, bass, arp = trio["pad"], trio["bass"], trio["arp"]
    return f"{PAD_OPTIONS[pad][1]} + {BASS_OPTIONS[bass][1]} + {ARP_OPTIONS[arp][1]}"


def select_with_ai(image_path: str, m: dict, pair: str, reason: str,
                   trio: dict, trio_reason: str) -> dict:
    """可选的 AI 视觉复核：复核整套 5 件乐器的配器（主旋律对子 + 合奏三声部）。

    密钥来源（按顺序）：1) 环境变量 IMG2MUSIC_AI_API_KEY；
    2) 已存在库里的 DeepSeek 密钥（custom.deepseek，Hermes 同款）——通过
    ~/workspace/hermes-deepseek-key.py 拿一个 hsurr: 替身令牌，真密钥永远
    不进文件、不进日志，运行时在出站到 api.deepseek.com 时换回真密钥。
    两处都没有就跳过，绝不硬编码。

    环境变量（由主聊天通过安全入口存入，不进代码、不进仓库）：
      IMG2MUSIC_AI_API_KEY   密钥（不填就用已存的 DeepSeek 密钥）
      IMG2MUSIC_AI_BASE_URL  兼容 chat-completions 的地址（默认 DeepSeek）
      IMG2MUSIC_AI_MODEL     视觉模型名（DeepSeek 默认 deepseek-chat，
                             已验证 2026-11-29：能看图）
    返回 dict：{"used": bool, "pair": str|None, "trio": dict|None, "reason": str}
    """
    key = os.environ.get("IMG2MUSIC_AI_API_KEY", "").strip()
    base = os.environ.get("IMG2MUSIC_AI_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
    if not key and "deepseek.com" in base:
        # 回退到已存的 DeepSeek 密钥（替身令牌，只在发往 DeepSeek 时有效）
        try:
            import subprocess
            helper = Path.home() / "workspace" / "hermes-deepseek-key.py"
            if helper.exists():
                out = subprocess.run(
                    [sys.executable, str(helper)],
                    capture_output=True, text=True, timeout=30)
                token = out.stdout.strip()
                if token.startswith("hsurr:"):
                    key = token
        except Exception:  # noqa: BLE001 - 拿不到就跳过 AI，不报错
            pass
    if not key:
        return {"used": False, "pair": None, "trio": None,
                "reason": "未配置 IMG2MUSIC_AI_API_KEY 且没有已存 DeepSeek 密钥，"
                          "跳过 AI 复核，只用确定性规则"}
    import urllib.request

    model = os.environ.get("IMG2MUSIC_AI_MODEL", "")
    if not model:
        if "deepseek.com" in base:
            model = "deepseek-chat"  # 已验证：支持看图
        else:
            return {"used": False, "pair": None, "trio": None,
                    "reason": "未配置 IMG2MUSIC_AI_MODEL（需支持视觉的模型名），"
                              "跳过 AI 复核"}
    with open(image_path, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode()
    pairs_text = "、".join(f"{k}（{v[0]}：{v[1]}）" for k, v in PAIR_INFO.items())
    pad_text = "、".join(f"{p} {n[1]}" for p, n in PAD_OPTIONS.items())
    bass_text = "、".join(f"{p} {n[1]}" for p, n in BASS_OPTIONS.items())
    arp_text = "、".join(f"{p} {n[1]}" for p, n in ARP_OPTIONS.items())
    prompt = (
        "这是一张要转成音乐的图片。已测得："
        f"暖色占比{m['warm_ratio']}，冷色占比{m['cool_ratio']}，亮度{m['mean_v']}，"
        f"饱和度{m['mean_s']}，对比度{m['contrast']}，暗部占比{m['dark_ratio']}，"
        f"调式{m['scale_name']}，速度{m['bpm']}BPM。"
        f"确定性规则已选主旋律对子 {pair}（{reason}），"
        f"合奏三声部：{trio_names(trio)}（{trio_reason}）。"
        "请看图复核整套 5 件乐器的配器：主旋律对子只从以下组合里选，"
        f"三声部各自只从以下 GM 号里选：和声垫 {pad_text}；低音 {bass_text}；"
        f"琶音 {arp_text}。判断依据是色调冷暖（暖色偏柔和、冷色偏凌厉）、"
        "明暗、对比度、画面内容与情绪。只返回 JSON："
        "{\"pair\": \"...\", \"pad\": 48, \"bass\": 42, \"arp\": 46, "
        "\"reason\": \"一句话理由\"}。主旋律对子："
        f"{pairs_text}"
    )
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }).encode()
    req = urllib.request.Request(
        f"{base}/chat/completions", data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode())
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        ai_pair = parsed.get("pair", "")
        ai_trio = {"pad": int(parsed["pad"]), "bass": int(parsed["bass"]),
                   "arp": int(parsed["arp"])}
        if ai_pair not in PAIR_INFO:
            return {"used": False, "pair": None, "trio": None,
                    "reason": f"AI 返回了不在列表里的组合 {ai_pair!r}，保留确定性选择"}
        if (ai_trio["pad"] not in PAD_OPTIONS or ai_trio["bass"] not in BASS_OPTIONS
                or ai_trio["arp"] not in ARP_OPTIONS):
            return {"used": False, "pair": None, "trio": None,
                    "reason": "AI 返回了不在列表里的三声部乐器，保留确定性选择"}
        return {"used": True, "pair": ai_pair, "trio": ai_trio,
                "reason": parsed.get('reason', '')}
    except Exception as exc:  # noqa: BLE001 - AI 是可选复核，失败就回退
        return {"used": False, "pair": None, "trio": None,
                "reason": f"AI 复核失败（{exc}），保留确定性选择"}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="按图片内容自动选乐器。")
    ap.add_argument("image", help="输入图片路径")
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    ap.add_argument("--ai", action="store_true", help="有密钥时加 AI 视觉复核")
    args = ap.parse_args()
    m = measure(args.image)
    pair, reason = pick(m)
    pad, bass, arp, trio_reason = cast_trio(m)
    trio = {"pad": pad, "bass": bass, "arp": arp}
    ai = select_with_ai(args.image, m, pair, reason, trio, trio_reason) if args.ai else {
        "used": False, "pair": None, "trio": None,
        "reason": "未加 --ai，只用确定性规则"}
    if ai["used"] and ai["pair"]:
        final_pair, final_trio, final_reason = ai["pair"], ai["trio"], ai["reason"]
    else:
        final_pair, final_trio, final_reason = pair, trio, reason
    u_prog, l_prog = PAIR_PROGRAMS[final_pair]
    casting = [
        {"voice": "upper", "program": u_prog,
         "name": PAIR_INFO[final_pair][0].split(" + ")[0]},
        {"voice": "lower", "program": l_prog,
         "name": PAIR_INFO[final_pair][0].split(" + ")[1]},
        {"voice": "pad", "program": final_trio["pad"],
         "name": PAD_OPTIONS[final_trio["pad"]][0]},
        {"voice": "bass", "program": final_trio["bass"],
         "name": BASS_OPTIONS[final_trio["bass"]][0]},
        {"voice": "arp", "program": final_trio["arp"],
         "name": ARP_OPTIONS[final_trio["arp"]][0]},
    ]
    out = {"measurements": m, "rule_pair": pair, "rule_reason": reason,
           "rule_trio": trio, "rule_trio_reason": trio_reason,
           "ai": ai, "pair": final_pair, "trio": final_trio,
           "reason": final_reason,
           "pair_name": PAIR_INFO[final_pair][0],
           "trio_name": trio_names(final_trio),
           "casting": casting}
    if args.json:
        print(json.dumps(out, ensure_ascii=False))
        return
    print(f"图片：{args.image}")
    print(f"测量：暖色 {m['warm_ratio']:.0%}  冷色 {m['cool_ratio']:.0%}  "
          f"亮度 {m['mean_v']:.2f}  饱和度 {m['mean_s']:.2f}  "
          f"对比 {m['contrast']:.2f}  暗部 {m['dark_ratio']:.0%}  "
          f"调式 {m['scale_name']}  {m['bpm']} BPM")
    print(f"规则选择：{pair}（{PAIR_INFO[pair][0]}）—— {reason}")
    print(f"合奏三声部：{trio_names(trio)}—— {trio_reason}")
    print(f"AI 复核：{'已用，' if ai['used'] else '未用，'}{ai['reason']}")
    print(f"最终配器（5 件）：{PAIR_INFO[final_pair][0]} + {trio_names(final_trio)}"
          f"—— {final_reason}")


if __name__ == "__main__":
    main()
