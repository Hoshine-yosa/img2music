#!/usr/bin/env python3
"""独立验证双声部 MIDI（不信任程序自带的 --check 报告）。

用法：python3 verify_two_voice.py <mid文件> [主音 MIDI，如 64]
检查：每声部最大跳进、平行五度/八度、强拍不协和、声部交叉/过近、
      终止式（最后一音是否为 tonic / octave）。
"""
import struct
import sys

CONSONANT = {0, 3, 4, 7, 8, 9}  # 同度/三度/五度/六度/八度（mod 12）


def parse_midi(path):
    data = open(path, "rb").read()
    assert data[:4] == b"MThd", "not a MIDI file"
    fmt, ntrk, ppq = struct.unpack(">HHH", data[8:14])
    pos = 14
    tracks = []
    for _ in range(ntrk):
        assert data[pos:pos + 4] == b"MTrk"
        ln = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        pos += 8
        end = pos + ln
        tick = 0
        notes = []  # (start_tick, end_tick, pitch, vel)
        open_notes = {}
        status = 0
        while pos < end:
            d = 0
            while True:
                b = data[pos]; pos += 1
                d = (d << 7) | (b & 0x7F)
                if not (b & 0x80):
                    break
            tick += d
            b = data[pos]
            if b >= 0x80:
                status = b; pos += 1
            typ = status & 0xF0
            if typ in (0x90, 0x80):
                p, v = data[pos], data[pos + 1]; pos += 2
                if typ == 0x90 and v > 0:
                    open_notes.setdefault(p, []).append((tick, v))
                else:
                    if p in open_notes and open_notes[p]:
                        st, vv = open_notes[p].pop(0)
                        notes.append((st, tick, p, vv))
            elif typ in (0xC0, 0xD0):
                pos += 1
            elif typ in (0xA0, 0xB0, 0xE0):
                pos += 2
            elif status == 0xFF:
                pos += 1
                ln2 = 0
                while True:
                    b = data[pos]; pos += 1
                    ln2 = (ln2 << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                pos += ln2
            elif status in (0xF0, 0xF7):
                ln2 = 0
                while True:
                    b = data[pos]; pos += 1
                    ln2 = (ln2 << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                pos += ln2
            else:
                pos += 1
        tracks.append(sorted(notes))
        pos = end
    return ppq, tracks


def active(notes, tick):
    """在 tick 时刻发声的音高（取最高的那个）。"""
    best = None
    for st, en, p, v in notes:
        if st <= tick < en:
            best = p if best is None else max(best, p)
    return best


def main():
    path = sys.argv[1]
    tonic = int(sys.argv[2]) if len(sys.argv) > 2 else None
    ppq, tracks = parse_midi(path)
    voice_tracks = [t for t in tracks if t]
    print(f"{path}: PPQ={ppq}, {len(voice_tracks)} 条有音符的轨")
    if len(voice_tracks) < 2:
        print("声部不足两条，无法验证对位")
        return
    upper, lower = voice_tracks[0], voice_tracks[1]
    print(f"上声部 {len(upper)} 音，下声部 {len(lower)} 音")
    for name, notes in [("上声部", upper), ("下声部", lower)]:
        pitches = [p for _, _, p, _ in notes]
        leaps = [abs(pitches[i + 1] - pitches[i]) for i in range(len(pitches) - 1)]
        big = sum(1 for l in leaps if l > 7)
        steps = sum(1 for l in leaps if l <= 2)
        print(f"{name}：最大跳进 {max(leaps) if leaps else 0} 半音，"
              f"大跳(>7) {big} 次，级进占比 {steps / max(1, len(leaps)) * 100:.0f}%")
    eighth = ppq // 2
    total_ticks = max(n[1] for t in voice_tracks for n in t)
    steps_n = total_ticks // eighth + 1
    par5 = par8 = strong_diss = crossings = too_close = 0
    prev = None
    for s in range(steps_n):
        tick = s * eighth
        u, l = active(upper, tick), active(lower, tick)
        if u is None or l is None:
            prev = None
            continue
        if u < l:
            crossings += 1
        if u - l < 3:
            too_close += 1
        iv = (u - l) % 12
        bar_pos = s % 8
        if bar_pos in (0, 4) and iv not in CONSONANT:
            strong_diss += 1
        if prev is not None:
            pu, pl, piv = prev
            if u != pu and l != pl:  # 两声部都移动了
                same_dir = (u - pu) * (l - pl) > 0
                if same_dir and piv == 7 and iv == 7:
                    par5 += 1
                if same_dir and piv == 0 and iv == 0:
                    par8 += 1
        prev = (u, l, iv)
    print(f"平行五度 {par5} 次，平行八度 {par8} 次，"
          f"强拍不协和 {strong_diss} 次，声部交叉 {crossings} 次，"
          f"声部间距<小三度 {too_close} 次")
    if tonic is not None:
        for name, notes in [("上声部", upper), ("下声部", lower)]:
            last = notes[-1][2] % 12
            print(f"{name}最后一音：{'是主音/八度' if last == tonic % 12 else '不是主音'} "
                  f"(pitch class {last}, tonic {tonic % 12})")


if __name__ == "__main__":
    main()
