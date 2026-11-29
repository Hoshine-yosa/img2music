# img2music · 图片转音乐

一张图片，一条命令，变成一首五声部音乐。

```bash
img2music 照片.jpg
```

输出 MIDI（可拖进 FL Studio / DAW）+ 立体声 WAV + MP3，全部确定性生成：
同一张图、同一组选项，跑多少次结果都一样。

## 它是怎么作曲的

1. **读图**：取整张图的 HSV 特征——平均亮度决定大调/小调，饱和度加权的
   主导色相决定主音，对比度 + 饱和度决定速度（72–128 BPM）。
2. **双声部对位**：用束搜索（beam search）在严格的对位法规则下写出
   上、下两个声部：强拍协和、弱拍不协和必须级进解决、禁止平行五八度、
   禁止声部交叉、大跳后必须折返。生成后自动跑 `--check` 验证，
   全部硬性规则通过才算合格。
3. **合奏**（`--ensemble`，默认开）：从同一套和弦再派生三个声部——
   弦乐和声垫、大提琴低音、竖琴琶音，一共五个声部。
4. **真实音色**：fluidsynth + SoundFont 渲染，每个声部分别渲染再按声像
   混合，峰值归一化到 0.89。

## 安装

```bash
pip install numpy Pillow midiutil
# fluidsynth（二选一）
sudo apt-get install fluidsynth        # Debian/Ubuntu
brew install fluid-synth               # macOS
```

音源（SoundFont，渲染真实音色用）——程序自带，不用另外装：

- 仓库里自带精简版音源 `soundfonts/FluidR3_GS.sf2`（3 MB，MIT），离线也能出声。
- 首次使用时程序会自动下载完整版 FluidR3 GM（141 MB）到
  `~/.cache/img2music/`，只下一次，之后缓存复用；下载失败就用自带精简版。
  不想下载就加 `--no-download`。
- 也可以自己指定音源：`--soundfont 路径`，或环境变量 `IMG2MUSIC_FLUIDR3` /
  `IMG2MUSIC_SF2_DIR`。
- 音乐会竖琴（可选，竖琴琶音用它更好听）：
  FreePats `ConcertHarp-20200702.sf2`，放到
  `~/workspace/soundfonts/orchestral/ConcertHarp-SF2-20200702/`；
  没有它时竖琴自动用 FluidR3 自带的竖琴（GM 46）。

fluidsynth 本身需要另外安装一次（`sudo apt-get install fluidsynth` /
`brew install fluid-synth`）；没有它时自动回退到内置 NumPy 加法合成
（只有两个主声部）。

## 用法

```bash
img2music 照片.jpg                                  # 默认：五声部 + 长笛/单簧管 + 检查报告
img2music 照片.jpg --voices 2                       # 只要双声部
img2music 照片.jpg --instruments flute-harp        # 换乐器组合
img2music 照片.jpg --instruments violin-cello
img2music 照片.jpg --instruments oboe-clarinet
img2music 照片.jpg --auto-instruments              # 按图片内容自动选乐器（暖->柔和，冷->凌厉）
img2music 照片.jpg --auto-instruments --auto-ai    # 再加 AI 视觉复核（需配密钥，见下）
img2music 照片.jpg --out-dir ~/Desktop              # 换输出目录（默认 outputs/）
img2music 照片.jpg --no-check                       # 跳过对位法检查报告
img2music 照片.jpg --no-soundfont                   # 不用真实音源
img2music 照片.jpg --no-download                    # 不自动下载完整音源（用自带精简版）
```

乐器组合（`--instruments`）：

| 选项 | 上声部 | 下声部 | 适合 |
| --- | --- | --- | --- |
| `flute-clarinet`（默认） | 长笛 | 单簧管 | 通用 |
| `flute-harp` | 长笛 | 音乐会竖琴 | 田园、落日、花 |
| `violin-cello` | 小提琴 | 大提琴 | 温暖、抒情 |
| `oboe-clarinet` | 双簧管 | 单簧管 | 木管二重奏 |
| `trumpet-horn` | 小号 | 圆号 | 冷、暗、凌厉 |
| `piano-cello` | 钢琴 | 大提琴 | 暗、沉稳安静 |

自动选乐器（`--auto-instruments`，见 `combined/select_instruments.py`）：
先量图片的暖色/冷色占比、亮度、饱和度、对比度、暗部占比，再按规则选组合——
暖色多就柔和（长笛 + 竖琴 / 小提琴 + 大提琴），冷色多就凌厉（小号 + 圆号），
暗而平静就钢琴 + 大提琴。不只选两个乐器：主旋律对子 + 合奏三声部
（和声垫、低音、琶音）一共 5 件乐器都按图片配好，做进主版本里。
离线可跑，同一张图永远选同一组。
想再加 AI 视觉复核就加 `--auto-ai`，它会把图发给视觉模型再看一遍整套 5 件乐器的配器，
不同意规则选的就改。密钥优先级：环境变量 `IMG2MUSIC_AI_API_KEY`，
否则用已经存好的 DeepSeek 密钥（custom.deepseek，Hermes 同款；真密钥不进文件，
只拿一个替身令牌，运行时换回）。模型默认 `deepseek-chat`（已验证 2026-11-29：
能看图；菊花图和绝区零图两张都复核通过，和规则选的一致）。
想换别的模型就设 `IMG2MUSIC_AI_MODEL`，换地址就设 `IMG2MUSIC_AI_BASE_URL`。
两处密钥都没有就只用规则选，不报错。

输出（在输出目录里，以图片文件名命名）：

```
<名字>-ens.mid / .wav / .mp3        五声部主版本（-ens 后缀）
<名字>-ens-<乐器组合>.mp3          换乐器组合时的版本
```

也可以直接用底层程序：

```bash
python3 combined/img2music2_combined.py 照片.jpg --out 名字 --ensemble --check
python3 combined/render_pairs.py 名字.mid 103 名字 --pair flute-harp
```

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `img2music.py` | 一键入口：串起作曲、检查、换乐器、转 MP3 |
| `combined/img2music2_combined.py` | 作曲核心：双声部对位求解 + 合奏声部 + fluidsynth 渲染 + 检查报告 |
| `combined/render_pairs.py` | 把已生成的双声部 MIDI 用指定乐器组合重渲染 |
| `combined/select_instruments.py` | 按图片内容自动选乐器（确定性规则 + 可选 AI 视觉复核） |
| `verify_two_voice.py` | 独立的双声部对位检查器（不依赖主程序） |
| `combined/README-v1.md` / `README-v3.txt` | 合并前的两个版本说明（作曲核心由 V1 打底，并入 V3 的三条加严检查） |

## 已知限制

- 轨道名只支持 ASCII（midiutil 的限制），程序内部已全部用英文轨道名。
- NumPy 回退合成只渲染两个主声部；合奏的附加声部需要 fluidsynth。
- 竖琴音源缺失时用 FluidR3 自带的竖琴（GM 46）代替。

## License

MIT
