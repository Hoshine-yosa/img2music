图片转双声部音乐工具（img2music2）
====================================

文件说明
--------
img2music2.py          主程序
img2music_demo.mid     示例 MIDI（可导入 FL Studio 编辑）
img2music_demo.wav     示例试听音频
sample_landscape.png   示例输入图片

安装依赖
--------
建议使用 Python 3.9 或更高版本。

在终端运行：
    python -m pip install numpy Pillow MIDIUtil

基本用法
--------
    python img2music2.py 照片.jpg --out 输出名

会生成：
    输出名.mid
    输出名.wav

生成并执行 MIDI 对位检查：
    python img2music2.py 照片.jpg --out 输出名 --check

使用附带示例图片：
    python img2music2.py sample_landscape.png --out my_music --check

输出说明
--------
MIDI 包含两个独立声部：上声部为 GM 长笛（程序号 73），
下声部为 GM 单簧管（程序号 71）。可将 .mid 文件直接拖入 FL Studio。

WAV 由程序内置的加法合成器渲染，不依赖 FluidSynth 或外部音源。

注意
----
程序只使用 numpy、Pillow 和 MIDIUtil 三个第三方库。
相同图片在相同程序版本与依赖环境下会生成确定性的音乐结果。
