# lip-voice-studio

让一段对着镜头说话的视频念一份新稿：用克隆的本人声音念，只改嘴型。

[English](README.md)

> **四方对比**，用的是作者本人的片段（AI 合成，本人授权演示）。从左到右：原片、Wav2Lip、LatentSync 1.6、MuseTalk 1.5、本工具。[带声音的视频](https://github.com/raylu2099/lip-voice-studio/releases/download/v0.1.0/four-way-comparison.mp4) · [方法和评分](benchmarks/2026-12-21-four-way.md)
>
> **20 秒加长对比**，只比 LatentSync 1.6 原版和本工具（同样是 AI 合成，本人授权演示）：[带声音的视频](https://github.com/raylu2099/lip-voice-studio/releases/download/v0.1.0/two-way-20s-comparison.mp4) · [方法和评分](benchmarks/2026-12-22-two-way-20s.md)
>
> ![第 55 帧下半脸：原片、Wav2Lip、LatentSync、MuseTalk、lip-voice-studio](https://github.com/raylu2099/lip-voice-studio/releases/download/v0.1.0/four-way-lower-face-frame-55.png)

```sh
python3 studio.py run --face 底片.mp4 --ref 参考音.wav --ref-text 参考音逐字稿.txt \
  --script 新稿.txt --output 成片.mp4
```

中途断了（断网、显卡额度、某句模型老念错），**原样再跑同一条命令**就会接着做，做完的步骤（包括花钱的显卡改嘴）不会重来。

## 做了什么

| 步骤 | 做法 |
|---|---|
| 配音 | 稿子按整句切段（段落之间不合并）。每段用 **Qwen3-TTS** 按参考音克隆声音念几遍（备选 dots.tts），每一遍都在本机用 **Whisper large-v3-turbo** 转写，再和稿子逐字比：中文按拼音比（同音字不误判），数字整串比。有错字、漏字、多字的那遍不要，只重念错的那段。逗号、句号处的停顿拉到自然长度。 |
| 验脸 | 用 **MediaPipe Face Landmarker** 逐帧找脸，有一帧找不到就停，在花显卡钱之前拒绝。脸太小（不到画面宽度 30%）先裁脸放大给模型，改完缩回贴回原位。 |
| 改嘴 | **LatentSync 1.6**（字节跳动）加 MediaPipe 定位，之后用 **GFPGAN v1.4** 修嘴部；可在本机 NVIDIA 显卡跑，也可用你自己的 Modal 账号跑。 |
| 校色 | 只取渲染结果的嘴和下半张脸，其余像素全是原片。下半脸的肤色对齐原片，全程在 YUV 上处理（每转一次 RGB 画面就暗一点）。 |
| 质检 | 和原片比：两颊、额头、下巴的颜色，背景，嘴部清晰度，嘴的张合幅度，帧数。明显变差就不导出（退出码 4）；人看过觉得没问题，加 `--accept-qc` 重跑。 |
| 输出 | 与底片同分辨率，25 fps H.264，48 kHz AAC，完整解码检查通过才落盘，已有文件不覆盖。 |

## 安装

都需要：Python 3.10+、FFmpeg 和 ffprobe（带 libx264）。

### macOS Apple Silicon（本机配音，Modal 改嘴）

```sh
git clone <本仓库> && cd lip-voice-studio
uv venv --python 3.12 .venv-voice
uv pip install --python .venv-voice/bin/python \
  'mlx-audio==0.6.10' 'mlx==0.32.5' 'numpy<3' soundfile 'huggingface-hub>=0.30' transformers pypinyin
uv venv --python 3.12 .venv-face
uv pip install --python .venv-face/bin/python 'mediapipe==0.10.21' 'numpy<2' opencv-python-headless
pip install 'modal<1.7' && modal setup        # 用你自己的 Modal 账号
export LVS_VOICE_PYTHON=$PWD/.venv-voice/bin/python
export LVS_FACE_PYTHON=$PWD/.venv-face/bin/python
export LVS_LIP_MODE=modal LVS_ALLOW_UPLOAD=1  # 明确同意：底片和配音会上传到 Modal
python3 studio.py doctor --models all
```

第一次运行会下载 Qwen3-TTS（约 4 GB）、Whisper large-v3-turbo（约 1.6 GB）、人脸模型（3.6 MB），并在 Modal 上构建镜像（约 10–15 分钟，只构建一次）。细节见 [配音](backends/voice.md)、[改嘴](backends/lip.md)。

### Linux + NVIDIA 显卡（全部本机）

显存 18 GB 以上。按 [backends/lip.md](backends/lip.md) 装好 LatentSync，再：

```sh
python3 -m venv .venv && .venv/bin/pip install faster-whisper pypinyin mediapipe==0.10.21 opencv-python-headless
export LVS_ASR_PYTHON=$PWD/.venv/bin/python LVS_FACE_PYTHON=$PWD/.venv/bin/python
export LVS_LIP_MODE=cuda LATENTSYNC_ROOT=/path/to/LatentSync LATENTSYNC_PYTHON=/path/to/latentsync/python
export LVS_GFPGAN=/path/to/GFPGANv1.4.pth LVS_LANDMARKER=/path/to/face_landmarker.task
```

mlx-audio 版 Qwen3-TTS 只能在 Apple Silicon 上跑。Linux 上可用你有权使用的任何配音工具先出 `speech.wav`，再跑 `studio.py sync --face 底片.mp4 --audio speech.wav --output 成片.mp4`；或按 [backends/voice.md](backends/voice.md) 的任务格式接入别的模型。

## 示例

```sh
cat > 新稿.txt <<'TXT'
大家好，这是一段测试稿。2026年，这个工具的速度提升了35%。

我们只改嘴型，画面其他地方保持不变。
TXT
python3 studio.py run --face 底片.mp4 --ref 参考音.wav --ref-text 参考音逐字稿.txt --script 新稿.txt --output 成片.mp4
```

- 底片：一个连续镜头，每帧都能看到大致正面的脸，不短于新配音（否则加 `--loop-video`）。`--start 12.5` 从第 12.5 秒开始用。
- 参考音：同一个人 5–20 秒的干净说话；逐字稿是参考音里说的原话，不是新稿。
- 某个词模型总念错：`--say '写法=念法'`，比如换成同音字。
- 只配音：`studio.py clone ... --output speech.wav`；只改嘴：`studio.py sync --face ... --audio speech.wav ...`。
- 加 `--keep-work` 保留中间文件，在 `成片.mp4.work/`（每遍转写结果在 `voice/seg*/state.json`，质检数值在 `qc.json`）。

## 费用

配音和转写在你的 Mac 上跑，不花钱。Modal 改嘴按显卡秒数计费，记到你的账号。L40S 写这份文档时标价约每小时 1.95 美元，10 秒镜头连启动和 GFPGAN 约 3–5 分钟，即 **每条约 0.1–0.2 美元**；第一次另有 10–15 分钟 CPU 构建镜像（几美分）。以 modal.com 当前价格为准，跑完第一条后用 `modal billing` 或网页后台核对。我们的实测记录见 [TESTING.md](TESTING.md)。

## 常见报错

| 报错 | 怎么办 |
|---|---|
| `face check failed: no face found in N of M frames` | 换一段每帧都能看到脸、没有大幅转头的镜头，或用 `--start` 避开。 |
| `segment N failed after 3 rounds … heard: …` | 模型一直念错这句。改写措辞、用 `--say`，或加 `--rounds`。念对的段落会保留。 |
| `QC failed: chin colour differs …`（退出码 4） | 对比 `成片.mp4.work/restored.mp4` 和 `source25.mp4`，没问题就加 `--accept-qc` 重跑。 |
| `Modal uploads the video … set LVS_ALLOW_UPLOAD=1` | 用 Modal 会上传素材并扣你的钱，所以要你明确打开。 |
| `source video is shorter than the speech` | 换更长的底片、缩短稿子，或加 `--loop-video`。 |
| `output already exists` | 换个输出文件名，程序不覆盖任何文件。 |

## 现状与已知问题

已实测（见 [TESTING.md](TESTING.md) 和 [benchmarks/](benchmarks/)）：Apple Silicon Mac 本机克隆配音与逐句核对；Modal（L40S）改嘴；Mac 上校色、质检、导出；中文稿；单人正面镜头，脸大、脸小都跑过。

还没实测：Linux + NVIDIA 本机显卡路径；英文和其他语言；侧脸；画面里不止一张脸；几分钟以上的长片；用 dots.tts 配音；用 MuseTalk 改嘴。

已知问题：
- 嘴可能张得比语音需要的小；盲评里一位评审判为“嘴型幅度不足”（见 [benchmarks/2026-12-21-four-way.md](benchmarks/2026-12-21-four-way.md)）。
- 短停顿时嘴不一定合上；20 秒对比里一位评审因此判“停顿”不合格（见 [benchmarks/2026-12-22-two-way-20s.md](benchmarks/2026-12-22-two-way-20s.md)）。
- 验脸用的检测器和尺寸限制与改嘴模型自己的认脸一致，但本机和显卡镜像的 MediaPipe 版本不同，处在临界的帧仍可能验脸通过、上显卡后报 Face not detected。常见原因是脸在画面里太小；请拍近一些或先裁切。
- 质检拿下巴上的几个点和底片比颜色。深色高领贴着下巴时，这一项可能超限误报，画面其实没问题：看过确认后加 `--accept-qc` 重跑。

## 伦理与授权

只用于你本人，或明确同意这种用途的人的脸和声音。发布时按平台要求标注 AI 生成或 AI 修改。不得用来冒充他人、欺骗、诽谤或骚扰。LatentSync 1.6 权重采用 CreativeML Open RAIL++-M 许可，其中的使用限制（不得违法使用、不得为伤害他人制造虚假信息、不得诽谤骚扰等）对你同样有效，详见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 开发

```sh
python3 -m unittest discover -s tests -v   # 不需要显卡和模型；装了 NumPy、OpenCV 会多跑两项
```

测试用替身后端检查：分段、对稿、重念、验脸拒绝、裁脸贴回、校色尺寸、质检阈值、分辨率保持、断点续跑。模型对比见 [BENCHMARK.md](BENCHMARK.md)。

## 许可

代码：[Apache-2.0](LICENSE)。模型和依赖库各自保留原许可：[THIRD_PARTY.md](THIRD_PARTY.md)。
