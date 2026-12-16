# 让漫画动起来 · 实验 B

**一段漫画生成了好几个动画版本，怎样挑出前后接得上、又贴近原作的一组？** 我们先按分镜匹配度排列候选，再按需检查片段和接缝。在 kick 和 elf3 两篇验证故事中，按需实跑共调用评审 51 次，同目标全量回放需要 162 次，减少 **68.5%**，选出的组合相同。这个比例只计算评审调用。观众偏好与远距离状态记忆仍待验证。

[完整报告 Markdown](实验B完整实验报告.zh-CN.md)　[交互式 HTML](实验B完整实验报告.zh-CN.html)　[两页摘要](records/R07_答辩精简结论.zh-CN.pdf)　[图解版 PDF](records/R07_实验B最终报告.zh-CN.pdf)　[课堂展示 PPTX](展示.pptx)　[逐条图解与视频](media/README.md)　[A 的交接说明](docs/交接给A.md)　[对照 main 核对](docs/计划核对.md)

![elf3 原作、分镜与九个候选，绿色框为入选片段](records/R07/elf3/assets/comparison.jpg)

*图 1　上方是精灵故事的原漫画与彩色分镜。下方三行分别对应树下、挥手、追赶。每行先给出两格参考图，再展示三个版本。绿色框从上往下依次选了第 2、2、3 版，组成 223。*

## 先看演示

在 GitHub 上直接阅读 Markdown。要在正文放映视频，请下载整个分支并解压，双击本目录的《实验B完整实验报告.zh-CN.html》。保留旁边的 media 与 records 文件夹。顶部按钮可同步播放两组对照，正文第 7 节可逐条查看全部视频。

下载本分支后直接打开 [双片播放器](media/对照.html)。第一个例子是 elf3，约第 5 秒比较两种切镜方式。切到 kick 可比较第 4 秒的眼睛特写。PPT 第 11、12 页各嵌入两条视频，下载后用 PowerPoint 放映，分别点击两侧画面播放。不要向尚未打分的同学展示路径或评审结论。

## 从输入查到结果

| 阶段 | 实验内容 | 证据与入口 |
|---|---|---|
| W01、R01–03 | 整段基线、分镜切分、事实表、评审重复性与位置偏差 | [接口能力](docs/D00_接口能力与生成边界.zh-CN.md) · [第一阶段报告](records/R03_第一阶段报告.zh-CN.md) |
| W02、R04–06 | Love Hina 开发池，比较逐段、贪心、全局 DP，回放补生成与按需评审 | [第二阶段报告](records/R06_第二阶段报告.zh-CN.md) · [补充实验](records/R06补充报告.zh-CN.md) |
| R06.1–R06.5 | DINOv2、合成错误对照、局部复核、先看视频再比对分镜 | [视觉匹配](records/R062/vision.json) · [对照数据](records/R064/controls.json) |
| W03、W04、R07 | 冻结算法后生成 kick、elf3，实跑选片并离线比较 | [冻结配置](plans/R07_freeze.json) · [详细版源文](records/R07_实验B最终报告.zh-CN.md) · [摘要源文](records/R07_答辩精简结论.zh-CN.md) |
| 发布复核 | 检查 27 种组合、轮换接缝样本、复算贪心费用与合格子集、复核媒体 | [可核验结果](records/R07/benchmark.json) · [匿名问卷](records/R07/问卷_R07.zh-CN.md) |

前三阶段的报告保留当时的判断，跨阶段比较以 R07 发布版为准。开发仓库提交号仅用于溯源。此分支从上游 main 的 8ab72f2 建立，未合并开发仓库历史。

## 评测集与数据

[原片清单](records/R07/inputs.csv) 逐条列出故事、生成批次、输入与输出哈希、时长和费用。6 条整段原片、27 条分段原片，共 33 条。另有 16 条衍生视频。每个故事固定 9 条分段候选和 18 个接缝。所有故事均来自 Manga2Animate 评测材料，开发与验证分开。构造错误样本只用于诊断。

| 故事 | 用途 | 切分 | 主路径 | 可通过组合 | 留出分 | 结果明细 |
|---|---|---|---|---:|---:|---|
| Love Hina | 开发 | 4、4、7 秒 | 321 | 27/27 | 88.33 | [逐策略表](records/R07/lovehina/tables.md) |
| kick | 验证 | 5、5、5 秒 | 321 | 18/27 | 73.33 | [逐策略表](records/R07/kick/tables.md) |
| elf3 | 验证 | 5、5、5 秒 | 223 | 6/27 | 73.33 | [逐策略表](records/R07/elf3/tables.md) |

- 输入见 [事实表](plans/story_facts.json)、[分镜映射](plans/segment_inputs.json) 和 [提示词](plans/inputs)。原漫画、无损输入和模型权重按上游来源另取，参见 [来源说明](../docs/SOURCES.md)。
- [三故事对照](records/R07/summary_tables.md) 汇总两种划分。[各故事目录](records/R07) 下的 vision.json、unit_samples.json、select.json、media.json 分别记录视觉分、评审、选片与媒体。验证故事另有 lazy_live.json。分数为同模型留出评审。
- [构造规模实验](records/R07/scaling.json) 包含 18 组设置，每组 200 次模拟。20 段只测搜索规模。真实动画约 15 秒。
- [费用账本](ledger/calls.csv) 含试跑共 114.9678 元。任务详情在 [runs](records/runs)，评审日志在 [review_calls.jsonl](records/review_calls.jsonl)，原始评审响应按哈希保存在 judge_cache。账本中的任务标识只作核对。

## 代码与复现

在本目录用 Python 3.12 执行。第一条只读取版本内证据，包含视频哈希、枚举校验和规模模拟，无需 API 密钥、GPU 或模型权重。完整测试还需要 FFmpeg、ffprobe 及 [视觉依赖](requirements-vision.txt)。

```bash
python -m probes.release_check
python -m unittest discover -s tests -t .
```

重算一篇故事用 `python -m probes.r07_select --story elf3`，会覆盖该故事的选片表。三篇重算后运行 `python -m probes.r07_report_assets` 汇总，图表转换需支持 SVG 的 FFmpeg。人评包使用 `python -m probes.ballot` 单独生成。计算公式、评分复核与资料入口见详细报告附录 A 至 D。

| 环节 | 主要代码 |
|---|---|
| 生成、预算、任务恢复 | [runner](m2a_b/runner.py) · [方舟适配](m2a_b/seedance_ark.py) · [ledger](m2a_b/ledger.py) |
| 视频视觉特征与审查 | [vision](m2a_b/vision.py) · [judge](m2a_b/judge.py) · [scoring](m2a_b/scoring.py) |
| 固定池、动态规划与按需评审 | [selector](m2a_b/selector.py) · [VRLV](m2a_b/lazyverify.py) · [UA-DP](m2a_b/uadp.py) |
| 补生成、拼接与统计 | [replay](m2a_b/replay.py) · [media](m2a_b/media.py) · [问卷分析](probes/questionnaire_stats.py) |

本分支仅供课程项目协作。保留原漫画和上游作者权属。无须重提已入账的生成任务。
