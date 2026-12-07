# 研究计划来源核验与复用边界

版本：Plan v2。v1核验日期为2026-12-06；v2保留既有证据，新增两项评价来源并复核M2关键调用路径。本文是来源台账，不是模型复现报告；没有运行模型、付费生成或训练。材料发布与本轮审核记录另见[审核报告](REVIEW.zh-CN.md)。

本文记录 **13 项关键来源**（保留v1的11项，v2新增VBench与T2V-CompBench；本轮不声称重读全部旧来源），使用 `SRC_*` 标识。**文献支持方法具有先例或值得研究，不等于证明本项目的漫画、模型和预算下必然有效。** 所有本项目小样本规模、停止条件、角色分工和实验顺序均应标为本项目设计建议，而非作者结论。

版本说明：下列原11项中的“本轮读取/核验”等记述是v1的历史核验记录，除明确注明v2再次核对的事项，不代表v2重查了所有页面或仓库。v2实际新增及复核范围见末节。

## 1. 基础代码状态与引入方式

## SRC_M2_CODE

### Manga2Animate 固定实现

- 仓库：<https://github.com/annchenn/Manga2Animate>
- 固定提交：`9f9d3d454c913f9e50eba9ba99b7d5b40e9c2999`。
- 本轮再次读取：`src/create_video.py` 364–543 行；README；完整递归文件树；仓库元数据。
- 确认：整分镜路线创建两个完整候选并二选一；逐格路线先生成全体候选，再在选择时使用前一个已选片段。不是根据上一段实际成片再生成下一段。
- 证据：<https://github.com/annchenn/Manga2Animate/blob/9f9d3d454c913f9e50eba9ba99b7d5b40e9c2999/src/create_video.py#L364-L543>
- v2时长配置证据：<https://github.com/annchenn/Manga2Animate/blob/9f9d3d454c913f9e50eba9ba99b7d5b40e9c2999/src/video_models.py>，`ref_duration`与`panel_clamp`并非所有后端同值；15秒不能外推为统一极限。
- 适用结论：固定候选池的选择算法实验与这条逐格路径兼容；需要另行区分原短片基线与我们新增的多批次长故事基线。
- 不支持的结论：作者完全没有考虑一致性；所有视频模型最多 15 秒；该代码已经证明长期故事状态保持；我们的改进必然有效。
- 状态：**CODE_VERIFIED / NOT_EXECUTED**。

### 文件规模与许可观察（本轮新核验）

递归树 `truncated=false`，包含 570 个 blob，总大小 **170,805,457 字节**。其中 `project_page/` 172 文件、**164,379,104 字节**，主要包含演示媒体；`src/` 16 文件、165,474 字节；`prompts/` 18 文件、82,267 字节；`mangaeval/` 340 文件、4,789,856 字节。GitHub 仓库 `size` 是含历史的另一口径，不能与当前树大小混用。

固定版本根目录未找到 LICENSE；直接请求根目录 LICENSE 返回 404，仓库元数据 `license=null`。树中可见的是 `mangaeval/vbench`、RAFT、AMT、CoTracker、ViStoryBench 等子组件各自的许可证，**不能据此给整个 Manga2Animate 标成 MIT 或 Apache**。README 未给出覆盖主流程的明确许可证。这里记录查到的事实，不推定授权不存在或替作者补许可证。

本轮可以立即发布我们自写的研究计划、要求清单、来源链接、固定上游版本信息和获取说明。若需要代码入口，优先保存明确固定 SHA 的上游获取/检出说明或 gitlink，让实验者取得原始代码；没有必要为发布计划复制约 164 MB 的网站媒体。未来实际复制改造哪些主流程文件，应保留原作者与来源信息，并对实际采用文件的许可状态作明确记录。**上游许可状态不妨碍本轮发布我们自己的计划材料；不要因此把整轮交付暂停。**

## 2. 方法与论文来源

## SRC_M2_PAPER

### 基础方法与实验边界

- 论文：<https://arxiv.org/html/2610.26851v1>
- 项目演示：<https://annchenn.github.io/Manga2Animate/>
- 本轮读取状态：论文网页正常返回；方法、实现与实验细节沿用固定版本并与本轮代码关键路径复核。
- 支持：漫画→脚本→彩色分镜→视频的中间表示；作者主要设置为六格短故事；脚本/分镜审核与视频选择具有不同作用。
- 限制：论文效果为作者配置下的报告，不能作为本组 CPU、API 替换后的效果承诺；历史美元成本不是当前报价。当前代码实际调用链优先于论文中未落实到代码的概括。
- 状态：**PRIMARY_READ / AUTHOR_REPORTED_RESULTS / NOT_REPRODUCED**。

## SRC_SKALD

### 固定候选池的整体镜头选择

- 论文摘要：<https://arxiv.org/abs/2503.08010>（本轮确认 v2，2025-08-15 修订）。
- 全文：<https://arxiv.org/html/2503.08010v2>
- 正式论文：<https://openaccess.thecvf.com/content/ICCV2025/papers/Lu_SKALD_Learning-Based_Shot_Assembly_for_Coherent_Multi-Shot_Video_Creation_ICCV_2025_paper.pdf>
- 支持：从多个镜头候选中组织整体连贯视频已有直接先例；作者使用学习得到的 LCA 连贯性评分和 beam search。
- 可借：区分局部画面好与整体组合好、对候选组合进行搜索。
- 限制：该文不是漫画专属算法；本轮没有确认到可直接下载的官方评分器权重，不应安排依赖它的复现。我们提出的无需训练评分加动态规划，是待验证适配，不是论文原方法，也不代表首次全局选片。
- 状态：**PRIMARY_READ / WEIGHTS_NOT_CONFIRMED / NOT_EXECUTED**。

## SRC_GROUNDSHOT

### 参考图质量筛选与实体记忆

- 论文：<https://arxiv.org/html/2606.20799v3>
- 仓库：<https://github.com/YixuannnL/GroundShot>
- 固定提交：`3bb62c429d9ac19300414b409bb22ab482d44ce7`。
- 关键源码：`groundshot/memory/memory.py`、`groundshot/selection/`、`groundshot/scheduling/scheduler.py`。
- 本轮重新读取 README：核心代码已公开；GroundBench、评测代码、可运行例子仍有待发布项；当前视频后端支持 Vidu。
- 支持：可靠标准参考、辅助视角、质量门槛和有限参考集合具有可复用代码基础。
- 限制：身份参考保护不等于道具归属/破损状态已经解决；本地辅助模型、漫画脸适用性、默认阈值与 CPU 性能均需要本组验证。不能把训练免除解释成没有本地模型或运行成本。
- 状态：**PRIMARY_READ / REPOSITORY_PRESENT / NOT_EXECUTED**。

## SRC_VIDEOMEMORY

### 资产库可复用，但动态状态必须按实际代码判断

- 论文：<https://arxiv.org/html/2601.03655v1>
- 演示：<https://hit-perfect.github.io/VideoMemory/>
- 仓库：<https://github.com/EnVision-Research/VideoMemory>
- 固定提交：`a4b1545f396a3a9c178beccc6d0c9f0ea3440b3a`。
- 本轮重读代码：`src/agents.py`、`src/prompts.py` 的资产规则。
- 确认：主图顺序为 storyboard→memory→visualization→END；提示规则按姓名与年龄复用角色，道具规则设为不变，场景按地点/时间变体复用。
- 支持：人物/物品/场景资产组织、参考图生成关键帧值得拆借。
- 限制：检查到的主图和规则不支持把“视频确认杯子碎裂后更新状态”认定为已完整实现。不能把论文动态记忆叙述直接当作公开代码能力；也不能仅看顶层图便断言所有工具内部绝无循环。
- 状态：**CODE_VERIFIED / PAPER_CODE_SCOPE_DISTINGUISHED / NOT_EXECUTED**。

## SRC_CANVAS

### 具有状态与场景约束的故事板

- 论文：<https://arxiv.org/html/2604.13452v1>
- 项目：<https://ishani-mondal.github.io/canvas-project-page/>
- 支持：人物、背景和物品的连续性需要显式表示，尤其在跨镜头重现与状态变化时；不应把保持一致理解成所有东西永久不变。
- 可借：人物/地点/物品分开组织、场景参考与剧情事实的检查思路。
- 限制：主要任务是故事板，不是本组长视频效果的保证；本轮没有确认官方完整运行实现，不把第三方复现冒充作者代码。
- 状态：**PRIMARY_READ / OFFICIAL_RUNNABLE_CODE_NOT_CONFIRMED**。

## SRC_AARD

### 多分钟记忆与分段测试思路，公开仓库尚无生成框架

- 论文：<https://arxiv.org/html/2605.06924v1>
- 演示：<https://dxlong2000.github.io/AARD/>
- 仓库：<https://github.com/dxlong2000/AARD>
- 本轮完整树：`05b5bf7bad547cd0cfad8634a54d84f20a784f5c`；`truncated=false`。
- 仅 7 个文件：README、LICENSE、5 张 assets 图片。未见生成程序。
- 支持：文字状态、图片、视频记忆；分段生成模式选择；跨较长间隔的人物/物品/场景重现测试可以借鉴。
- 限制：有论文与演示不等于有现成运行框架；多轮候选图像与视频可能显著增加成本。最终时长与候选预算是我们项目自己选择，不必照搬论文规模。
- 状态：**PRIMARY_READ / TREE_VERIFIED / NO_GENERATION_CODE_IN_OBSERVED_TREE**。

## SRC_STATESTREAM

### 预期状态与视觉确认分离

- 论文：<https://arxiv.org/html/2611.40451v1>
- 仓库：<https://github.com/Colezwhy/StateStream>
- 已核固定代码版本：`70b2ca3a5093109e696c2440bfe0ba892f0d32af`（本轮重新核验论文接口限制，不声称本轮重读全仓库）。
- 支持：把请求发生的变化与已经有视觉证据的变化分开；检查结果后决定步骤推进与记忆写入。
- 关键限制：论文 §4.5 明确需要兼容注意力与 KV-cache 接口，并将商业模型集成列为未来工作。对 API 路线只能借外层思想并另作实现，不能声称直接移植完整内部记忆机制。
- 状态：**PRIMARY_READ / BLACKBOX_API_NOT_DROP_IN**。

## SRC_LONGLIVE_EVAL

### 长期状态与重现的分项评价

- 仓库：<https://github.com/NVlabs/LongLive>
- 固定提交：`d8cef331ea9375b3ec6d1de30e9317b950418021`。
- 文档：<https://github.com/NVlabs/LongLive/blob/d8cef331ea9375b3ec6d1de30e9317b950418021/Agentic-LongLive/docs/benchmark.md>
- 演示：<https://nvlabs.github.io/LongLive/Agentic-LongLive/>
- 本轮重新读取文档：支持兼容视觉模型接口；身份、状态、地点、重访等分别评价；状态分数是 confirmed/(confirmed+contradicted)，not visible 不在分母。
- 可借：分项检查、保存逐片段判断、状态事实和地点重现的评估结构。
- 限制：我们必须另报不可见/未确认与必要事件遗漏，不能靠隐藏物品获得高分。原协议每镜头一次、不允许 best-of-N；若本项目使用多候选与重试，要明确是改造后的协议，不冒称原基准结果。
- 状态：**CODE_DOCUMENT_VERIFIED / PROTOCOL_ADAPTATION_REQUIRED**。

## SRC_GIVER

### 固定检查要求、分阶段修复与未知状态

- 论文：<https://arxiv.org/html/2611.39307v1>（本轮读取方法、实验说明与附录规则）。
- 支持：先固定需要检查的要求及其依赖关系，再把视频观察对应到具体要求；区分已通过、已失败、尚不可判断；限制修复可以改动哪些内容，避免每次审核任意改写目标。
- 可借：先核对起始画面，再检查动作；把“未看见杯子破碎”与“确认杯子完好”分开；到达预算上限后保留失败或未知结果，不自动算通过。
- 关键边界：论文所述图主要组织**一个镜头内部各项检查的先决条件**，不是跨镜头状态转移图。把它用于我们的长故事记忆审核，需要另外设计跨镜头状态与证据规则。
- 限制：本轮确认的是论文和附录方法，没有确认可直接运行的完整官方框架；多轮检查与修复也会消耗 API 调用。不能把论文报告的收益直接套到我们的模型、素材与预算。
- 状态：**PRIMARY_READ / METHOD_REUSE_CANDIDATE / RUNNABLE_CODE_NOT_CONFIRMED / NOT_EXECUTED**。

## SRC_ANIMAKER

### 上下文评分与树搜索生成候选

- 论文：<https://arxiv.org/html/2506.10540v2>，AniMaker: Multi-Agent Animated Storytelling with MCTS-Driven Clip Generation。
- 本轮读取：§3.2–3.3；特别是 Photography Agent 的 MCTS-Gen 和 Reviewer Agent 的 AniEval。
- 支持：单个片段质量与前后片段衔接是不同目标；作者将候选片段组织为树，并让后续片段的评价反过来影响此前节点的选择。这为“不能只挑每段单独最好看的视频”提供直接方法先例。
- 可借：上下文质量分项、有限候选搜索、设置搜索与审核预算。
- 关键边界：作者的 MCTS-Gen 包含边生成边搜索，不等于本组计划的“同一批固定候选，比较不同选择算法”。若后段生成依赖某个具体前段，应保留依赖关系，不能当作任意可组合的独立候选。
- 限制：论文采用包括 Wan 2.1 在内的完整制作链；本轮仅核论文，不声称已经验证完整代码、CPU 可运行性或我们 API 配置下的成本。多代理数量本身不能成为本项目技术收益的证据。
- 状态：**PRIMARY_READ / METHOD_REUSE_CANDIDATE / FULL_STACK_NOT_REPRODUCED / NOT_EXECUTED**。

## SRC_VBENCH
### VBench：视频质量分项而非单一总分

- 论文：<https://arxiv.org/abs/2311.17982>；CVPR 2024。
- 正式论文链接：<https://openaccess.thecvf.com/content/CVPR2024/papers/Huang_VBench_Comprehensive_Benchmark_Suite_for_Video_Generative_Models_CVPR_2024_paper.pdf>。
- 官方代码：<https://github.com/Vchitect/VBench>。
- 本轮观察并固定的仓库提交：`fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490`；tree `1b6f4d91a465144fc727e4d41f087f9c83f4aaef`。
- 固定README：<https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/README.md>。
- 已确认：VBench基础评价分为16个维度，包含主体一致性、背景一致性、时序闪烁、运动平滑、动态程度、动作、颜色、空间关系、场景和风格等。官方README将不同维度分别列出，并区分视频质量与语义项目。
- 可借：为基础一致性逐项记录证据，同时把动态程度/动作与外观稳定分开，避免只因为人物不动就认为结果更好。
- 重要边界：基础VBench的16维不等于本项目44个检查项；高主体/背景相似度不是漫画事实或长期物品状态已正确的证明。正常切镜、场景转移和剧情要求的变化必须按镜头/事件背景解释；这是本项目的适配判断，不能把跨场景相似度下降一律当失败。
- 自定义视频入口限制：固定README第209行只明确列出六项可用于customized videos/prompts：subject_consistency、background_consistency、motion_smoothness、dynamic_degree、aesthetic_quality、imaging_quality。不能声称“输入任何漫画视频，16维或44项全部无需适配即可自动评分”。其他维度需核对该维度的元数据与调用要求。
- 资源边界：官方环境说明和依赖包括PyTorch/CUDA及多种视觉模型；本轮未验证CPU运行速度或4060 8GB可用性。不把整套VBench作为首轮硬依赖；先借评价维度人工诊断，只有需要时拆用少量现成指标。
- 版本边界：同一官方仓库还包含VBench++的I2V/Long模块与VBench-2.0，不能把这些新增组件的能力归给2024基础16维方法。本次未核验或要求复现这些完整扩展。
- 状态：**PRIMARY_READ / OFFICIAL_README_VERIFIED / METRICS_NOT_RUN / CPU_GPU_NOT_VERIFIED**。

## SRC_T2V_COMPBENCH
### T2V-CompBench：状态变化、关系、动作归属与数量分别检查

- 论文：<https://arxiv.org/abs/2407.14505>；本轮页面为v2，2025-01-15修订；CVPR 2025。
- 正式论文：<https://openaccess.thecvf.com/content/CVPR2025/papers/Sun_T2V-CompBench_A_Comprehensive_Benchmark_for_Compositional_Text-to-video_Generation_CVPR_2025_paper.pdf>。
- 官方项目：<https://t2v-compbench-2025.github.io/>。
- 官方代码：<https://github.com/KaiyueSun98/T2V-CompBench>。
- 本轮观察分支`V2`，固定提交：`dd5eff7b93af0550b9efa2bdabbb21b3b017ceda`；tree `734cb47e493be69a67a915c6993615971685f342`。
- 固定README：<https://github.com/KaiyueSun98/T2V-CompBench/blob/dd5eff7b93af0550b9efa2bdabbb21b3b017ceda/README.md>。
- 已确认：7类包括稳定属性绑定、动态属性绑定、空间关系、运动绑定、动作绑定、物体交互与数量。官方设计使用多模态模型、检测与跟踪评价，而不是单一视觉相似度。
- 可借：把“谁穿什么”“谁做了什么”“物品是否变成正确状态”“数量对不对”分别登记。保持一致并不等于拒绝剧情要求的变化。
- 关键边界：原任务是文本到视频的组合能力，不能直接宣布它已经覆盖漫画阅读、跨调用身份、远距离剧情记忆、字幕配音或作者风格。本项目对照中的这些要求需要独立定义和证据。
- 失败分母边界：固定README第74—75行明确说明未生成的样例会跳过并排除均分。若借其评价方法，本项目仍必须另报生成失败、完成率、未评估数与全部成本；不能把失败排除后得到的均分说成完整流程成功率。这是对本项目评价的适配要求，不是在指责原基准错误。
- 资源边界：官方运行涉及LLaVA、GroundingSAM、Depth Anything、跟踪模型和CUDA相关环境。没有验证CPU与8GB能跑全套，也不要求首轮安装全套。优先借问题分类，用少量人工/已选API核对；选择自动指标时单独记录其依赖与费用。
- 状态：**PRIMARY_READ / OFFICIAL_README_VERIFIED / METRICS_NOT_RUN / ADAPTATION_REQUIRED**。

## 3. 计划中应区分的证据标签

| 标签 | 允许表达 | 不允许替代 |
|---|---|---|
| 用户已确定要求 | CPU 优先、API 主线、小规模、弹性时长等 | 论文结论或已经测得的性能 |
| 固定代码已确认 | 某路径与参数确实如此 | 已经在本组设备跑通 |
| 作者报告 | 某方法在作者设置下有结果 | 我们同样能得到这些结果 |
| 本项目设计建议 | 候选实验、假设、分工、预算规则 | 已经证明有效或原创 |
| 未确认 | 未定位权重、未验证硬件、接口/模型效果未知 | 用自信措辞补齐空白 |

## 4. 对主计划的审核建议

1. 先完成完整一致性的单次与多次诊断，再按实际问题选择研究。长期记忆仍是重点候选，保留“固定参考已经足够”“动态更新引入错误”“失败来自分镜而非记忆”的竞争解释。
2. 全局选片需固定候选池和评分信息；只对所定义的单段+相邻目标求优，不保证所有长程事实。
3. 条件生成后段依赖具体前段时，候选组合必须保留来源依赖；不能随意交叉配对。
4. 文字状态是否有用、视觉参考是否有用、筛选是否有用、确认写入是否有用，应分开实验。
5. 论文与方法来源不代替实验结果；所有视频效果实验当前为 NOT_RUN。
6. 多代理研究与审核可以采用角色分离，但不应把“代理一致赞成”当作事实证据或实验通过。
7. 上游 170 MB 内容含网站媒体与多套评测依赖，不适合为了计划发布全部复制；固定版本来源与轻量获取入口更清楚。

## 5. v1历史核验摘要与v2增量

- GitHub 成功读取：M2 递归树、README、元数据、视频主路径；VideoMemory 主图/提示规则；GroundShot README；AARD 完整树；LongLive 评测文档。
- GitHub 明确 404：M2 根 LICENSE；树与 metadata 同时支持“未发现主仓库许可证”，并非把一次 404 当成唯一依据。
- 网页成功读取：M2、SKALD、GroundShot、VideoMemory、CANVAS、A²RD、StateStream、GIVER、AniMaker 论文页面；StateStream 商业接口限制定位。新增 GIVER 与 AniMaker 仅核方法与适用边界，未将其完整代码或效果标为已复现。
- 没有新模型性能结果；没有下载模型；没有进行代码运行复现；没有付费请求；来源核验阶段没有远端修改，后续计划入库不属于模型实验。

v2增量：重新核对固定M2视频路径的完整候选/逐格候选与选择次序、批处理及不同时长设置；读取VBench与T2V-CompBench论文和固定官方README。主编另外独立回读这两份README，确认自定义指标入口、失败样例分母与运行依赖的边界。既有11项的“未执行/未复现”状态保持不变。
