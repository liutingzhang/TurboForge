// source_refs：网站源码相对仓库根目录标注 worktrees/sites-planner/web-planner/；
// docs/ 与 src/turboforge/ 指本地项目根目录，不是网站目录。
const entriesJson: HelpEntry[] = [
  { id: 'browser-start', title: '第一次使用：上传、产出方式、越狱、产出', topic: 'start', aliases: ['流程', '开始', '转换'],
    body: '四步：选择模型（完整 GGUF 或 HF config.json）→ 产出方式（按结构+显卡推荐默认，用户改选只改变实际产出，推荐标记与选项顺序仍由路由决定）→ 越狱与确认 → 生成产出。符合条件的 Qwen3.5 dense 0.8B Q8_0 GGUF 可在第四步用浏览器 CPU 直出真实 NInfer v3 .ninfer；Strata 路线输出 GGUF。其他 NInfer/HF 配方可下载本地转换包（配置、计划、Windows/Linux 一键脚本），在本机运行后得到真实模型。Basalt 走官方准备流程。MTP/DFlash2、视觉、ngram/Engram 等配套来源可在第二步选择。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/App.tsx'] },
  { id: 'gguf-input', title: '支持哪些输入？GGUF 与 HF config.json 有什么区别？', topic: 'input', aliases: ['GGUF', '上传', 'config', 'config.json', '分片', '输入'],
    body: '支持两类输入，能力不同：\n1. 完整 GGUF（含真实权重，可多选分片）：单文件且编码受支持时可浏览器 CPU 直接转换并下载 GGUF；已验证的 Qwen3.5 dense 0.8B Q8_0 可在本地构建计划第四步直出真实 .ninfer。多分片只用首片识别架构，浏览器不拼接权重，转换包会列出全部分片。Qwen3.8 Flash-Next、Gemma 4、Flint、DeepSeek 等 GGUF 能识别架构并匹配对应本地配方；MTP、视觉、ngram/Engram 等配套文件在第二步补充。\n2. HF config.json / safetensors index（只有元数据）：用于识别架构并规划本地构建。下载本地转换包后在本机运行；config.json 不能代替权重。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/App.tsx', 'worktrees/sites-planner/web-planner/src/engine/inspect.ts'] },
  { id: 'quantization-choice', title: 'Q4_0、Q5_0、Q8_0 如何选择？', topic: 'quantization', aliases: ['4bit', '5bit', '8bit', '量化', '位宽'],
    body: 'Q4_0 优先减小主权重，Q5_0 折中，Q8_0 保留更多精度。嵌入、输出头、一维参数和已有推测头保留原字节。全模型平均位宽包含尺度、保留张量与元数据，不等于主权重的 4/5/8 bit。转换后质量需要独立评估。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/engine/ggufConversion.ts', 'worktrees/sites-planner/web-planner/src/engine/ggufCodec.ts'] },
  { id: 'requantization-loss', title: '已经量化的 GGUF 能否再次量化？自动目标会改编码吗？', topic: 'quality', aliases: ['重复量化', '变笨', '精度', '质量', '恢复', '自动目标', '保持编码'],
    body: '来源已是单一 Q4_0/Q5_0/Q8_0 时，自动目标保持原编码：不做无谓的二次量化，也不出现损失确认。只有手动改成不同目标编码，或来源是混合/其他编码时，才需要明确勾选二次量化损失确认。把 Q4 转成 Q8 不能恢复原始 BF16 精度；更大的文件不代表更好的模型。推荐编码不承诺量化不损失能力。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/App.tsx', 'worktrees/sites-planner/web-planner/src/engine/ggufConversion.ts'] },
  { id: 'browser-resources', title: '不需要 GPU，为什么仍会慢或空间不足？', topic: 'resources', aliases: ['CPU', '内存', '磁盘', '速度', '浏览器', 'OOM'],
    body: '转换使用访客设备的 CPU；Sites 托管界面和 AI，而非运行 Python/PyTorch。权重分块处理，输出暂存在浏览器的私有磁盘中，需有足够浏览器配额和系统磁盘。建议新版 Chrome/Edge；不支持临时磁盘时仅允许 256 MiB 以下输出。耗时由文件大小和设备决定，不虚构速度。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/engine/conversion.worker.ts'] },
  { id: 'components-preserved', title: 'MTP / DFlash2 会保留吗？会自动训练头吗？', topic: 'speculation', aliases: ['MTP', 'DFlash2', '没有头', '自动训练', '加速', 'components', '投机解码'],
    body: '不会训练。检测到 MTP/DFlash2 时：浏览器转换按来源字节保留；本地构建计划中可在第二步选择自动启用、MTP、DFlash2 或关闭，已检测组件写入 --components 并由服务参数使用。未检测到的头不可选；HF 原生 AWQ/GPTQ 路线明确关闭推测解码（头仍随归档保留）。检测名称不等于证明完整兼容，保留也不代表运行时一定支持或一定加速；本站不启动推理来验证。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/engine/ggufConversion.ts', 'worktrees/sites-planner/web-planner/src/engine/planner.ts'] },
  { id: 'unsupported-routes', title: '为什么没有 Bonsai、NVFP4、AWQ/GPTQ 的浏览器转换？', topic: 'calibration', aliases: ['Bonsai', '三值', 'NVFP4', 'AWQ', 'GPTQ'],
    body: '这些路线依赖不同输入、校准算法或 CUDA 执行环境，浏览器只做 GGML 块量化（Q4_0/Q5_0/Q8_0）。上传 HF config.json 走本地构建计划时，已验证配方注册表包含 Bonsai 2 三值导入、NVFP4 导入、HF 原生 AWQ/GPTQ（GPTQModel）等路线，由本地 TurboForge 执行。越狱（heretic/abliteration）已恢复为本地构建规划选项，见越狱条目。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/App.tsx', 'worktrees/sites-planner/web-planner/src/engine/recipes.ts'] },
  { id: 'hf-awq-gptq', title: 'HF 原生 AWQ/GPTQ 路线：选项、门禁与产物', topic: 'quantization', aliases: ['AWQ', 'GPTQ', 'GPTQModel', 'hf_awq_4', 'hf_gptq', 'packed', '原生导入', '校准'],
    body: '1. 上传 HF config.json 后，量化配方可选 hf_awq_4（AWQ 4-bit GEMM）、hf_gptq_2/3/4/8（GPTQ 2/3/4/8 bit）与 hf_packed_import（已有 AWQ/GPTQ 原生保留导入）。产物是 HF 原生检查点，不是 .ninfer，由独立 GPTQModel 7.10.0 引擎服务。\n2. 架构门禁：Llama、Mistral、Qwen2、Qwen3、Qwen3.5（含多模态），hidden_size 必须被 32 整除；需要原始 BF16/FP16/FP32 权重与 CUDA。Qwen3.5 的 AWQ 新量化未通过本机质量验收已停用，请改选 GPTQ 或 NInfer 配方；已有 AWQ 仅校验后原生导入。\n3. 选项：分组 32/64/128（默认 128）、后端 torch/auto、校准样本 1–4096（默认 128）、序列长度 32–4096（默认 512，不超过模型上下文上限）；未提供校准文本时本地自动下载 WikiText-2，校准与质量评测语料不能相同。\n4. 已有 packed 权重只校验布局（AWQ 4-bit GEMM；GPTQ 2/3/4/8 gptq/gptq_v2；group -1/32/64/128；拒绝混合位宽/激活量化/adapter），不再次量化、不能越狱。\n5. 此路线不执行 MTP/DFlash2：检测到时网页已明确关闭推测解码（头随归档保留），不静默降级；需要 MTP 加速请改选 NInfer 配方。本地服务单请求并发；必须做 GPU 加载与生成验证。首次运行自动准备独立 CUDA 13 PyTorch 环境（NVIDIA 驱动 580+），不影响 NInfer 原有 CUDA 12 环境。新路线尚未做本机大模型实测。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/engine/recipes.ts', 'worktrees/sites-planner/web-planner/src/engine/planner.ts', 'src/turboforge/backends/hf_quantization.py'] },
  { id: 'smart-routing', title: '产出方式怎么选？结构与显卡声明有什么用？', topic: 'quantization', aliases: ['路由', '产出方式', 'dense', 'moe', '显卡', '50系', '40系', 'ninfer', 'basalt', 'strata', '自选'],
    body: '1. 路由按结构+显卡给默认推荐：Dense 优先 NInfer（没有本地 NInfer 配方且浏览器可转换时默认 GGUF）；MoE+RTX50→Basalt 官方流程；其余 MoE→Strata GGUF。推荐徽标与选项顺序始终由路由决定，不随用户改选移动；用户改选只改变下游量化、MTP 与最终产出。Basalt 的具体模型仍需核对官方发布列表，未确认架构会明确提示。\n2. Qwen、Gemma 4、Flint、DeepSeek 等已验证架构会匹配各自配方；必需或可选配套来源（MTP、视觉、ngram、Engram、DSpark 等）在第二步选择。\n3. 浏览器只能直接产出已验证的 .ninfer 或 GGUF；其他配方下载本地转换包，在本机运行一键脚本得到真实模型。Basalt 量化与格式走官方流程，不伪造。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/engine/routing.ts', 'worktrees/sites-planner/web-planner/src/components/RoutingPanel.tsx'] },
  { id: 'jailbreak-planning', title: '越狱（heretic / abliteration）怎么用？', topic: 'jailbreak', aliases: ['越狱', 'heretic', 'abliteration', '拒绝方向', '解除限制', 'jailbreak'],
    body: '1. 越狱在第三步「越狱与确认」选择，只对本地构建计划生效；浏览器 GGUF 转换与 Basalt 指导不执行权重编辑。\n2. 编辑作用于高精度权重：原始 BF16/FP16/FP32 HF 检查点最直接。量化 GGUF 来源不再被拒绝：独立导入路线先解码到高精度再编辑再重编码（二次有损），逐字节导入路线的编辑到不了导入张量——两者都以警告诊断与备选明确告知，计划与模型文件照常产出下载，是否真正越狱以本地验收为准。\n3. heretic 在本地独立控制台窗口运行，结束选择保存权重到 intermediate/heretic 后自动继续量化；abliteration 做拒绝方向正交化，可提供预计算 .npy/.pt 方向向量（长度=hidden_size），留空则本地 transformers 校准（CPU FP32，需额外内存）。\n4. HF 原生 AWQ/GPTQ 路线只支持 abliteration，不支持 heretic（交互保存不适用）；已有 packed AWQ/GPTQ 权重不能越狱（警告告知）。\n5. MTP/DFlash2 检测到时随配方保留（--components text,mtp 等），不训练新头；HF 路线不执行头，推测解码明确关闭。网页只规划，不修改任何权重。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/components/JailbreakPanel.tsx', 'worktrees/sites-planner/web-planner/src/engine/planner.ts'] },
  { id: 'local-build', title: '.ninfer 本地构建：下载配置后怎么执行？', topic: 'start', aliases: ['run-config', '本地构建', '配置', 'ninfer', '计划', 'torch'],
    body: '1. 规划模式可下载本地转换包：turboforge-config.json、plan.md、run-turboforge.bat 与 run-turboforge.sh。把配置中的 <…> 占位符替换为本机真实路径后，Windows 双击 bat，Linux/macOS 运行 sh；也可手动执行 turboforge run-config turboforge-config.json。\n2. NInfer 路线产物为 .ninfer；HF 原生 AWQ/GPTQ 路线产物为 HF 检查点。Qwen、Gemma 4、Flint、DeepSeek 等使用各自已验证配方，缺少配套来源时计划会明确列出。\n3. 已验证的 Qwen3.5 0.8B Q8_0 GGUF 可在第四步直接生成真实 .ninfer，无需先跑本地配置；该直出不执行越狱。\n4. 风险诊断以警告列出并给备选，不阻断下载；MTP/DFlash2 在第二步显式选择自动/MTP/DFlash2/关闭。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/engine/planOutput.ts', 'worktrees/sites-planner/web-planner/src/engine/planner.ts'] },
  { id: 'plan-status', title: '“被阻止 / 无可用配方 / 警告”分别是什么意思？', topic: 'start', aliases: ['被阻止', '无可用配方', '阻止', '警告', '不能下载', '挡住了', 'blocked', '为什么不能产出'],
    body: '1. 风险诊断（来源精度、越狱编辑可达性、缺少来源文件、浏览器未探测显存）只以警告和备选列出，不阻断计划与配置下载。本地计划通常只下载配置与计划；符合条件的 Qwen3.5 0.8B Q8_0 GGUF 可在第四步直出真实 .ninfer。GGUF 量化直出只在浏览器转换模式。\n2. 只有没有已验证配方或手动目标不兼容时显示“无可用配方”。\n3. 越狱步骤“已规划”只表示写入配置、由本地 CLI 执行；浏览器 .ninfer 直出不执行越狱。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/engine/planner.ts', 'worktrees/sites-planner/web-planner/src/components/PlanPreview.tsx'] },
  { id: 'ninfer-difference', title: '下载的是 GGUF、配置，还是 .ninfer / .basalt？', topic: 'start', aliases: ['ninfer', '输出', '格式', '配置包', 'basalt'],
    body: '浏览器转换模式输出真实 .gguf，可直接下载运行。已验证的 Qwen3.5 dense 0.8B Q8_0 GGUF 还可在本地构建计划第四步直出真实 NInfer v3 .ninfer。其他本地构建计划只输出 turboforge-config.json + plan.md，在本机运行后得到 .ninfer（NInfer）或 HF 原生 AWQ/GPTQ 检查点（GPTQModel）。Basalt 指导输出选型报告，.basalt 走官方流程。这些产物不能靠改扩展名互换，本站不作 GPU 推理兼容性承诺。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/components/DownloadPanel.tsx', 'worktrees/sites-planner/web-planner/src/engine/planOutput.ts', 'worktrees/sites-planner/web-planner/src/engine/routing.ts'] },
  { id: 'conversion-errors', title: '不支持、截断、数值异常时怎么办？', topic: 'errors', aliases: ['错误', '失败', '截断', 'NaN', '格式', '不支持'],
    body: '检查文件是否完整、是否为单文件 GGUF，以及来源编码是否在当前转换器支持范围。张量越界、重复元数据、未知编码或非有限值会被拒绝，不提供部分输出。请重新获取可靠来源的模型，不要只修改头部或文件名绕过验证。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/engine/ggufConversion.ts'] },
  { id: 'download-cleanup', title: '转换完成后如何下载和释放空间？', topic: 'maintenance', aliases: ['下载', '清空', '取消', '临时文件'],
    body: '完成后点击下载模型，等浏览器下载完成再点清空。取消转换不提供不完整文件，并清理本次临时输出。异常关闭时重新打开原标签页可清理记录中的临时文件。输出不在 Sites 服务器保存，原始模型始终不变。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/App.tsx', 'worktrees/sites-planner/web-planner/src/engine/conversion.worker.ts'] },
  { id: 'ai-privacy', title: 'AI 会看到我的模型或密钥吗？', topic: 'connection', aliases: ['密钥', '安全', '隐私', 'API', 'AI'],
    body: '模型权重不发送给 AI。主动提交的问题、勾选的状态摘要、确认选区，以及预览中列出的相关离线知识会经过本站 Function 发给 AI 提供方；请勿提交私密内容。页面做常见密钥与路径脱敏，但不保证识别所有敏感信息。API 密钥只能由站长在 Sites Settings 的服务端 Secret 配置，不能填写在聊天框。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/components/AssistantDrawer.tsx', 'worktrees/sites-planner/web-planner/function/index.ts'] },
  { id: 'ai-errors', title: 'AI 暂不可用或未配置怎么办？', topic: 'connection', aliases: ['llm_bad_response', '未配置', '超时', '429', 'AI失败'],
    body: '新站点需要独立配置服务端 AI Secret，原账号的配置不会自动迁移。未配置时离线帮助中心与模型转换仍可使用。上游限流、超时或未返回完整回答会明确提示，不显示内部错误；问题会保留以便稍后重试。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/function/index.ts', 'worktrees/sites-planner/web-planner/src/components/AssistantDrawer.tsx'] },
  { id: 'automatic-route', title: '自动目标编码选了什么？还需要确认吗？', topic: 'quantization', aliases: ['自动', '推荐', '目标', '目标编码'],
    body: '1. 浏览器转换模式的 GGUF 目标编码在第二步选定，第四步只展示结果。路由/推荐只决定自动默认与选项顺序，不覆盖手动选择：单一 Q4_0/Q5_0/Q8_0 来源自动保持原编码，其他含 Q2/Q3/Q4 选 Q4_0、否则选 Q5_0；可手动改选，最终严格按选择产出。本地构建计划不使用这个 GGUF 编码，而使用第二步选定的 NInfer/HF 配方。\n2. 开始前查看实际目标编码、保留张量与警告；需要精度时优先 Q8_0，需要更小文件时考虑 Q4_0，再用实际任务比较。\n3. 仅当来源已量化且目标编码不同时才须勾选二次量化损失确认。推荐不等于硬件适配或质量保证。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/App.tsx', 'worktrees/sites-planner/web-planner/src/engine/ggufConversion.ts'] },
  { id: 'conversion-noop', title: 'no-op / 没有可转换张量是什么意思？', topic: 'quantization', aliases: ['no-op', 'noop', '不变', '跳过', '没有变化'],
    body: '1. 检查源编码与目标编码是否相同，并查看哪些张量按规则保留；没有实际编码变化不等于转换失败。\n2. 不要为了看到体积变化而反复量化或修改保留张量。若当前文件已满足需要，保留原文件即可。\n3. 如需更小模型，选择支持的较低位宽并确认损失；如需恢复精度，应重新获取高精度来源，不能靠升位宽恢复。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/engine/ggufConversion.ts'] },
  { id: 'progress-cancel-space', title: '进度很慢、取消或磁盘配额不足如何处理？', topic: 'resources', aliases: ['进度', '卡住', '取消', '空间', '配额', 'quota'],
    body: '1. 进度是转换工作状态，不是推理速度或质量评分；大张量处理可能耗时，先查看阶段与错误提示，不据此推算固定剩余时间。\n2. 保持标签页打开，避免设备休眠；关闭其他高负载任务。需要停止时用取消，不下载未完成输出。\n3. 空间不足时先保存已完成下载，再清空临时输出并释放系统磁盘；浏览器配额与系统可用空间并不相同，不承诺固定倍数空间一定够用。\n4. 换新版 Chrome/Edge 或较小的完整 GGUF 重试。临时磁盘不可用时仅允许 256 MiB 以下输出；不要把模型手动截断成小文件。', evidence_level: 'runtime_rules', source_refs: ['worktrees/sites-planner/web-planner/src/engine/conversion.worker.ts', 'worktrees/sites-planner/web-planner/src/App.tsx'] },
  { id: 'serving-overview', title: '下载 GGUF 后，用什么框架运行和部署？', topic: 'serving', aliases: ['运行', '框架', '部署', '推理', '下载后', '启动'],
    body: '1. 本站可直接下载的模型文件是浏览器直出的 GGUF Q4_0/Q5_0/Q8_0；本地构建计划另产出 turboforge-config.json + plan.md，在本地运行后得到 .ninfer 或 HF 原生 AWQ/GPTQ 检查点。本站不在浏览器或 Sites 上运行模型，下载完成后在自己的电脑或服务器安装对应推理框架。\n2. GGUF 优先从 llama.cpp 的 CLI 小样本测试开始，再启动 API 服务；必须同时支持模型架构、GGUF 编码和所选硬件后端。\n3. Ollama 是待验证备选；Strata 仅适用于其明确支持的特定 MoE。.ninfer 用 ninfer-fusion-kvmem，HF AWQ/GPTQ 检查点用 GPTQModel，.basalt 走 Basalt 官方流程。\n4. 本地文档的成功记录不等于本次实测，也不代表所有网站输出均兼容；以下模板需要在自己的环境验收。', links: [{ label: 'llama.cpp 官方项目', url: 'https://github.com/ggml-org/llama.cpp' }, { label: 'Ollama 官方项目', url: 'https://github.com/ollama/ollama' }], evidence_level: 'documented_guidance_not_tested_this_session', source_refs: ['docs/NINFER_CUDA_BUILD_AND_CONVERT.md:140-146', 'src/turboforge/precheck.py:50-166'] },
  { id: 'llamacpp-cli', title: 'llama.cpp 安装与 CLI：先验证模型能生成', topic: 'serving', aliases: ['llama.cpp', 'llama-cli', '安装', 'CPU', 'CUDA', 'Qwen3.5'],
    body: '1. 打开官方项目，按系统和硬件选择可信发布包或按官方说明编译。CPU 与 CUDA 后端不同；使用 GPU 前检查驱动与发布包要求，将完整运行库与可执行文件一起解压。\n2. 在可执行文件目录打开 Windows 命令提示符，把 model.gguf 换成下载文件的实际路径，含空格路径保留双引号。本地文档记录 Qwen3.5-0.8B Q8_0 使用：\nllama-cli.exe -m "model.gguf" -ngl 99 -p "Hello" -n 64\n3. 这是项目文档中的本机验证记录，不是本次执行结果，也不保证其他架构可用。无 GPU 或显存不足时先将 -ngl 99 改为 -ngl 0，用 CPU 排查；内存仍须容纳模型与运行开销。\n4. 先试短提示和小上下文，按当前版本 --help 调整，再逐步增加负载。PowerShell 当前目录程序需加 .\\ 前缀；Linux/macOS 使用对应无 .exe 的程序名。', links: [{ label: 'llama.cpp 安装、构建与发布入口', url: 'https://github.com/ggml-org/llama.cpp' }], evidence_level: 'local_documented_validation_not_tested_this_session', source_refs: ['docs/NINFER_CUDA_BUILD_AND_CONVERT.md:140-146', 'https://github.com/ggml-org/llama.cpp'] },
  { id: 'llamacpp-api', title: 'llama.cpp API 服务：本机启动模板', topic: 'serving', aliases: ['llama-server', 'API', '服务', '8080', 'localhost'],
    body: '1. 先完成 CLI 加载和生成验证，再在同一可信安装目录使用以下 Windows 命令提示符模板（本次未实测）：\nllama-server.exe -m "model.gguf" --host 127.0.0.1 --port 8080\n2. 等待日志显示模型加载完成，再用本机客户端连接 http://127.0.0.1:8080；API 路径、聊天模板与请求字段以所装版本官方说明为准。\n3. CPU 排查可追加 -ngl 0；先使用小上下文和单请求，再根据内存/显存调参。GGUF 的上下文由模型与运行时决定，不能套用 NInfer 的 1024 限制。\n4. 端口占用时更换端口并同步修改客户端。模型加载失败先查架构支持和运行库，不要盲目开放网络端口。PowerShell 中当前目录程序需加 .\\ 前缀。', links: [{ label: 'llama.cpp 服务与 API 官方说明入口', url: 'https://github.com/ggml-org/llama.cpp' }], evidence_level: 'deployment_template_not_tested_this_session', source_refs: ['https://github.com/ggml-org/llama.cpp', 'docs/NINFER_CUDA_BUILD_AND_CONVERT.md:140-146'] },
  { id: 'ollama-import', title: 'Ollama 导入 GGUF：未验证的备选方案', topic: 'serving', aliases: ['Ollama', 'Modelfile', '导入', 'local-model'],
    body: '1. 按 Ollama 官方说明安装并启动服务；先确认当前版本支持模型架构和编码。本站输出并非全部可导入，本次未验证此流程。\n2. 在 model.gguf 所在目录创建名为 Modelfile 的文本文件，最小内容为：\nFROM ./model.gguf\n3. 在该目录执行：\nollama create local-model -f Modelfile\nollama run local-model\n4. 若导入失败，保留错误信息检查支持列表；能导入但回复异常时检查聊天模板与模型要求。不要通过改后缀规避格式检查，可先回到 llama.cpp 做基础加载测试。', links: [{ label: 'Ollama 安装与 GGUF 导入说明入口', url: 'https://github.com/ollama/ollama' }], evidence_level: 'deployment_template_not_tested_this_session', source_refs: ['https://github.com/ollama/ollama'] },
  { id: 'strata-moe', title: 'Strata：仅特定 GGUF MoE，不是通用导入器', topic: 'serving', aliases: ['Strata', 'MoE', 'CUDA13', '580', 'plan'],
    body: '1. Strata 面向其支持的特定 GGUF MoE，不能保证任意本站输出可直接导入。先核对官方模型族、档位、文件布局与硬件要求。\n2. 本地文档记载版本 0.2.13 的 CUDA 13 路线要求驱动 580+；这是文档记录，不是对最新版或所有后端的统一要求，本次未实测。\n3. 仅对已支持的模型按官方流程安装与准备文件后，可参考规划模板（尖括号必须替换，不能原样执行）：\nstrata launch --family <族> --model <档位> --plan\n4. 先审阅规划结果；此命令不是把任意本地 GGUF 路径传入的通用部署命令。遇到不支持的模型，应换支持它的引擎。', links: [{ label: 'Strata 官方项目与兼容要求', url: 'https://github.com/Niko1221/Strata' }], evidence_level: 'local_documentation_and_unverified_template', source_refs: ['src/turboforge/precheck.py:50-166', 'docs/AI_ASSISTANT_KNOWLEDGE.md:226-229', 'https://github.com/Niko1221/Strata'] },
  { id: 'serving-other-formats', title: 'Basalt / Fusion 与本站 GGUF 有什么区别？', topic: 'serving', aliases: ['Basalt', 'Fusion', 'ninfer-fusion-kvmem', '.basalt', '.ninfer', 'compute12.0'],
    body: '1. Basalt 面向特定 compute capability 12.0 硬件上的特定 MoE，使用官方原生 NVFP4 与 .basalt v2（自包含权重、分词器、MTP、视觉投影），不接受本站 GGUF。必须另走其官方支持的权重准备流程；本站只提供选型报告与指导，不生成 .basalt。\n2. 仅已准备好 Basalt 格式、配置和兼容硬件时，参考未在本次验证的模板；尖括号为待替换占位符：\nbasalt serve --config <json> --max-context <值>\n3. Fusion（ninfer-fusion-kvmem）的 Dense 路线使用 .ninfer 而不是 GGUF；已验证的 Qwen3.5 0.8B Q8_0 可由浏览器直出 .ninfer，其他来源由本地构建计划产出。\n4. 三种格式不能靠改文件扩展名互换。网页本身不直接产出 .basalt；下载后的文件需要由对应引擎加载，本站不作推理兼容性承诺。', links: [{ label: 'Basalt 官方项目', url: 'https://github.com/jesdga95/basalt' }, { label: 'Fusion 官方项目', url: 'https://github.com/1314521gjy/ninfer-fusion-kvmem' }], evidence_level: 'local_documentation_and_unverified_template', source_refs: ['src/turboforge/precheck.py:50-166', 'docs/AI_ASSISTANT_KNOWLEDGE.md:226-229', 'https://github.com/jesdga95/basalt', 'https://github.com/1314521gjy/ninfer-fusion-kvmem'] },
  { id: 'serving-api-security', title: 'API 部署安全：不要直接暴露本机模型服务', topic: 'serving', aliases: ['安全', '公网', '鉴权', '密钥', '127.0.0.1', '0.0.0.0', 'HTTPS'],
    body: '1. 首次部署只绑定 127.0.0.1，确认仅本机可访问；不要为了连接失败就改成 0.0.0.0 或关闭防火墙。\n2. 确需远程访问时，优先使用受控私网/VPN；公网服务应先配置 TLS、鉴权、访问控制、速率与并发限制，再按需开放端口。\n3. API 密钥保存在服务端或受控客户端，不写入前端源码、不放到聊天问题或截图中。模型服务地址不是本站 AI Secret 的替代品，本站也不会自动替你部署。\n4. 检查请求日志是否记录敏感提示，设置保留期限。访问第三方推理服务前确认其隐私政策；本地转换不上传权重不等于之后调用远程 API 也不上传提示。', links: [{ label: 'llama.cpp 服务配置入口', url: 'https://github.com/ggml-org/llama.cpp' }], evidence_level: 'deployment_guidance_not_tested_this_session', source_refs: ['https://github.com/ggml-org/llama.cpp', 'worktrees/sites-planner/web-planner/function/index.ts'] },
  { id: 'serving-quality-check', title: '下载后验收：加载失败、乱码、质量下降怎么查？', topic: 'serving', aliases: ['验收', '排错', '乱码', '质量', '显存', 'OOM', '上下文', '兼容'],
    body: '1. 保存原始模型与转换目标记录；用同一引擎版本、聊天模板、采样设置和固定题集对比原文件与输出文件。能下载或加载不代表回答质量合格。\n2. 无法加载：检查下载是否完整、模型架构与量化编码是否受支持、运行库与 GPU 驱动是否匹配。保留错误原文与版本号，分享日志前去除密钥和私有路径。\n3. 内存/显存不足：先减少上下文与并发，降低 GPU 卸载层数，必要时用 -ngl 0 做 CPU 测试；CPU 仍需要足够内存，权重体积不是运行总占用。\n4. 乱码、答非所问：先用原文件测试，核对聊天模板和 tokenizer，再评估量化误差。多模态等功能还可能需要引擎要求的额外组件，单个 GGUF 不保证完整功能。\n5. 质量下降时回到高精度来源，尝试 Q8_0 或 Q5_0 后重新评估；Q4 升 Q8 无法恢复丢失信息。本站不实测推理，也不承诺 MTP/DFlash2 一定有效或加速。', links: [{ label: 'llama.cpp 兼容性与问题排查入口', url: 'https://github.com/ggml-org/llama.cpp' }], evidence_level: 'validation_guidance_not_tested_this_session', source_refs: ['worktrees/sites-planner/web-planner/src/engine/ggufConversion.ts', 'docs/NINFER_CUDA_BUILD_AND_CONVERT.md:140-146', 'https://github.com/ggml-org/llama.cpp'] },
];

export interface HelpEntry {
  id: string; title: string; body: string; topic: string; aliases: string[];
  evidence_level: string; source_refs: string[]; source_sha256?: Record<string, string>;
  links?: { label: string; url: string }[];
}

// Deterministic Chinese/English help index, ported from the backend retrieval
// (same normalization, bigram terms and IDF scoring). Fully offline.
const STOP_TERMS = new Set(['什么', '怎么', '如何', '为什么', '为什', '么模', '可以', '是否', '是不', '不是', '需要', '能用', '还能', '用吗', '了吗', '时候', '一下', '样吗', '么样', '只有', '有一', '动吗', '能启', '么办']);

function normalize(text: string): string {
  text = text.toLowerCase();
  text = text.replace(/(\d+)\s*[-_]?\s*(?:bits?|位)/g, '$1bit');
  text = text.replace(/提速|提升/g, '加速');
  for (const value of ['变笨', '变傻', '胡言乱语', '答非所问', '能力下降']) text = text.split(value).join('质量 损失');
  return text;
}

function terms(text: string): Set<string> {
  text = normalize(text);
  const words = new Set<string>(text.match(/[a-z0-9_][a-z0-9_.-]*/g) ?? []);
  for (const run of text.match(/[一-鿿]+/g) ?? [])
    for (let i = 0; i < run.length - 1; i++) words.add(run.slice(i, i + 2));
  for (const stop of STOP_TERMS) words.delete(stop);
  return words;
}

const ENTRIES = entriesJson;
const BY_ID = new Map(ENTRIES.map(e => [e.id, e]));
const INDEX = new Map(ENTRIES.map(e => [e.id, [terms(e.title + ' ' + e.aliases.join(' ')), terms(e.body)] as const]));
const FREQUENCIES = new Map<string, number>();
for (const [title, body] of INDEX.values())
  for (const t of new Set([...title, ...body])) FREQUENCIES.set(t, (FREQUENCIES.get(t) ?? 0) + 1);

export function searchHelp(query: string, topic = '', limit = query.trim() ? 20 : ENTRIES.length, context = ''): HelpEntry[] {
  if (!query.trim()) return ENTRIES.filter(e => !topic || e.topic === topic).slice(0, limit);
  const queryTerms = terms(query);
  const contextTerms = terms(context);
  const ranked: Array<{ score: number; id: string; entry: HelpEntry }> = [];
  for (const entry of ENTRIES) {
    if (topic && entry.topic !== topic) continue;
    const [title, body] = INDEX.get(entry.id)!;
    const exact = queryTerms.has(entry.id.toLowerCase());
    const matched = [...queryTerms].filter(t => title.has(t) || body.has(t));
    if (!matched.length) continue;
    // IDF prevents generic Chinese fragments from outranking MTP/AWQ etc.
    let score = 1000 * (exact ? 1 : 0);
    for (const t of matched)
      score += Math.log(1 + ENTRIES.length / (FREQUENCIES.get(t) ?? 1)) * (title.has(t) ? 3 : 1) * (/[a-z0-9]/.test(t) ? 4 : 1);
    if (score) {
      score += Math.min(2, [...contextTerms].filter(t => title.has(t) || body.has(t)).length);
      ranked.push({ score, id: entry.id, entry });
    }
  }
  ranked.sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : 1));
  if (!ranked.length || ranked[0].score < 3) return [];
  return ranked.filter(r => r.score >= Math.max(3, ranked[0].score * 0.25)).slice(0, limit).map(r => r.entry);
}

export function entryById(id: string): HelpEntry | null {
  return BY_ID.get(id) ?? searchHelp(id, '', 1)[0] ?? null;
}

export const KNOWLEDGE_COUNT = ENTRIES.length;
