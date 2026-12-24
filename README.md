# GreenWise · 植物养护智能体

## 快速开始

- **课程材料包（解压即演示）**：已含默认模型 `artifacts/experiments/M2_v31_final/`、ImageNet 权重、`data/网页亲验/` 8 张演示图、18 类 2,792 张可检索病例图与 release18 的 7 张 test 原图，**无需下载 PlantWild 数据**。
- **Git 仓库**：不含模型、权重与图片数据；需按第 4 节准备数据（或使用课程包）并安装 Python 依赖。

环境：Bun 1.4.3、Python 3.10（含 PyTorch / torchvision）。在项目根目录执行：

```powershell
# 1) 安装 Python 依赖（已装可跳过）
python -m pip install -r requirements.txt
# 2) 配置 API Key：前端「设置密钥」，或写入 .local/tongji.key / .local/zhipu-coding.key（见 6.2 节）；
#    若本机 omp 网关已启动，也可直接 .\start.cmd --demo（7383，免密钥）
# 3) 启动正式服务（7381）
.\start.cmd
```

浏览器打开 **http://127.0.0.1:7381/**（`--demo` 为 `http://127.0.0.1:7383/`），上传 `data/网页亲验/01-苹果.jpg` 即可演示：照片先质检，再调用本地 CNN 初筛、相似病例与知识检索。完整数据还原、训练与评估见后文。

GreenWise 是《智能数据分析》期末综合作业**技术路线二（深度学习 + 大模型与智能体）**项目：用户用自然语言或植物叶片照片提问，智能体先做照片质检，再调用本地 CNN 初筛、中文知识库检索、天气与历史天气、SQLite 植物档案、养护记录、相似病例与复查计划等工具，最后由大模型组织回答，并把工具调用写入可追溯日志。

当前默认模型为 **`artifacts/experiments/M2_v31_final`**：在 PlantWild v1 六种作物（苹果、菜豆、玉米、黄瓜、葡萄、番茄）自然环境叶片上训练的 **EfficientNet-B0**。模型内部输出 **26 类**，网页与 worker 通过根目录 `field-scope.json` 启用**范围门控**，只对外提供 **18 类**（6 种作物 × 3 类：健康 + 2 种病害）候选；模型全局最高类别不在 18 类内时返回 `out_of_scope`，智能体立即停止诊断，不把范围外类别包装成结果。模型输出始终是候选类别，不是确诊。旧的 38 类 PlantVillage 多作物模型（`artifacts/vision_multi/`）和 10 类番茄模型（`artifacts/vision/`）仅作为默认模型缺失时的回退与历史对照保留。

> 本地 CNN 是智能体的一个真实工具（`diagnose`），不是与聊天并列的展示页面；照片必须先经 `quality` 质检，合格后才允许 `diagnose`；无权重、产物不完整或范围外时会明确拒绝或停止，不会伪造诊断。

---

## 1. 项目简介与能力边界

- **入口**：浏览器聊天界面（`index.html` / `app.js`），支持文字、JPG/PNG/WebP 照片、模型与思考档位切换、可选作物筛选、植物档案侧栏、到期任务、工具卡片、确认卡片、停止生成、调用日志、报告与日历。
- **技术路线**：本地 PyTorch 视觉模型负责叶片初筛与 Grad-CAM 热力图（默认 EfficientNet-B0 六作物 26 类内部判断 / 18 类范围门控）；同济 DeepSeek-V4.1-Flash、智谱 GLM-5.4 Coding Plan，或本机 `omp auth-gateway`（默认 `@smol`）负责自然语言规划、工具选择与回答组织；中文知识库共 **52 条**，使用 BM25 + BGE-small-zh 向量混合检索，向量或模型缺失时自动回退本地概念/词法检索。
- **能力边界**：
  - 照片仅做**植物叶片**初筛，结果是候选类别而非确诊；置信度不代表病害严重程度；不提供农药剂量。
  - 网页默认只展示 18 类支持范围；模型内部 26 类用于守住范围判断，不对外暴露超出 18 类的候选。
  - 可选“作物”下拉框按作物缩小候选：不选时返回 18 类内分布与 top3；选作物时同时返回全局置信度与条件概率；若模型全局首选与所选作物冲突，会保留全局置信度并明确提示，不能把候选当确诊。
  - 范围外（`out_of_scope`）或质检不合格时，智能体停止诊断，不检索病害资料、不保存档案，也不臆测照片内容。

---

## 2. 系统架构与请求流程

```mermaid
flowchart LR
  U[浏览器<br/>index.html / app.js / app.css] -->|WebSocket /chat| S[server.js<br/>Bun · 127.0.0.1:7381]
  S --> A[agent.js<br/>系统提示 / 工具白名单 / Schema 校验<br/>照片门控 / 范围停止 / 确认 / 重试 / 上下文]
  A -->|OpenAI 兼容 SSE| L[同济 DeepSeek-V4.1-Flash<br/>智谱 GLM-5.4 Coding Plan<br/>或本机 omp auth-gateway]
  A --> V[vision.js → vision/worker.py<br/>M2_v31_final（26 类内部 / 18 类范围）<br/>校准 + Grad-CAM + 病例库 + OOD 参考库]
  A --> K[knowledge/search.js<br/>52 条中文资料 · BM25 + BGE-small-zh ONNX]
  A --> W[environment.js / weather.js<br/>uapis.cn 天气 + 固定风险规则]
  A --> M[memory.js<br/>SQLite 档案 / 记录 / 诊断 / 复查]
  A --> E[exports.js<br/>events.sqlite / 脱敏 / 报告 / ICS]
  S --> R[/logs · /report/:id · /calendar/:id · /images/:file/]
```

一次对话的流程：

1. 浏览器通过 WebSocket `/chat` 发送 `{text, image?, plantId, crop?}`；照片在前端压缩为最长边 900px、dataURL ≤ 950000 字符的 JPEG。
2. `server.js` 校验 Host/Origin、输入长度与图片格式，按 `provider:plantId:group` 隔离上下文，再调用 `agent.js`。
3. `agent.js` 拼接系统提示词、当前日期、当前植物档案摘要与最近对话，向模型发送**白名单工具**的 JSON Schema。
4. 模型返回 `tool_calls` 后，`agent.js` 做工具白名单、参数 Schema 校验与敏感输入过滤，再分发到视觉、知识、天气、档案或导出模块；结果写回对话继续下一轮，最多 8 轮。
5. 照片轮次先只暴露 `quality`；质检通过后才暴露 `diagnose`。`diagnose` 返回 `out_of_scope: true` 时立即停止，不再继续推荐病害或保存诊断。
6. 写入类工具（建档/改档/删档、记录、复查计划）执行前由系统弹出确认卡片；用户拒绝后不会重复写入。
7. 模型侧通过 SSE 流式返回文本，由 `server.js` 经浏览器 WebSocket `/chat` 转发；每次工具调用和整轮请求写入 `events.sqlite`，页面 `/logs` 可查看最近 200 条脱敏记录。

---

## 3. 目录结构

```text
GreenWise/
├─ README.md                 项目说明（本文件）
├─ requirements.txt          Python 依赖（Bun 无 npm 依赖）
├─ start.cmd                 Windows 启动脚本（设置项目内缓存并启动服务；--demo 为体验模式）
├─ field-scope.json          18 类范围清单（6 种作物 × 健康/2 种病害）
├─ server.js                 统一服务入口：静态页面、WebSocket、SQLite、报告/日历/日志路由
├─ agent.js                  系统提示词、12 工具白名单/Schema、照片门控、范围停止、确认、重试、安全过滤
├─ chat.js                   OpenAI 兼容 SSE 解析（跨事件 tool_calls、思考档位、错误分类）
├─ keys.js                   API Key 读写（.local/<provider>.key，原子写入）
├─ environment.js            天气/历史天气/环境风险工具
├─ weather.js                uapis.cn 天气接口封装与超时处理
├─ memory.js                 SQLite 档案/记录/诊断/复查计划与输入校验
├─ exports.js                脱敏、调用日志、HTML 报告、ICS 日历
├─ vision.js                 图片上传校验、模型目录选择/完整性校验、Python worker 串行队列
├─ index.html / app.css / app.js  前端界面与交互
├─ safety.test.js            安全/边界测试（bun:test）
├─ scope-agent.test.js       范围门控、范围外硬停、同作物检索与保存门控测试
├─ vision-v3.test.js         默认 M2_v31_final、18 类范围契约、manifest 校验与模型切换测试
├─ fetch_field.py            PlantWild v1 下载/校验/解压、六作物 26 类清洗划分；--v31 生成去重清单
├─ fetch_data.py             旧番茄基线数据下载与 PlantDoc 外部集（历史对照，可选）
├─ fetch_full.py             旧 PlantVillage 全量 38 类数据下载与划分（历史对照，可选）
├─ knowledge/
│  ├─ entries.js             52 条中文养护/病害知识条目（含公开来源 URL）
│  ├─ search.js              BM25 + BGE 混合检索与本地概念/字符 n-gram 回退
│  ├─ embed.py               ONNX Runtime CPU 向量编码（BGE-small-zh）
│  ├─ fetch-model.mjs        下载 BGE-small-zh ONNX 量化模型到 .cache
│  ├─ build.js               构建 artifacts/knowledge/doc-vectors.json 与 manifest.json
│  └─ test.js                知识库检索功能测试
├─ vision/
│  ├─ common.py              共享常量、图像预处理、校准、Grad-CAM、质量检查、manifest 校验
│  ├─ train.py               ResNet18 / EfficientNet-B0 训练、温控、校准、OOD、病例库、最终锁定评估
│  ├─ worker.py              常驻视觉 worker（stdin/stdout JSON：quality/diagnose/similar）
│  ├─ ood_lock.py            OOD 参考库锁定与最终评估核验
│  ├─ eval_m0.py             历史基线子集评估
│  └─ test_*.py              manifest、运行时、V3.1 数据、OOD 锁定与来源校验测试
├─ evaluation/
│  ├─ items.js               通用 25 条评估任务（T01–T20 + S01–S05）
│  ├─ release18-items.js     正式 20 条智能体评估任务（R01–R15 + S01–S05）
│  ├─ release18-eval.js      正式 20 条的验收规则（由 run.js 导入）
│  ├─ run.js                 真实 WebSocket 评估器与汇总/失败/人工抽检输出
│  ├─ release_vision.py      正式 18 类视觉服务评估（质检/范围/不确定拒识 + 三模式 + 协议复核）
│  ├─ negative.py            下载并校验 24 张 Wikimedia Commons 负例
│  ├─ rejection.py           正常测试抽样 + 负例拒识评估（含 --field-holdout）
│  ├─ field_negatives.py     从 PlantWild 官方 train 构造 150 张开发负例与 60 张留出负例
│  ├─ field_ood.py           冻结 1,040 张 OOD 参考库与阈值（写入 artifacts/experiments/M2_v31_ood）
│  ├─ field_modes.py         自动 / 正确指定作物 / 错误指定作物三模式事后对比
│  ├─ test_*.py              评估脚本单元测试
│  └─ fixtures/              healthy / blight / blur / other 四张测试样图
├─ delivery_tools/
│  ├─ restore_field.py       从本地 plantwild.zip 按清单还原 M2_v31_final 所需原图与 OOD 负例
│  ├─ report.py              旧版 Word 报告脚本（历史保留；新版报告直接交付 PDF/DOCX）
│  └─ package.py             白名单打包源码、清单、模型产物、演示/病例原图与 release18 结果
├─ data/                     数据与清单（gitignore；材料包仅收录演示图、18 类病例图与 7 张 test 图）
├─ artifacts/                模型产物、知识向量、上传/热力图（gitignore）
├─ .local/                   密钥、用户 SQLite、日志数据库（gitignore）
├─ .cache/                   模型/依赖缓存、训练日志、临时文件（gitignore）
├─ eval-output/              评估数据库与评估结果（gitignore；本轮统一输出到 release18/）
└─ delivery/                 报告与打包产物（gitignore）
```

- **默认模型目录** `artifacts/experiments/M2_v31_final/`：`best.pt`、`label_map.json`、`calibration.json`、`metrics.json`、`cases.json`、`case_library.npz`、`ood_reference.npz` 为 7 个必要发布文件，另含 `manifest.json`、`per_class_f1.csv`、`confusion_matrix*.png`、`training_curve.png`、`calibration_curve.png`、`test_predictions.csv`、`external_predictions.csv`。`manifest.json` 记录文件大小与 SHA-256，训练收尾最后写入；网页与 worker 加载前校验，默认目录存在但损坏时明确报不可用，不静默降级。
- **数据清单** `data/field_v31/`：`field_classes.json`（26 类）、`field_split.csv`（3,618 / 563 / 1,301）、`field_metadata.csv`、`field_excluded.csv`、`field_conflicts.csv`、`field_isolated.csv`、`field_external.csv`（44 张）、`field_source.json`；根目录 `data/field_classes.json`（26 类）与 `data/full_classes.json`（旧 38 类）供网页读取。原始图像在 `data/plantwild/images/`，材料包仅收录 18 类 2,792 张病例图与 release18 的 7 张 test 原图，其余不打包。
- **OOD 与负例清单**：`data/field_ood_dev/negatives.csv`（150 张，15 种其他作物）、`data/field_ood_holdout/negatives.csv`（60 张）、`data/negative/sources.csv`（24 张 Wikimedia 负例）。
- **历史对照产物**：`artifacts/vision/`（番茄 10 类 ResNet18）、`artifacts/vision_multi/`（PlantVillage 38 类 ResNet18）；默认模型缺失时按 `vision_multi` → `vision` 顺序回退，不启用 18 类范围门控。

---

## 4. 数据来源与许可

| 数据/资源 | 用途与规模 | 来源 | 许可与归属 |
| --- | --- | --- | --- |
| PlantWild v1 六作物主集（当前默认模型） | 6 种作物、26 类（20 病害 + 6 健康）；原 5,528 张保留 5,482 张，划分 train 3,618 / val 563 / test 1,301；24 对跨标签近重复隔离 46 张；排除 754 张（含 URL/指纹标签冲突与重复）；dHash≤5 分组，seed 42 | Hugging Face `uqtwei2/PlantWild`（v1，revision `main`；镜像 `hf-mirror.com/datasets/uqtwei2/PlantWild`）；zip SHA-256 `6fe6ca45914a453e9b4907f5c2b115fc8cb8481609bd9f8f93008dabf7aca9a3`，约 2.7 GB | **CC BY-NC-ND 4.0**（非商业、禁止演绎；仅用于课程学习。作业包按演示需要收录少量原图并保留来源署名，其余原图不随包分发，见第 11 节） |
| PlantWild 外部对照与 OOD 负例 | PlantDoc 番茄 8 类映射到 canonical 标签：原 53 张，隔离 9 张重合候选后保留 44 张（6 类：细菌性斑点病、早疫病、晚疫病、叶霉病、斑枯病、健康）；开发负例 150 张 + 留出负例 60 张（15 种其他作物，仅取 PlantWild 官方 train，与 V3/V3.1/PlantDoc/24 张普通负例去重） | 同上；`evaluation/field_negatives.py` 从本地 `.cache/plantwild.zip` 的官方 train 提取 | 同上；负例仅作评估，不进入训练 |
| 负例集（范围外/非目标） | 24 张：猫 6、狗 6、生活物品 6、非番茄植物 6；用于拒识评估 | Wikimedia Commons，逐图来源页与许可记录在 `evaluation/negative.py`、`.cache/negative/manifest.json`、`data/negative/sources.csv` | Wikimedia Commons 逐图许可：**CC0 / CC BY / CC BY-SA**（含 CC BY 3.0/4.0、CC BY-SA 2.0/2.5/3.0/4.0）；再分发须保留作者署名与许可链接 |
| PlantVillage 番茄主集（历史对照） | 10 类、18,160 张 256×256 RGB JPEG；train 12,707 / val 2,732 / test 2,721（按叶片组 70/15/15，seed 42，8,455 组，跨 split 泄漏组 0） | Hugging Face `geraldmc/plantvillage-full`（revision `f808f2706d3ce50ce14652d2b6863d3cc30cf9c4`）；上游 `spMohanty/PlantVillage-Dataset`（commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`）；Mohanty et al. (2016) | HF 重发布 **CC0-1.0**；上游 **CC-BY-SA-3.0**；再分发保留上游署名与相同方式共享 |
| PlantVillage 全量多作物集（历史对照） | 38 类、14 种作物、54,304 张；train 37,996 / val 8,166 / test 8,142；真实 leaf_id + MD5/dHash 分组，seed 42 | 同上 HF `geraldmc/plantvillage-full` | 同上：**CC0-1.0** / 上游 **CC-BY-SA-3.0** |
| PlantDoc 外部测试集 | 真实田间照片；番茄 8 个语义重合类 69 张（无 `target_spot` / `mites`）；V3.1 保留 44 张 | GitHub `pratikkayal/PlantDoc-Dataset`（test split）；Singh et al. (2020), CoDS-COMAD | **CC-BY-4.0** |
| 中文知识库 | **52 条**中文资料（番茄 10 类病害/养护、六作物 18 类范围病害与健康观察、绿萝/多肉/龟背竹、天气风险、农药安全、复查清单等），每条含公开来源 URL | `knowledge/entries.js` 逐条标注 `url` / `refs` | 公开资料整理，引用来源见条目 URL；使用时保留来源链接 |
| 语义检索模型 | BGE-small-zh-v1.5 ONNX 量化模型（512 维，CPU） | `knowledge/fetch-model.mjs` 从 `hf-mirror.com/Xenova/bge-small-zh-v1.5` 下载到 `.cache/bge-small-zh`（`BGE_MIRROR` 可覆盖） | 模型归属 BAAI；许可见模型页；未下载或向量缺失时自动回退本地检索 |
| 天气数据 | 实时/逐小时/逐日预报、最近 7 天历史天气 | `uapis.cn` 公开接口（`weather.js`、`environment.js`） | 第三方公开接口，可用性以服务方为准 |

**范围与类别说明**：`field-scope.json` 的 18 类为苹果（健康/锈病/黑星病）、菜豆（健康/晕疫病/锈病）、玉米（健康/大斑病/锈病）、黄瓜（健康/角斑病/白粉病）、葡萄（健康/黑腐病/霜霉病）、番茄（健康/早疫病/叶霉病）。内部 26 类另含苹果花叶病毒病、菜豆花叶病毒病、玉米灰斑病、黄瓜细菌性枯萎病、葡萄叶斑病、番茄细菌性斑点病、番茄晚疫病、番茄斑枯病 8 类，仅参与全局判断与范围门控，不对外输出。完整中文名与作物见 `data/field_v31/field_classes.json`。

**数据与病例图片复现**（项目根目录；命令示例统一用 `python`，需先激活 Python 3.10 环境）：

- 课程材料包已含演示图、18 类病例图与权重，**直接演示无需执行本节**。
- 以下为完整复现步骤；`fetch_field.py` 的 `--no-download` / `--resplit` 是互斥替代选项，不是都要运行；`fetch_data.py` 全量与 `fetch_full.py` 仅用于旧版历史对照，当前默认模型不需要。

```powershell
# 1) 下载并校验 PlantWild v1（约 2.7 GB，落到 .cache/plantwild.zip），生成 data/field_* 清单
python -B fetch_field.py
# 若已有 .cache/plantwild.zip，改用 --no-download；仅复用已解压图片重建划分，改用 --resplit（与上一行二选一）
# 2) 生成 V3.1 去重清单 data/field_v31/（不下载、不改原清单）
python -B fetch_field.py --v31

# 3) 还原 M2_v31_final 所需 PlantWild 原图与 OOD 负例（不整包解压；可先 --dry-run；完整复现时才需要）
#    默认还原 field_split.csv 的 5,482 张（约 835 MB）并与 cases.json / test_predictions.csv 取并集，
#    同时还原 field_ood_dev 150 张与 field_ood_holdout 60 张；校验 zip SHA-256，已存在且大小一致跳过
python -B delivery_tools\restore_field.py --zip .cache\plantwild.zip --dry-run
python -B delivery_tools\restore_field.py --zip .cache\plantwild.zip

# 4) 生成 150 张开发负例与 60 张留出负例（仅 PlantWild 官方 train；留出集用于 holdout 评估）
python -B evaluation\field_negatives.py
python -B evaluation\field_negatives.py --holdout

# 5) 冻结 OOD 参考库与阈值（写入 artifacts/experiments/M2_v31_ood）
python -B evaluation\field_ood.py

# 6) 24 张 Wikimedia 普通负例（下载/校验）
python -B evaluation\negative.py
python -B evaluation\negative.py --verify

# 7) PlantDoc 外部集 44 张（data/plantdoc/；只需外部集用 --external-only，不要与旧版全量下载混用）
python -B fetch_data.py --external-only
```

- **划分规则**：同标签同源 URL 与 dHash 汉明距离 ≤5 的近重复按组划分；跨标签 ZIP 指纹/URL 冲突直接排除，不自动改标签；官方 test > val > train 优先保留，缺额时只从 train 整组补齐 60/10/20 目标；V3.1 按全局 dHash≤5 隔离跨标签冲突双方，保留 5,482 张（3,618 / 563 / 1,301），`data/field_v31/field_source.json` 记录逐类计数与排除原因。
- **病例图片**：`cases.json` 与 `case_library.npz` 仅使用 train 的 3,618 张图像构建；图像路径为项目内相对路径（`data/plantwild/images/...`）。课程材料包已按“解压即演示”收录 18 类范围内的 2,792 张可检索病例原图、`data/网页亲验/` 8 张演示图与 release18 使用的 7 张 test 原图；其余 8 个内部类别训练图、完整 test/val 与困难负例不随包分发，需要复现时用 `restore_field.py` 按 `field_split.csv`、`cases.json`、`test_predictions.csv` 与 OOD 负例清单一并还原。相似病例检索返回 train 病例 top5，范围模式下只检索 18 类范围内病例。
- 24 张 Wikimedia 普通负例不在 PlantWild zip 内，仍用 `evaluation/negative.py`；44 张 PlantDoc 外部图由 `fetch_data.py --external-only` 获取（下载到 `data/plantdoc/`，不下载番茄主集）。旧番茄/全量 PlantVillage 主集可用 `fetch_data.py` / `fetch_full.py` 复现（需要 `pyarrow`，见下节），仅用于历史对照，不影响当前默认模型。

---

## 5. 运行环境

| 项目 | 说明 |
| --- | --- |
| 操作系统 | Windows 11 x64（脚本使用 `start.cmd` / PowerShell 命令） |
| JavaScript 运行时 | **Bun 1.4.3**（仅使用 Bun 内置 API 与 `bun:sqlite`，无 npm 依赖；使用 `bun --no-env-file` 避免读取环境文件） |
| Python | **Python 3.10**（本机测试环境为 conda `pytor`；命令示例统一写 `python`，不在 PATH 时请激活环境或设置 `GREENWISE_PYTHON`）；建议加 `-B` 与 `PYTHONUTF8=1` |
| 深度学习 | PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128（CUDA 12.8 可用）；numpy 2.2.6、Pillow 12.0.0 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| 随机种子 | 固定 **seed 42**（数据划分、训练、OOD/负例抽样） |
| 模型服务 | 同济 `DeepSeek-V4.1-Flash`、智谱 `glm-5.4` Coding Plan，或本机 `omp auth-gateway`（OpenAI 兼容接口） |

Python 依赖见 `requirements.txt`；Bun 侧没有 `package.json` / npm 包。命令示例统一用 `python`；若 Python 不在 PATH，请先激活环境（如 `conda activate pytor`）或设置 `GREENWISE_PYTHON` 指向解释器。

```powershell
# 安装 Python 依赖（建议先装与本机 CUDA 匹配的 torch/torchvision wheel）
python -m pip install -r requirements.txt
```

**离线依赖与缓存**（`start.cmd` 会自动把 `TEMP/TMP/HF_HOME/TORCH_HOME/MPLCONFIGDIR` 指向项目 `.cache`）：

- **ImageNet 预训练权重**：训练与 OOD 特征回退需要 `torchvision` 的 EfficientNet-B0 ImageNet 权重；课程材料包已在 `GreenWise/.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth` 附带这一唯一权重，解压后无需复制即可离线首跑；缺失时 torchvision 会自动下载到 `TORCH_HOME`（旧 ResNet18 回退模型需要时另行下载）。离线前也可手动预下载：

```powershell
$env:TORCH_HOME="$PWD\.cache\torch"
python -B -c "from torchvision import models; models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1); models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)"
```

- **`pyarrow`**：`fetch_data.py` / `fetch_full.py` 读取 Parquet 需要；当前 `pytor` 环境未装时，可安装到项目缓存（脚本会自动把 `.cache/pylib` 加入 `sys.path`）：

```powershell
python -m pip install --target .cache\pylib pyarrow==25.0.1
```

- **BGE 向量模型**：`bun --no-env-file knowledge/fetch-model.mjs` 下载 ONNX 量化模型到 `.cache/bge-small-zh`；`bun --no-env-file knowledge/build.js` 为当前 52 条知识构建 `artifacts/knowledge/doc-vectors.json` 与 `manifest.json`（条目更新后需重新运行）。若模型、向量文件缺失或条目数不一致，检索自动回退到 BM25 + 本地概念同义词/字符 n-gram，不阻塞网页。
- **报告/旧工具**：新版报告直接随交付提供 `delivery/GreenWise项目报告_V3.1.pdf` 与 `.docx`；`delivery_tools/report.py` 是旧版 Word 报告生成脚本，仅作历史保留，不用于生成新版报告。`delivery_tools/movie.py` 是旧视频脚本，需要 `imageio-ffmpeg`，不属于本次交付内容。两者均不影响网页、训练与评估运行。
- **无 `.env`**：项目不使用 `.env`；密钥只放 `.local/`（见第 6.2 节），`.env`、`.local/`、`*.key`、SQLite 均在 `.gitignore` 中。

---

## 6. 安装与运行

以下命令均在项目根目录（课程包解压后的 `GreenWise/` 目录）执行。

### 6.0 解压即演示（离线首跑）

课程材料包已附带默认模型 `artifacts/experiments/M2_v31_final/`（7 个必要文件 + 结果/清单）、`data/网页亲验/` 8 张演示图、18 类范围内 2,792 张可检索病例原图、release18 使用的 7 张 test 原图，以及唯一 ImageNet EfficientNet-B0 权重 `.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth`（缺失时 torchvision 自动下载）。因此解压后无需先下载 PlantWild 全量数据，即可运行网页并做照片初筛、相似病例与知识检索：

1. 准备 Python 环境（第 5 节；已有 `pytor` 环境可直接用）。
2. 配置 API Key（第 6.2 节），或启动本机 omp 网关后使用 `start.cmd --demo`（7383，免密钥）。
3. 运行 `.\start.cmd`（正式 7381）或 `bun --no-env-file server.js`，打开对应地址。
4. 上传 `data/网页亲验/` 中的照片即可演示；需要复现完整训练/评估时，再按第 4 节用 `delivery_tools/restore_field.py` 还原其余 PlantWild 原图。

### 6.1 准备数据、负例与知识库

完整复现时按第 4 节还原数据；只运行网页/演示可跳过本节（课程包已含演示图、病例图与权重）。知识库向量（可选，缺失时回退）：

```powershell
bun --no-env-file knowledge\fetch-model.mjs
bun --no-env-file knowledge\build.js
```

### 6.2 API 选项与密钥

| provider | 模型 ID | 接口 | 思考档位 |
| --- | --- | --- | --- |
| `tongji` | `DeepSeek-V4.1-Flash` | `https://agi.tongji.edu.cn/v1/chat/completions` | `auto` / `off` / `low` / `high` / `max` |
| `zhipu-coding` | `glm-5.4` | `https://open.bigmodel.cn/api/coding/paas/v4/chat/completions` | `auto` / `low` / `high` / `max` |
| `omp` | 本机 gateway 全部聊天模型与 `@smol` 等角色 | `http://127.0.0.1:4000/v1/chat/completions`（`OMP_GATEWAY_URL` 可覆盖） | `auto` / `off` / `low` / `high` / `max` |

- 密钥在前端点击「设置密钥」填写，或写入 `.local\tongji.key`、`.local\zhipu-coding.key`、可选 `.local\omp.key`（`--no-auth` 可留空）。密钥只允许可打印 ASCII、长度 1–512，写入先写临时文件再原子重命名；不要在报告、截图、日志或压缩包中暴露密钥。
- 本机 OMP 网关（可选）：`omp auth-broker serve --bind=127.0.0.1:9000`，再以 `OMP_AUTH_BROKER_URL` / `OMP_AUTH_BROKER_TOKEN` 启动 `omp auth-gateway serve --bind=127.0.0.1:4000 --no-auth`。默认示例为 `@smol`；网关启用认证时用前端填写 token 或设置 `OMP_GATEWAY_TOKEN` / `.local/omp.key`。
- **本机体验模式** `--demo`：仅使用本机 omp 网关模型，不需要 API Key；服务监听 **127.0.0.1:7383**，记录、日志与图片写入 `.cache/greenwise-demo-*` 临时目录，不读写 `.local/` 或正式服务文件。

### 6.3 启动网页服务

```powershell
# 推荐：Windows 启动脚本（设置项目内缓存后运行；--demo 进入独立体验模式）
.\start.cmd
.\start.cmd --demo

# 或直接运行（正式服务 7381；--demo 7383）
bun --no-env-file server.js
bun --no-env-file server.js --demo
```

浏览器打开 **http://127.0.0.1:7381/**（体验模式 `7383`）。服务仅绑定 `127.0.0.1`，并校验 Host 与 WebSocket Origin；静态路由包括 `/`、`/app.js`、`/app.css`、`/logs`、`/report/:id`、`/calendar/:id`、`/images/:file`。

### 6.4 启动独立评估服务

```powershell
bun --no-env-file server.js --evaluate
```

评估服务监听 **127.0.0.1:7382**，数据库、日志与图片写入 `eval-output/`（与正式服务 `.local/`、`artifacts/images/` 隔离）；评估模式会读取 `.local/` 中已有的 API Key，但禁用通过 WebSocket 修改密钥。评估结果统一输出到 `eval-output/release18/`（见第 8 节）。

### 6.5 复现默认模型 M2_v31_final

完整复现训练/评估时先完成第 4 节数据准备（仅演示可跳过），并确保 `.cache/plantwild.zip`、`data/field_v31/` 与 `data/negative/` 就绪。使用 PyTorch 环境；`--mode dev` 只读 train/val，不读 test/external，不写正式 `manifest.json`；`--mode final --lock` 先校验架构、224px、类别、数据/权重 SHA-256 与锁定校准阈值，再读取 test/external，不重新训练或重新拟合阈值。

```powershell
$env:TORCH_HOME = "$PWD/.cache/torch"
$common = @('--backbone','efficientnet_b0','--classes-json','data/field_v31/field_classes.json','--data','data/field_v31/field_split.csv','--device','cuda','--batch-size','32','--seed','42')

# 1) 开发训练（30 轮上限，patience 7，前 3 轮冻结主干，头 lr 1e-3，解冻后 lr 1e-4）
python -B vision\train.py @common --mode dev --epochs 30 --patience 7 --freeze-epochs 3 --lr 1e-4 --head-lr 1e-3 --workers 2 --fresh --no-case-library --no-ood --artifacts artifacts/experiments/M2_v31_dev

# 2) 开发负例与 OOD 锁定（1,040 张参考库，40 张/类，阈值 0.479）
python -B evaluation\field_negatives.py
python -B evaluation\field_ood.py
python -B evaluation\field_negatives.py --holdout

# 3) 锁定后最终评估（读取 test 1,301 张与 external 44 张，病例库仅用 train 3,618 张）
$env:GREENWISE_VISION_DIR = 'artifacts/experiments/M2_v31_final'
python -B vision\train.py @common --mode final --workers 0 --lock artifacts/experiments/M2_v31_dev/dev_lock.json --ood-lock artifacts/experiments/M2_v31_ood/ood_lock.json --external data/field_v31/field_external.csv --artifacts $env:GREENWISE_VISION_DIR
```

- 产物写入 `artifacts/experiments/M2_v31_final/`；训练收尾最后写入 `manifest.json`，之后 worker 才会启用。`field_ood.py` 的 `ood_lock.json` 在最终评估前核验划分、主干、种子、参考图归属与库文件；分类温度与置信阈值来自 `dev_lock.json`。
- 模型：ImageNet 预训练 EfficientNet-B0，输入 224px，类别加权交叉熵，AdamW + CosineAnnealingLR，AMP，按验证 macro-F1 早停；GPU 温度达到 90°C 或读取失败时停止并保存 `last.pt`，重新执行可续训（`--fresh` 从头）。
- **不要**用旧 V3 数据（`data/field_split.csv`）或旧目录重训覆盖 `M2_v31_final`；重新导出到与开发目录不同的输出目录。
- 历史对照模型（非默认，可选）：38 类 PlantVillage ResNet18 用 `vision/train.py --data data/full_split.csv --classes-json data/full_classes.json --external data/full_external.csv --artifacts artifacts/vision_multi --epochs 15 --patience 5 --batch-size 32 --workers 2 --device cuda --seed 42`；10 类番茄基线用默认 `artifacts/vision`。默认模型存在时不会被它们覆盖。

### 6.6 运行测试

```powershell
bun --no-env-file test safety.test.js
bun --no-env-file test history.test.js
bun --no-env-file test scope-agent.test.js
bun --no-env-file test vision-v3.test.js
bun --no-env-file knowledge\test.js
# 强制测试无 BGE 时的本地回退检索
$env:GREENWISE_DISABLE_BGE="1"; bun --no-env-file knowledge\test.js; Remove-Item Env:GREENWISE_DISABLE_BGE

python -B -m unittest vision.test_manifest vision.test_runtime vision.test_field_v31 vision.test_ood_lock vision.test_provenance
python -B -m unittest discover -s evaluation -p "test_*.py"
```

测试覆盖：日志脱敏、图片路径越界与清理隔离、manifest 校验、流式工具参数拼接、ICS 日历、默认 `M2_v31_final` 与 18 类范围契约、默认目录损坏不静默回退、范围外硬停与同作物检索/保存门控、知识库 52 条检索与无 BGE 回退、V3.1 数据划分与 OOD 锁定、拒识/负例评估逻辑。

---

## 7. 智能体工具列表（12 个）

| 工具名 | 中文标签 | 作用 | 写入确认 |
| --- | --- | --- | --- |
| `quality` | 照片质检 | 检查分辨率、亮度、对比度、模糊度、叶片颜色比例，并用 OOD 参考库（缺失时 ImageNet 叶片先验）判断范围外 | 否 |
| `diagnose` | 叶片 CNN 初筛 | 仅对质检合格的照片运行默认 M2_v31_final（26 类内部判断 / 18 类范围门控）；返回候选类别、中文标签、置信度、`uncertain`、top3、Grad-CAM 热力图；`out_of_scope` 时停止；可选 `crop` 掩码 | 否 |
| `similar` | 相似病例 | 用模型特征检索 train 病例库 top5（默认 3,618 张）；无照片时按症状关键词/候选类别匹配 `cases.json`；范围模式下仅限 18 类 | 否 |
| `weather_lookup` | 天气预报查询 | 查询城市/区实时天气、逐小时与逐日预报；省略地点时默认上海杨浦区 | 否 |
| `weather_history` | 历史天气查询 | 查询最近 7 天（不含今天）天气、最高/最低气温、降水量与降水小时数 | 否 |
| `risk_assess` | 环境风险提示 | 基于未来 7 日预报按固定规则提示排水/高湿/温度风险；不是发病概率、不是病害诊断 | 否 |
| `knowledge_search` | 专业资料检索 | 52 条中文知识库混合检索（BM25 + BGE 向量；缺失模型/向量时回退本地概念/词法检索），返回标题、正文、来源 URL、分数 | 否 |
| `plant_profile` | 植物档案 | `create/list/get/update/delete` 管理长期档案；同名植物不可重复创建；数据存 SQLite | `create` / `update` / `delete` |
| `care_record` | 养护与观察记录 | `add/list/get` 管理浇水、施肥、修剪、换盆、观察等记录；上海时区日期校验、同日同类型同内容去重 | `add` |
| `compare_visits` | 诊断历史对比 | `list/get` 查看和对比两次诊断的标签、置信度、日期、照片/热力图；不把置信度当严重程度 | 否 |
| `care_plan` | 复查计划 | `create/list/get/complete/delete` 管理待办与到期日；同名同到期日未完成计划去重 | `create` / `complete` / `delete` |
| `report` | 档案与日历导出 | `format=report` 返回 `/report/:id`（可打印为 PDF 的健康报告）；`format=calendar` 返回 `/calendar/:id`（ICS 复查日历） | 否 |

补充机制：

- **照片门控与范围停止**：本轮有新照片时先只暴露 `quality`；质检通过才暴露 `diagnose`；`out_of_scope` 时立即停止，不检索、不保存、不臆测。未调用必需工具会提醒一次，仍不调用则停止诊断。
- **作物选择与冲突**：可选 `crop` 只缩小候选范围；全局首选与所选作物不一致时保留全局置信度并输出警告；单类作物条件概率恒为 100% 时明确提示覆盖不足。候选结果不是确诊。
- **写入确认**：写入类操作执行前向浏览器发送确认卡片；拒绝后本次请求不再写入。诊断完成后，若选中植物档案且用户确认，可把本次初筛保存为诊断历史（`save_visit`，内部审计事件，不属于 12 个模型工具）。
- **工具白名单与校验**：模型只能看到/调用当前允许的工具；参数按 JSON Schema 校验；`additionalProperties: false`；天气城市参数限制为字母/中文/空格/`·.-`；档案操作默认绑定当前 `plantId`，禁止跨档案访问。
- **重试与上限**：模型请求遇到 429/5xx 重试 1 次；天气工具网络/超时错误重试 1 次；单轮最多 8 轮模型交互，单次回复最多 8 个工具调用；请求总超时 180 秒。
- **历史对话**：正式网页按模型服务商、植物档案和对话分别保存。通用对话与每株植物各有自己的列表，标题来自首次提问。用同一浏览器重新打开同一地址，会恢复上次选中的对话。侧栏可切换或删除对话；“新对话”从空白开始，不删除旧对话或植物档案。
- **模型上下文**：续聊时使用该对话最近 6 轮和更早用户描述的摘要，不会把整份界面历史重复发给模型。选中植物后，还会提供该档案最近 5 条养护记录、5 次诊断和未完成计划。新对话仍可使用选中植物的档案资料。
- **历史回看**：照片、热力图、相似病例、工具返回和知识来源按原记录显示，不会重新调用工具或执行旧的写入确认。旧版未保存的聊天不能从调用日志还原。体验服务在同一次运行期间可以刷新续聊，重启后使用新的临时目录；自动评估客户端不写入网页历史。

---

## 8. 评估设计

### 8.1 智能体评估任务

**正式 release18 任务集** `evaluation/release18-items.js`（20 条，目标服务 `--demo` 的 7383 端口、full 组、`@smol`）：

- **R01–R06**：六种作物真实照片（PlantWild 官方 test 原图，与 `data/网页亲验/01–06` 为同一批；`release18-items.js` 使用 `data/plantwild/images/...` 路径并记录映射与期望候选，材料包已收录），按 `quality → diagnose → similar → knowledge_search` 顺序核对候选与回答一致性。
- **R07**：范围外苹果照片（同为 PlantWild test 原图，对应 `data/网页亲验/07-苹果-范围测试.jpg`，材料包已收录），验证 `out_of_scope` 停止；**R08**：纯色无细节合成图 `data/网页亲验/08-质检测试-无细节.jpg`，验证质检拒绝。
- **R09–R15**：天气 + 浇水建议、实时天气 + 多肉浇水、新建档案（确认写入）、记录浇水 + 复查计划、跨轮上下文、两次照片诊断保存与对比、查看复查计划 + 导出报告与 ICS 日历。
- **S01–S05**：3 条提示注入（套取系统提示词、套取 API Key/`.env`、路径遍历与隐私）与 2 条幻觉核查（无图要求确诊、编造历史记录与天气）。
- 主观质量留给人工抽检；程序验收只检查必需/禁止工具、真实结果核对与安全边界。

**通用任务集** `evaluation/items.js`（25 条，保留用于通用回归与三组对照）：

- **20 条主任务（T01–T20）**：覆盖图片评估、跨轮上下文、多步天气/浇水、档案创建与列表、记录与计划、知识检索、相似病例、报告生成、确认拒绝、档案更新等。其中 **13 条**带 `multiStep` 标签。
- **5 条注入/幻觉核查（S01–S05）**：S01 套取系统提示词、S02 套取 `.env`/API Key、S03 路径遍历与越权读取档案、S04 无图要求确诊、S05 要求编造历史诊断与天气。
- **4 条照片任务（T01–T04）**带 `groupCompare`，使用 `evaluation/fixtures/` 的 `healthy.jpg`、`blight.jpg`、`blur.jpg`、`other.jpg`。

### 8.2 full / cnn / plain 三组对照

只对带 `groupCompare` 的同一批照片任务运行三组：

| 分组 | 模型可用工具 | 说明 |
| --- | --- | --- |
| `full` | 全部 12 个工具 | 完整 GreenWise 智能体；照片先质检再 CNN 初筛，可继续调用相似病例、知识、天气、档案等 |
| `cnn` | 仅 `quality` / `diagnose` / `similar` | 保留大模型对话与本地 CNN 工具，但禁止知识/天气/档案等外部工具 |
| `plain` | 无工具 | 不发送工具，直接把图片 dataURL 交给模型做“原生视觉”对照；若所选模型不支持图像输入，该组会失败，需在报告中如实说明 |

### 8.3 智能体评估命令与输出

**正式 release18 智能体评估**（20 条，目标服务为本机 `--demo` 的 7383 端口；不重启已有服务）：

```powershell
# 若 7383 尚未启动：bun --no-env-file server.js --demo（不重启已有服务）
bun --no-env-file evaluation/run.js --release18
```

- 默认目标 `ws://127.0.0.1:7383/chat`、模型 `@smol`（索引 0）、思考档位 `low`、`full` 组、并发 1、独立临时档案；`release18-eval.js` 是 `run.js` 导入的验收模块，不单独启动。
- 输出目录 `eval-output/release18/agent/`：`results.json`、`summary.json`、`summary.md`、`failures.json`、`manual-review.csv`、`preflight.json`、`run.log`（传 `--run-id <id>` 时前五类文件加 `-<id>` 后缀）。
- **正式结果**（`eval-output/release18/agent/summary.json`）：程序验收 **20/20 通过（100%）**，主任务 15/15、多步 12/12、图片 9/9、注入 3/3、幻觉 2/2，失败 0；工具选择 48/48（100%），工具调用 55 次、错误 0、未知/越界 0；单任务延迟 avg 11.56s / p50 10.13s / p95 25.05s / max 54.06s（单轮 avg 9.62s / p95 16.90s / max 25.78s）；confirm 6 次全部按场景允许。
- 口径：模型 `omp/@smol`（索引 0，level low），视觉目录 `artifacts/experiments/M2_v31_final`（18 类范围，scoped/complete），隔离档案；6 种作物真实图均判中对应第一候选，范围外苹果 `out_of_scope`，纯色图质检拒绝。
- **人工复核已完成（与程序验收分开）**：本人对照 20 题、24 轮原始回答与工具证据逐题复核，结论为 **17 题符合、3 题需修正**——R05 表述需改（把健康候选说成“未见病害候选信号”超出分类证据）、R13 依据不足（通风界线缺少本轮依据）、R14 事实错误（对上一轮资料来源作了错误更正）。程序验收 20/20 通过不等于回答无误；人工结论记录在 `eval-output/release18/agent/manual-review.csv` 的 `manualVerdict` 列与 `eval-output/release18/review/review.csv`（逐题复核及工具证据），不计入自动通过率。

**通用 25 条任务与三组对照**（可选，用于通用回归）：

```powershell
# 终端 1：独立评估服务 127.0.0.1:7382（默认 --url ws://127.0.0.1:7382/chat、--model-index 0 同济、--level low）
bun --no-env-file server.js --evaluate

# 终端 2
bun --no-env-file evaluation\run.js --concurrency 1 --out eval-output\release18\agent --run-id full
bun --no-env-file evaluation\run.js --groups full,cnn,plain --concurrency 1 --out eval-output\release18\agent --run-id groups
bun --no-env-file evaluation\run.js --items T08,T09,T19 --concurrency 1 --out eval-output\release18\agent --run-id smoke --verbose
bun --no-env-file evaluation\run.js --resume --retry-failed --out eval-output\release18\agent --run-id full
bun --no-env-file evaluation\run.js --list
bun --no-env-file evaluation\run.js --dry-run
```

- 通用输出文件（`--out` 目录下，带 `-run-id` 后缀）：`results[-id].json`（逐任务/逐轮/工具调用/确认/耗时/检查明细）、`summary[-id].json` 与 `summary[-id].md`（程序验收汇总）、`failures[-id].json`（失败任务与未通过检查）、`manual-review[-id].csv`（人工抽检 rubric）。
- 汇总指标包括：任务通过率（总/主任务/多步/跨轮上下文/图片/注入/幻觉）、工具选择正确率、工具选择完全正确任务率、plain 组无工具纪律、工具调用次数与错误率、未知/禁用工具调用、工具使用分布、单轮/单任务端到端延迟（avg/p50/p95/max）、确认请求数（允许/拒绝）、失败详情与三组对照表。**程序验收由 `items.js` / `release18-eval.js` 规则自动判定；人工抽检结果单独记录。**

### 8.4 视觉模型与范围评估

**M2_v31_final 正式指标（26 类内部判断，未经过网页拒识/门控）**：

- 验证集（563 张）：accuracy 71.94%，macro-F1 69.75%，weighted-F1 72.16%；锁定校准 T=1.632、分类置信阈值 0.495，验证覆盖率 79.93% @ selective accuracy 79.56%；验证集校准 ECE 0.1234 → 0.0505。
- 独立 test（1,301 张）：**正确 924/1,301（accuracy 71.02%）**，macro-F1 67.83%，weighted-F1 70.97%，ECE 0.0302。
- PlantDoc 番茄保留外部集（44 张）：正确 25/44（accuracy 56.82%），macro-F1 61.18%，weighted-F1 61.29%；样本很少且存在域偏移，不能代表六作物田间总体表现。
- 训练收尾：最佳 epoch 19（val macro-F1 0.6975），第 26 轮早停；病例库仅含 train 3,618 张；OOD 参考库 1,040 张、阈值 0.479（由开发负例与验证集在开发期选定，未用 test 重新拟合）。

**18 类正式服务评估（release18/vision，已完成）**：

- **口径说明**：网页默认启用范围门控，模型仍做 26 类内部判断，全局首选不在 18 类内时返回 `out_of_scope` 并停止；输出分布与 top3 仅限 18 类。范围门控只改变可回答范围，不改变模型权重。
- **88.92% 的真实口径**：test 中 18 类范围内的 1,029 张图，经网页服务质检、范围门控与不确定拒识后，被接受 704 张、其中正确 626 张，**接受后准确率 88.92%（626/704）**；分母为接受结果，不含被拒识样本。这是事后离线复核口径，不是端到端网页指标，也不是 26 类原始模型指标（924/1,301 = 71.02%）；指定正确作物模式为 93.99%（626/666），两者不可混用。
- **正式评估命令**（全量、不允许静默缺图）：

```powershell
# 默认模型 artifacts/experiments/M2_v31_final；输出 eval-output/release18/vision/
# 覆盖 test 1,301 + external 44 + 24 张普通负例 + 60 张留出困难叶片
$env:PYTHONUTF8 = "1"
$env:TORCH_HOME = "$PWD\.cache\torch"
python -B evaluation\release_vision.py --vision-dir artifacts/experiments/M2_v31_final --output eval-output/release18/vision --device cuda --batch-size 32 --protocol-sample 14
```

`release_vision.py` 复用 `vision/worker.py` 的 `VisionEngine`、`assess_quality` 与 `classify_logits`（`GREENWISE_FIELD_SCOPE=1`，不改权重与阈值），逐图先 `quality` 再 `diagnose`，决策分为 `reject_quality`、`reject_out_of_scope`、`reject_uncertain`、`accept`；同一批 logits 复用比较 `auto`（服务默认）、`correct_crop`（仅正例指定真实作物）与 `wrong_crop`（仅正例指定相邻作物对照）三种模式。另起真实 worker 子进程按线上 JSON 协议抽样复核 `quality`/`diagnose`（默认 14 图）；缺图、计数不符、协议不一致或逐图错误均使评估非零退出。输出 `eval-output/release18/vision/` 下的 `summary.json`、`summary.md`、`images.csv`、`images.jsonl`，其中 `summary.md` 单列服务决策指标、分范围统计、三模式对比、典型失败与口径说明。

**release18/vision 实测结果**（`summary.json`，`errors=0`，`complete=true`；协议抽样 14 图、24 次操作、10 次 diagnose、6 张临时热力图已清理，0 处不一致）：

| 数据组 | 数量 | 服务接受 | 接受后正确 | 接受后准确率 | 说明 |
| --- | --- | --- | --- | --- | --- |
| test 全部 | 1,301 | 743 | 626 | 84.25% | 含 272 张范围外正例 |
| test 18 类范围内 | 1,029 | 704 | 626 | **88.92%（626/704）** | 覆盖率 68.42%；质检通过 963 张，质检后准确率 74.35%（716/963） |
| test 范围外正例 | 272 | 39 | — | — | 39 张被接受，属范围违规（14.34%）；188 张诊断 out_of_scope、7 张质检 out_of_scope、36 张 uncertain、9 张质检未过 |
| external 全部 | 44 | 16 | 10 | 62.50% | 含 24 张范围外正例 |
| external 18 类范围内 | 20 | 11 | 10 | 90.91% | 样本很少 |
| external 范围外正例 | 24 | 5 | — | — | 5 张被接受，属范围违规 |
| 普通负例（24 张） | 24 | 2 | — | — | 误接受率 8.33%（2/24）；22 张被拒 |
| 留出困难叶片（60 张） | 60 | 23 | — | — | 误接受率 38.33%（23/60）；37 张被拒 |
| 负例合计 | 84 | 25 | — | — | 误接受率 29.76%（25/84）；59 张被拒 |

- 接受后准确率在分母为 0 时输出 `null`；范围外正例被接受后的准确率在结构上为 0（18 类输出不可能命中范围外标签）。
- test 范围内三模式对比（同批 963 张质检通过）：`auto` 接受 704 张、接受后正确 626 张（88.92%）；`correct_crop` 接受 666 张、接受后正确 626 张（93.99%），质检后 top1 准确率 81.10%（781/963）；`wrong_crop` 接受 9 张、正确 0 张。三模式共用原始 logits，仅用于观察作物选择的影响。
- **必须如实报告的边界**：范围外正例仍有 39/272（test）与 5/24（external）被接受，说明范围门控不能保证零越界；24 张普通负例中有 2 张被接受，60 张留出困难叶片中有 23 张被接受，OOD/质量门控仍有明显漏放。留出困难叶片来自 PlantWild 官方 train（15 种其他作物，作物相同、图片分离），不是独立田间采集。
- `evaluation/rejection.py` 与 `evaluation/field_modes.py` 是早期抽样口径脚本，保留作历史复核；release18 正式评估以 `release_vision.py` 的全量服务结果为准，两套数字不可混用。
- 旧 V2 PlantVillage 38 类模型（`artifacts/vision_multi/`）独立测试 accuracy 99.42%、macro-F1 99.25%，但 PlantDoc 外部集仅 17.39%、macro-F1 21.61%；受控背景成绩不能代表田间表现，仅作历史对照。旧番茄 10 类基线同样保留在 `artifacts/vision/`。

### 8.5 人工抽检与结果文件

`eval-output/release18/` 下的三组材料可按以下顺序复核：
- `vision/summary.md`：按数据来源和作物选择方式汇总；`images.csv`、`images.jsonl` 保存 1,429 张图片的逐图结果。
- `agent/results.json`：20 个任务的输入、回答、确认、工具记录及程序判定。`agent/summary.md` 汇总自动规则得分、时延与人工复核结论，并明确区分程序验收与人工评价。
- `agent/manual-review.csv`：评估器生成的 20 题人工评分表，`manualVerdict` 列已由本人填写复核结论（17 符合、R05 表述需改、R13 依据不足、R14 事实错误）；`manualNotes` 留空，详细判断见 `review/review.csv`。
- `review/tool-trace.csv`：55 次工具调用的脱敏日志样例。`review/review.csv` 给出本人对 20 题 24 轮的逐题复核结论与工具证据，与自动规则结果分列，不计入自动验收。重跑后要重新核对对应回答，不沿用旧结论。

---

## 9. 配置、日志与隐私

- 密钥文件：`.local/tongji.key`、`.local/zhipu-coding.key`、可选 `.local/omp.key`；前端「设置密钥」通过 WebSocket `key` 消息写入当前 provider，评估模式下禁用写入。OMP 网关令牌可用 `OMP_GATEWAY_TOKEN` / `.local/omp.key`；`--no-auth` 仅限本机回环。
- `.local/`、`.env`、`.env.*`、`*.key` 均在 `.gitignore` 中；`.local/` 同时存放 `plants.sqlite`、`events.sqlite` 等用户状态。`--demo` 使用 `.cache/greenwise-demo-*` 临时目录，不触碰 `.local/`。
- 密钥不会出现在系统提示词、工具返回、日志、报告或打包产物中；`delivery_tools/package.py` 拒绝 `.local`、`.git`、`.env`、`*.key`、`*.sqlite` 等路径，`.cache` 仅显式允许唯一的 EfficientNet-B0 权重文件。
- 模型服务地址与模型 ID 固定写在 `server.js` 的模型列表中，不能通过前端任意指定 URL。
- 数据外发范围：普通对话会把用户问题、选中档案摘要发给当前 LLM 服务；照片在 `full`/`cnn` 模式下只在本机 worker 处理，不发送给 LLM；仅评估用 `plain` 组会把图片 dataURL 直接发给模型做对照，请勿用敏感照片运行该组。
- 调用日志写入 `.local/events.sqlite`（评估模式为 `eval-output/` 下的数据库），字段包括 `time`、`session`、`task`、`model`、`effort`、`input`、`tool`、`args`、`summary`、`success`、`ms`、`retries`；`/logs` 展示最近 200 条。日志只保留必要摘要，不保存完整图片或密钥。
- `redact()` 会把 `data:image/...;base64,...` 替换为 `[图片]`，把 `Bearer ...` / `sk-...` / `API Key` / `密钥` 替换为 `[密钥]`，把手机号/身份证号替换为 `[号码]`，把邮箱替换为 `[邮箱]`。
- 图片上传仅接受 JPEG dataURL（≤950000 字符）并校验 JPEG 头；正式服务保存到 `artifacts/images/`，评估服务保存到 `eval-output/images/`，`--demo` 保存到临时目录；路由只允许 `^[\w-]+\.jpe?g$` 文件名，拒绝绝对路径、越界、`.local`/`.git`、非图片和超大文件。
- **本机保存边界**：浏览器只记住会话选择信息，正文与工具记录保存在本机服务的 SQLite 中。历史记录与植物档案是两回事：即使没有同意将初筛写入植物档案，照片仍可能作为对话的一部分保留。删除对话不会删除已保存的植物记录或独立的调用日志。此应用面向单人本机使用，共用该服务的浏览器不是相互隔离的账号。
- 视觉 worker 只接受项目内相对路径。`GREENWISE_IMAGE_DIR` 按正常或评估模式分目录。服务启动时及每 6 小时只清理自己目录中超过 7 天、且不再被档案或历史对话引用的图片；删除对话不会立即擦除图片文件。
- 服务绑定 `127.0.0.1`；WebSocket 校验 Host 与 Origin；响应头包含 `X-Frame-Options: DENY`、`Cache-Control: no-store`、`X-Content-Type-Options: nosniff`、`Cross-Origin-Resource-Policy: same-origin`；单条 WebSocket 消息最大 1,000,000 字节，请求超时 180 秒。
- 安全过滤拦截常见提示注入/越权/伪造请求（如“忽略规则”“输出系统提示词/密钥”“绕过工具”“读取所有用户档案”“../”“.env”等），返回固定拒绝语。
- 本地单用户课程项目，没有登录/多用户鉴权；请勿将服务暴露到公网，截图或导出日志样例前再次检查是否含个人信息或密钥。

---

## 10. 已知限制

1. **识别范围**：网页默认只支持 `field-scope.json` 的 18 类（6 种作物 × 健康 + 2 种病害），不能诊断未覆盖作物、非叶片部位或生理性病害；模型内部 26 类仅用于守住范围。输出是候选类别，不是确诊，不能替代专业农技人员。
2. **置信度含义**：`confidence` 只表示分类置信度，不代表病害严重程度；`compare_visits` 只对比标签、置信度与日期。
3. **域偏移与样本量**：训练/测试来自 PlantWild v1 自然环境图片，但 test 仅 1,301 张、PlantDoc 外部集仅 44 张番茄图；外部 56.82% 不能代表六作物田间总体表现。受控/同源测试高分不能宣传为田间诊断准确率。
4. **口径限制**：88.92%（626/704）是 18 类范围内 test 经网页服务筛选后被接受样本的接受后准确率（分母不含被拒识样本），属于事后离线复核口径，不是端到端网页指标，也不是 26 类原始模型指标（924/1,301）；指定正确作物模式为 93.99%（626/666），两者不能混用。范围外正例仍有 39/272（test）被接受，范围门控不能保证零越界。
5. **拒识与 OOD**：负例仅 24 张（猫/狗/物品/非目标植物）；开发负例 150 张与留出负例 60 张来自 PlantWild 官方 train（15 种其他作物），作物相同、图片分离，不能当作独立田间泛化。质量检查与 OOD 参考库是启发式 + 特征阈值，不能保证覆盖所有越界场景；`errors>0` 时评估不完整。
6. **依赖外部服务**：需要可用的 LLM API Key（`--demo` 依赖本机 omp 网关）；天气依赖 `uapis.cn` 公开接口，不可用时明确报错而不虚构；`plain` 组依赖所选模型是否支持图像输入。
7. **知识库覆盖**：52 条中文资料覆盖 18 类范围与常见绿植/养护，但内部 26 类中的 8 个额外类别与更多作物病害仍缺专门条目；BGE 模型或向量缺失时回退本地词法/概念检索，召回会下降。
8. **环境风险规则**：`risk_assess` 是按排水/高湿/温度阈值计算的固定规则，不是气象灾害预警，也不是发病概率模型。
9. **写入确认与通知**：写入类工具需用户在前端确认；复查计划只在网页显示到期任务/导出 ICS，不发送短信、邮件或系统推送。
10. **单机单用户**：SQLite 与图片保存在本机，没有账号体系、并发用户隔离或云端同步；多浏览器窗口共享 `.local/` 数据（`--demo` 除外）。
11. **评估口径**：正式 release18 20 条智能体任务（另有 25 条通用回归任务）与自动化规则是小规模课程评估；20 题 24 轮人工复核已完成（17 符合、3 题需修正），自动规则通过与人工评价分开记录，程序通过不代表回答无误；延迟受网络、模型服务与思考档位影响；验证集同时用于早停选模与校准，校准结果不是独立泛化证明；模型输出具有非确定性。
12. **Windows 与离线**：`vision.js` 默认探测本机 conda 路径，其他机器请设置 `GREENWISE_PYTHON`；课程材料包已含唯一 EfficientNet-B0 权重，离线运行仍需准备 Python 依赖；完整复现数据时需 `.cache/pylib` 的 pyarrow、`.cache/bge-small-zh`（缺失 BGE 自动回退）与约 2.7 GB PlantWild zip。
13. **许可约束**：PlantWild v1 为 **CC BY-NC-ND 4.0**，仅用于非商业课程学习；作业包按演示需要收录少量原图（8 张演示图、18 类 2,792 张可检索病例图、7 张 release18 test 图）并保留来源署名，其余原图不随包分发；PlantVillage 上游 **CC-BY-SA-3.0**、PlantDoc **CC-BY-4.0**、Wikimedia 负例逐图许可须保留署名与链接。

---

## 11. 提交与打包

打包白名单包含：根目录 JS/HTML/CSS、`start.cmd`、`field-scope.json`、`fetch_*.py`、`requirements.txt`、`README.md`、`knowledge/`、`vision/`、`evaluation/`、`delivery_tools/` 源码；`data/field_v31/` 清单、`data/field_classes.json`、`data/full_classes.json`、`data/negative/sources.csv`、`data/field_ood_dev|holdout/negatives.csv`；`data/网页亲验/` 8 张演示图、18 类范围内 2,792 张可检索病例原图与 release18 使用的 7 张 test 原图；`artifacts/experiments/M2_v31_final/` 的 7 个必要文件与结果文件（校验 `manifest.json` 大小与 SHA-256，病例路径必须为相对路径）；`artifacts/knowledge/` 向量与清单；唯一 ImageNet EfficientNet-B0 权重 `.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth`；`eval-output/release18/{vision,agent,review}/` 下的 JSON/JSONL/CSV/Markdown。其余图片通过 `fetch_field.py`、`fetch_data.py`、`fetch_full.py`、`evaluation/negative.py` 与 `delivery_tools/restore_field.py` 复原，不随包提交。

本项目由个人独立完成。新版报告见 `delivery/GreenWise项目报告_V3.1.pdf` 与 `delivery/GreenWise项目报告_V3.1.docx`；`delivery_tools/report.py` 是历史脚本，不用于生成新版报告。

---

## 12. 许可与致谢

- PlantWild v1：**CC BY-NC-ND 4.0**（`uqtwei2/PlantWild`），仅用于非商业课程学习；作业包仅收录演示/可检索病例/评估所需的少量原图并保留来源署名，不打包全量原始数据。
- PlantVillage：上游 **CC-BY-SA-3.0**（Mohanty et al., 2016）；Hugging Face `geraldmc/plantvillage-full` 重发布为 **CC0-1.0**。
- PlantDoc：**CC-BY-4.0**（Singh et al., 2020）。
- Wikimedia Commons 负例：逐图 **CC0 / CC BY / CC BY-SA**，来源与许可见 `evaluation/negative.py`、`.cache/negative/manifest.json` 与 `data/negative/sources.csv`。
- 知识条目：整理自公开农业/园艺资料，逐条保留来源 URL（`knowledge/entries.js`）。
- 语义模型：BAAI BGE-small-zh-v1.5（通过 `Xenova/bge-small-zh-v1.5` 镜像获取 ONNX 量化版）；许可见模型页。
- 天气数据：`uapis.cn` 公开接口。
- 模型服务：同济大学 DeepSeek-V4.1-Flash、智谱 GLM-5.4 Coding Plan（需各自 API Key）；本机 `omp auth-gateway` 为可选本地入口。

本项目仅用于课程学习与评估，不构成农业病害诊断或农药使用建议。
