# GreenWise · 植物养护智能体

GreenWise 是《智能数据分析》期末综合作业中的**技术路线二（深度学习 + 大模型与智能体）**项目：用户用自然语言或植物叶片照片提问，智能体规划并调用**本地自建 ResNet18 图像分类模型**、中文知识库检索、实时/历史天气、SQLite 植物档案与复查计划等工具，最后由大模型组织回答，并记录可追溯的工具调用日志。

项目保留已完成并验证的**番茄 10 类基线模型**（`artifacts/vision/`），同时扩展到 **PlantVillage 全量 38 类 / 14 种作物**的多作物模型（`artifacts/vision_multi/`）。网页默认优先加载多作物模型；只有 `best.pt`、`label_map.json`、`calibration.json`、`metrics.json`、`cases.json`、`case_library.npz` 全部生成（训练收尾完成）后才启用，训练中自动回退到完整番茄模型。

> 本地 CNN 是 Agent 的一个真实工具（`diagnose`），不是与聊天并列的演示页面；照片必须先经过 `quality` 质检，合格后才允许调用 `diagnose`，无权重或质检不通过时会明确拒绝，不会伪造诊断。

---

## 1. 项目简介

- **入口**：浏览器聊天界面（`index.html` / `app.js`），支持文字、JPG/PNG/WebP 照片、模型与思考档位切换、植物档案侧栏、到期任务、工具卡片、确认卡片、停止生成、调用日志、报告与日历。
- **技术路线**：本地 PyTorch ResNet18（ImageNet 预训练迁移学习）负责植物叶片初筛与 Grad-CAM 热力图：多作物模型覆盖 38 类（14 种作物），番茄基线覆盖 10 类；同济 DeepSeek-V4.1-Flash、智谱 GLM-5.4 Coding Plan，或本机 `omp auth-gateway`（默认 `@smol` → DeepSeek）负责自然语言规划、工具选择与回答组织；知识库使用中文 BM25 + BGE-small-zh 向量混合检索。
- **能力边界**：照片仅做**植物叶片**初筛，结果是候选类别而非确诊；置信度不代表病害严重程度；不提供农药剂量。多作物模型支持在已知作物时按作物前缀做输出掩码（worker 协议可选 `crop` 字段，网页也有可选“作物”下拉框）：不选时返回 38 类完整分布与 top3；选作物时同时返回全局置信度和条件概率，单类作物会明确标注“条件概率恒为 100%，覆盖不足”。
- **可评估**：内置 25 条智能体测试任务（20 条主任务 + 5 条注入/幻觉核查）、照片任务 `full/cnn/plain` 三组对照，以及正常图/负例拒识评估脚本。

---

## 2. 系统架构与请求流程

```mermaid
flowchart LR
  U[浏览器<br/>index.html / app.js / app.css] -->|WebSocket /chat| S[server.js<br/>Bun · 127.0.0.1:7381]
  S --> A[agent.js<br/>系统提示 / 工具白名单 / Schema 校验<br/>照片门控 / 确认 / 重试 / 上下文]
  A -->|OpenAI 兼容 SSE| L[同济 DeepSeek-V4.1-Flash<br/>或 智谱 GLM-5.4 Coding Plan]
  A --> V[vision.js → vision/worker.py<br/>ResNet18 多作物/番茄模型 + 校准 + Grad-CAM + 病例库]
  A --> K[knowledge/search.js<br/>BM25 + BGE-small-zh ONNX]
  A --> W[environment.js / weather.js<br/>uapis.cn 天气 + 固定风险规则]
  A --> M[memory.js<br/>SQLite 档案 / 记录 / 诊断 / 复查]
  A --> E[exports.js<br/>events.sqlite / 脱敏 / 报告 / ICS]
  S --> R[/logs · /report/:id · /calendar/:id · /images/:file/]
```

一次对话的流程：

1. 浏览器通过 WebSocket `/chat` 发送 `{text, image?, plantId}`；照片在前端压缩为最长边 900px、dataURL ≤ 950000 字符的 JPEG。
2. `server.js` 校验 Host/Origin、输入长度与图片格式，按 `provider:plantId:group` 隔离上下文，再调用 `agent.js`。
3. `agent.js` 拼接系统提示词、当前日期、当前植物档案摘要与最近对话，向模型发送**白名单工具**的 JSON Schema。
4. 模型返回 `tool_calls` 后，`agent.js` 做工具白名单、参数 Schema 校验与敏感输入过滤，再分发到视觉、知识、天气、档案或导出模块；结果写回对话继续下一轮，最多 8 轮。
5. 写入类工具（建档/改档/删档、记录、复查计划）执行前由系统弹出确认卡片；用户拒绝后不会重复写入。
6. 每轮文本通过 SSE 流式返回浏览器；每次工具调用和整轮请求写入 `events.sqlite`，页面 `/logs` 可查看最近 200 条脱敏记录。

---

## 3. 目录结构

```text
GreenWise/
├─ README.md                 项目说明（本文件）
├─ requirements.txt          Python 依赖（Bun 无 npm 依赖）
├─ SUBMISSION_CHECKLIST.md   提交前核对清单与团队贡献声明占位
├─ start.cmd                 Windows 启动脚本（设置项目内缓存并运行 bun server.js）
├─ server.js                 统一服务入口：静态页面、WebSocket、SQLite、报告/日历/日志路由
├─ agent.js                  系统提示词、12 工具白名单/Schema、照片门控、确认、重试、安全过滤
├─ chat.js                   OpenAI 兼容 SSE 解析（跨事件 tool_calls、思考档位、错误分类）
├─ keys.js                   API Key 读写（.local/<provider>.key，原子写入）
├─ environment.js            天气/历史天气/环境风险工具
├─ weather.js                uapis.cn 天气接口封装与超时处理
├─ memory.js                 SQLite 档案/记录/诊断/复查计划与输入校验
├─ exports.js                脱敏、调用日志、HTML 报告、ICS 日历
├─ vision.js                 图片上传校验、Python worker 串行队列与超时
├─ index.html / app.css / app.js  前端界面与交互
├─ safety.test.js            6 条安全/边界测试（bun:test，含 manifest 完整性）
├─ fetch_data.py             PlantVillage 下载、叶片分组、70/15/15 划分、PlantDoc 外部集
├─ fetch_full.py             全量 PlantVillage 38 类下载、MD5/dHash 分组、70/15/15 划分
├─ knowledge/
│  ├─ entries.js             37 条中文养护/病害知识条目（含公开来源 URL）
│  ├─ search.js              BM25 + BGE 混合检索与本地概念回退
│  ├─ embed.py               ONNX Runtime CPU 向量编码（BGE-small-zh）
│  ├─ fetch-model.mjs        下载 BGE-small-zh ONNX 量化模型到 .cache
│  ├─ build.js               构建 artifacts/knowledge/doc-vectors.json
│  └─ test.js                知识库检索功能测试
├─ vision/
│  ├─ common.py              共享常量、图像预处理、校准、Grad-CAM、质量检查
│  ├─ test_manifest.py       模型产物 manifest 完整性 Python 单元测试
│  ├─ train.py               ResNet18 训练、温控、校准、OOD、病例库、测试/外部预测
│  └─ worker.py              常驻视觉 worker（stdin/stdout JSON：quality/diagnose/similar）
├─ evaluation/
│  ├─ items.js               25 条评估任务（T01–T20 + S01–S05）
│  ├─ run.js                 真实 WebSocket 评估器与汇总/失败/人工抽检输出
│  ├─ negative.py            下载并校验 24 张 Wikimedia Commons 负例
│  ├─ rejection.py           正常测试抽样 + 负例拒识评估
│  └─ fixtures/              healthy / blight / blur / other 四张测试样图（gitignore）
├─ delivery_tools/
│  ├─ report.py              按 delivery/report.json 生成 Word 报告（可选）
│  ├─ movie.py               按 delivery/scenes.json 合成演示视频（可选）
│  └─ package.py             白名单打包源码、权重与评估结果，排除 .local/密钥/SQLite
├─ data/                     下载的数据与清单（gitignore，不提交原始图片）
├─ artifacts/                模型权重、指标、病例库、知识向量、上传/热力图（gitignore）
├─ .local/                   密钥、用户 SQLite、日志数据库（gitignore）
├─ .cache/                   模型/依赖缓存、训练日志、临时文件（gitignore）
├─ eval-output/              评估服务数据库与评估结果（gitignore）
├─ delivery/                 报告/视频/打包产物（gitignore）
└─ HANDOFF.md                内部交接说明（gitignore，不随课程材料提交）
```

`data/` 内主要产物：番茄基线 `tomato/<label>/*.jpg`、`split.csv`、`metadata.csv`、`source.json`、`plantdoc/`、`external.csv`；多作物扩展 `plantvillage/<code>/*.jpg`（54,304 张、38 类）、`full_split.csv`、`full_metadata.csv`、`full_classes.json`、`full_source.json`、`full_external.csv`（PlantDoc 番茄 8 类 canonical 标签）；以及 `negative/`（24 张负例与 `sources.csv`）。  
`artifacts/vision/` 为番茄 10 类基线产物；`artifacts/vision_multi/` 为 38 类多作物产物（`best.pt`、`metrics.json`、`per_class_f1.csv`、`confusion_matrix*.png`、`training_curve.png`、`calibration.json`、`calibration_curve.png`、`case_library.npz`、`cases.json`、`ood_reference.npz`、`label_map.json`、`test_predictions.csv`、`external_predictions.csv`、`manifest.json`）。多作物目录的 `manifest.json` 记录六个发布产物的 SHA-256，训练收尾最后写入；网页与 worker 加载前校验，避免同目录重训时混用新旧产物。

---

## 4. 数据来源与许可

| 数据/资源 | 用途与规模 | 来源 | 许可与归属 |
| --- | --- | --- | --- |
| PlantVillage 番茄主集 | 10 类、18,160 张 256×256 RGB JPEG；划分 train 12,707 / val 2,732 / test 2,721（按叶片组 70/15/15，seed 42，8,455 组，跨 split 泄漏组 0） | Hugging Face `geraldmc/plantvillage-full`（revision `f808f2706d3ce50ce14652d2b6863d3cc30cf9c4`，Parquet 重发布）；上游 `spMohanty/PlantVillage-Dataset`（commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`）；论文 Mohanty, Hughes, Salathé (2016) | HF 重发布为 **CC0-1.0**；上游 PlantVillage 为 **CC-BY-SA-3.0**。再分发时须保留上游署名与相同方式共享要求 |
| PlantVillage 全量多作物集 | 38 类、14 种作物、54,304 张 256×256 RGB JPEG；划分 train 37,996 / val 8,166 / test 8,142（真实 leaf_id + MD5/dHash 分组后 70/15/15，seed 42，24,245 组，跨 split 泄漏组 0，同类 MD5 跨 split 重复 0；dHash≤5 近重复合并 142 对，含 dHash 相同但 MD5 不同的零距离对） | 同上 Hugging Face `geraldmc/plantvillage-full`（revision `f808f2706d3ce50ce14652d2b6863d3cc30cf9c4`） | 同上：HF 重发布 **CC0-1.0**，上游 **CC-BY-SA-3.0** |
| 叶片分组映射 | 恢复 Target_Spot 等缺 `leaf_id` 图片的真实叶片组；缺失 `leaf_id` 的图片另按类内 MD5 与 dHash 汉明距离 ≤5 并查集合并近似图 | Hugging Face `mohanty/PlantVillage` 的 `leaf_grouping/leaf-map.json` | 随上游数据集发布；脚本记录来源与映射规则 |
| PlantDoc 外部测试集 | 真实田间照片外部测试；8 个语义重合类、69 张（bacterial_spot 9、early_blight 9、late_blight 10、leaf_mold 6、septoria 11、yellow_curl 6、mosaic 10、healthy 8） | GitHub `pratikkayal/PlantDoc-Dataset`（test split）；论文 Singh et al. (2020), PlantDoc, CoDS-COMAD 2020 | **CC-BY-4.0**；PlantDoc test 无 `target_spot` 与 `mites` 类，已排除并在 `data/source.json` 说明 |
| 负例集（范围外/非番茄） | 24 张：猫 6、狗 6、生活物品 6、非番茄植物 6；用于拒识评估 | Wikimedia Commons，逐图来源页与许可记录在 `evaluation/negative.py`、`.cache/negative/manifest.json`、`data/negative/sources.csv` | Wikimedia Commons 逐图许可：**CC0 / CC BY / CC BY-SA**（含 CC BY 3.0/4.0、CC BY-SA 2.0/2.5/3.0/4.0）；再分发须保留作者署名与许可链接 |
| 中文知识库 | 37 条整理资料（番茄 10 类病害/养护、绿萝/多肉/龟背竹、天气风险、农药安全、复查清单等），每条含公开来源 URL | `knowledge/entries.js` 中逐条标注 `url`/`refs` | 内容为公开资料整理，引用来源见条目 URL；使用时请保留来源链接 |
| 语义检索模型 | BGE-small-zh-v1.5 ONNX 量化模型（512 维，CPU） | `knowledge/fetch-model.mjs` 从 `hf-mirror.com/Xenova/bge-small-zh-v1.5` 下载到 `.cache/bge-small-zh`（可用 `BGE_MIRROR` 覆盖镜像） | 模型归属 BAAI；具体许可以 Hugging Face 模型页为准；未下载时自动回退本地词法/概念检索 |
| 天气数据 | 实时/逐小时/逐日预报、最近 7 天历史天气 | `uapis.cn` 公开接口（`weather.js`、`environment.js`） | 第三方公开接口，可用性以服务方为准；不保证数据完整性 |

番茄基线 10 个类别代码：`bacterial_spot`（细菌性斑点病）、`early_blight`（早疫病）、`late_blight`（晚疫病）、`leaf_mold`（叶霉病）、`septoria`（斑枯病）、`mites`（二斑叶螨/红蜘蛛危害）、`target_spot`（靶斑病）、`yellow_curl`（黄化曲叶病毒病）、`mosaic`（花叶病毒病）、`healthy`（健康）。多作物模型使用 38 个 canonical code（`<crop>__<disease>`，如 `apple__apple_scab`、`grape__black_rot`、`tomato__early_blight`、`potato__late_blight`），完整列表与中文名见 `data/full_classes.json`。

数据获取脚本：

```powershell
# 主集 + 划分 + PlantDoc 外部集（需要 pyarrow；可安装到项目 .cache/pylib）
D:\download\Miniconda3\envs\pytor\python.exe fetch_data.py
D:\download\Miniconda3\envs\pytor\python.exe fetch_data.py --resplit        # 复用已下载图片，重建划分
D:\download\Miniconda3\envs\pytor\python.exe fetch_data.py --external-only  # 只重建 data/external.csv
D:\download\Miniconda3\envs\pytor\python.exe fetch_data.py --no-external    # 跳过 PlantDoc

# 24 张 Wikimedia Commons 负例
D:\download\Miniconda3\envs\pytor\python.exe evaluation\negative.py
D:\download\Miniconda3\envs\pytor\python.exe evaluation\negative.py --verify
 ```

全量多作物数据准备（不修改番茄基线数据）：

```powershell
# 下载 2 个 Parquet shard、提取 54,304 张图像、分组并生成 data/full_*
D:\download\Miniconda3\envs\pytor\python.exe fetch_full.py
# 复用缓存重建分组/划分
D:\download\Miniconda3\envs\pytor\python.exe fetch_full.py --resplit
```

---

## 5. 运行环境

| 项目 | 说明 |
| --- | --- |
| 操作系统 | Windows 11 x64（脚本使用 `start.cmd` / PowerShell 命令） |
| JavaScript 运行时 | **Bun 1.5**（课程环境标注；本机实测 Bun 1.4.3，仅使用 Bun 内置 API 与 `bun:sqlite`，无 npm 依赖，二者兼容） |
| Python | **Python 3.10.20**，conda 环境 `pytor`，路径 `D:\download\Miniconda3\envs\pytor\python.exe` |
| 深度学习 | PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128（CUDA 可用） |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| 随机种子 | 固定 **seed 42**（数据划分、训练、拒识抽样） |
| 模型服务 | 同济 `DeepSeek-V4.1-Flash` 或智谱 `glm-5.4`（OpenAI 兼容接口，需要 API Key） |

Python 依赖见 `requirements.txt`；Bun 侧没有 `package.json`/npm 包。若 conda 环境不在默认路径，设置环境变量 `GREENWISE_PYTHON` 指向对应的 `python.exe`；`vision.js` 默认会优先使用本机 `D:\download\Miniconda3\envs\pytor\python.exe`，否则回退到 `python`。

安装 Python 依赖：

```powershell
D:\download\Miniconda3\envs\pytor\python.exe -m pip install -r requirements.txt
```

> `torch`/`torchvision` 需要与本机 CUDA 匹配的 wheel（本机为 `2.10.0+cu128` / `0.25.0+cu128`）。`python-docx`、`imageio-ffmpeg` 仅在生成报告/视频时需要，已作为可选依赖列在 `requirements.txt`。

---

## 6. 安装与运行

以下命令均在项目根目录执行：

```powershell
cd D:\通识\智能数据分析\期末综合作业\GreenWise
```

### 6.1 准备数据与知识库

```powershell
# 1) 主数据、划分与 PlantDoc 外部集（首次需要网络）
D:\download\Miniconda3\envs\pytor\python.exe fetch_data.py

# 1b) 全量多作物数据（38 类、54,304 张；不覆盖番茄基线）
D:\download\Miniconda3\envs\pytor\python.exe fetch_full.py

# 2) 负例集（首次需要网络）
D:\download\Miniconda3\envs\pytor\python.exe evaluation\negative.py

# 3) 下载 BGE-small-zh ONNX 模型并构建向量（可选；缺失时检索自动回退）
bun knowledge\fetch-model.mjs
bun knowledge\build.js
```

`fetch_data.py` 使用 HTTP Range 只读取含 Tomato 行的 Parquet row group（约 335 MB，而非整个 855 MB 分片）；若未安装 `pyarrow`，可执行：

```powershell
D:\download\Miniconda3\envs\pytor\python.exe -m pip install --target .cache\pylib pyarrow
```

`fetch_data.py` 会自动把 `.cache/pylib` 加入 `sys.path`。

### 6.2 设置 API Key

在前端点击「设置密钥」填写，或直接写入：

```text
.local\tongji.key          # 同济 DeepSeek-V4.1-Flash
.local\zhipu-coding.key    # 智谱 GLM-5.4 Coding Plan
.local\omp.key             # 可选：本机 OMP 网关认证令牌（--no-auth 可留空）
```

`.local/` 已在 `.gitignore` 中；项目**不使用 `.env`**（`.env` 同样被忽略）。密钥只允许可打印 ASCII、长度 1–512，写入时先写临时文件再原子重命名；不要在报告、截图、日志或压缩包中暴露密钥。

### 6.3 启动网页服务

```powershell
# 推荐：Windows 启动脚本（设置项目内 TEMP/TORCH_HOME/HF_HOME 等缓存后运行）
.\start.cmd

# 或直接运行
bun server.js
```

浏览器打开 **http://127.0.0.1:7381/**。服务仅绑定 `127.0.0.1`，并校验 Host 与 WebSocket Origin；静态路由包括 `/`、`/app.js`、`/app.css`、`/logs`、`/report/:id`、`/calendar/:id`、`/images/:file`。

可用模型与思考档位：

| provider | 模型 ID | 接口 | 思考档位 |
| --- | --- | --- | --- |
| `tongji` | `DeepSeek-V4.1-Flash` | `https://agi.tongji.edu.cn/v1/chat/completions` | `auto` / `off` / `low` / `high` / `max` |
| `zhipu-coding` | `glm-5.4` | `https://open.bigmodel.cn/api/coding/paas/v4/chat/completions` | `auto` / `low` / `high` / `max` |
| `omp` | 全部 omp 角色与模型（默认示例 `@smol`） | `http://127.0.0.1:4000/v1/chat/completions`（本机 `omp auth-gateway`） | `auto` / `off` / `low` / `high` / `max` |

本机 OMP 网关（可选，与两个直连 token 方案共存）：

```powershell
# 终端 1：启动本机 omp auth-broker
omp auth-broker serve --bind=127.0.0.1:9000

# 终端 2：启动本机 omp auth-gateway（仅监听回环地址）
$env:OMP_AUTH_BROKER_URL="http://127.0.0.1:9000"
$env:OMP_AUTH_BROKER_TOKEN=(omp auth-broker token)
omp auth-gateway serve --bind=127.0.0.1:4000 --no-auth

# 终端 3：启动 GreenWise
bun server.js
```

GreenWise 的 `omp` provider 默认请求 `http://127.0.0.1:4000/v1/chat/completions`，启动时读取本机 gateway 的 `/v1/models` 并接入全部聊天模型，同时列出 `@smol`、`@tiny`、`@slow`、`@task`、`@commit`、`@default`、`@plan`、`@vision` 角色（`openai-codex/*`、`zhipu-coding-plan/*` 等；图片模型不进入聊天下拉）。默认示例为 `@smol`（当前映射 DeepSeek）；`OMP_GATEWAY_URL` 可覆盖网关地址，`OMP_MODEL` 可追加自定义角色/模型。**自动化测试只用非 GPT 条目；GPT 条目由用户在界面自行选择，可能产生费用。** 网关启用认证时在前端填写 `omp auth-gateway token`，或设置 `OMP_GATEWAY_TOKEN` / `.local/omp.key`；`--no-auth` 仅限本机回环使用。

### 6.4 启动独立评估服务

```powershell
bun server.js --evaluate
```

评估服务监听 **127.0.0.1:7382**，数据库、日志与图片写入 `eval-output/`（与真实用户的 `.local/`、`artifacts/images/` 隔离）；评估模式会读取 `.local/` 中已有的 API Key，但禁用通过 WebSocket 修改密钥。评估完成后可继续用 7381 的正常服务。

如需自定义图片目录，将 `GREENWISE_IMAGE_DIR` 设为根目录：正常服务自动使用 `<root>/normal`，评估服务自动使用 `<root>/evaluate`；两个服务即使共享同一根目录也不会共用可清理目录。

### 6.5 训练本地 CNN

番茄 10 类基线（已完成，产物保留在 `artifacts/vision/`）：

```powershell
# 建议先设置项目内缓存（start.cmd 已做；train.py/common.py 也会自动把缓存指向 .cache）
$env:TEMP="$PWD\.cache"; $env:TMP="$PWD\.cache"
$env:HF_HOME="$PWD\.cache\huggingface"; $env:TORCH_HOME="$PWD\.cache\torch"; $env:MPLCONFIGDIR="$PWD\.cache\matplotlib"

D:\download\Miniconda3\envs\pytor\python.exe -u vision\train.py `
  --epochs 25 --patience 5 --batch-size 32 --workers 2 --device cuda --seed 42
```

- 默认读取 `data/split.csv`（`path,label,split`），自动加载 `data/external.csv`（若训练启动时尚未就绪，收尾时会重试读取）。
- 模型：ImageNet 预训练 ResNet18，输入 224px，类别加权交叉熵，AdamW + CosineAnnealingLR，AMP，按验证集 macro-F1 早停（默认最多 25 轮，patience 5）。
- 温控：每秒读取一次 GPU 温度，达到 90°C 或读取失败时停止训练并保存 `last.pt`；重新执行同一命令会从 `last.pt` 续训；加 `--fresh` 从头训练。
- Windows 上如 DataLoader 多进程报错，可改用 `--workers 0`。
- 产物写入 `artifacts/vision/`（见第 3 节）；训练中 `best.pt` 可能提前出现，但网页/worker 会等到 `metrics.json` 等完整产物生成后才启用，否则回退或明确提示未就绪。多作物目录还要求 `manifest.json` 覆盖全部六个发布产物并校验大小与 SHA-256；删除清单条目、空 `files` 或篡改权重都会被拒绝；训练收尾最后写入清单。
- 训练成功收尾后会删除 `last.pt`；如需补外部测试，请先备份 `best.pt`，不要直接重跑训练命令（当前没有独立 `--evaluate-only` 入口）。外部结果以 `external_predictions.csv` / `metrics.json` 的 external 部分为准。

38 类多作物模型（产物写入独立目录，不覆盖番茄基线）：

```powershell
D:\download\Miniconda3\envs\pytor\python.exe -u vision\train.py `
  --data data\full_split.csv `
  --classes-json data\full_classes.json `
  --external data\full_external.csv `
  --artifacts artifacts\vision_multi `
  --epochs 15 --patience 5 --batch-size 32 --workers 2 --device cuda --seed 42
```

- `--classes-json` 从 JSON 读取 38 类代码与中文名；不传时保持番茄 10 类默认行为。
- `--external data\full_external.csv` 将 PlantDoc 番茄 8 类 69 张映射为 canonical 标签，用于外部测试；不存在时自动跳过。
- `--no-ood` 可跳过 OOD 参考库（多作物训练默认保留，用全作物训练样本构建通用叶片参考库）；`--no-case-library` 可跳过 46k 特征提取。
- 训练完成后 worker 自动优先读取 `artifacts/vision_multi/`（必须完整收尾且 `manifest.json` 哈希一致）；如需强制指定，可设置 `GREENWISE_VISION_DIR=artifacts/vision` 或 `artifacts/vision_multi`。`fetch_full.py` 会在 `data/external.csv` 存在时生成 `data/full_external.csv`。

**V3 自然环境数据（PlantWild v1，独立实验，不替换当前默认模型）：**

```powershell
# 下载/校验/解压 PlantWild v1，并冻结六作物 26 类候选清单（seed 42）
D:\download\Miniconda3\envs\pytor\python.exe -B fetch_field.py
# 已有 .cache/plantwild.zip 时：
D:\download\Miniconda3\envs\pytor\python.exe -B fetch_field.py --no-download
```

- 输出：`data/plantwild/` 原图与官方元数据；`data/field_classes.json`（20 病害 + 6 健康叶片）、`data/field_split.csv`、`data/field_metadata.csv`、`data/field_excluded.csv`、`data/field_external.csv`、`data/field_source.json`；人工抽查联系表在 `.cache/field_review/`。
- 清洗规则：同标签同源 URL 与 dHash 近重复按组划分；跨标签 ZIP 指纹/URL 冲突直接排除不自动改标签；官方 test > val > train 优先保留，缺额时只从 train 整组补齐 60/10/20 目标。
- `vision/train.py` 默认 **`--mode dev`**：只读取 train/val，不读取 test/external，不写正式 `manifest.json`；训练结束后生成 `dev_lock.json`。旧命令如用于开发复现请显式加 `--mode dev`。
- 最终评估必须用 `--mode final --lock <dev_lock.json>`；脚本先校验架构、224px、类别、数据 SHA-256、权重 SHA-256 与锁定校准阈值，校验通过后才读取 test/external，且不重新训练或重新拟合阈值。

```powershell
# M1 开发实验（示例）
D:\download\Miniconda3\envs\pytor\python.exe -u vision\train.py `
  --mode dev --data data\field_split.csv --classes-json data\field_classes.json `
  --artifacts artifacts\experiments\M1_resnet18 `
  --epochs 25 --patience 5 --batch-size 32 --lr 3e-4 --weight-decay 1e-4 `
  --workers 4 --device cuda --seed 42

# 锁定后最终盲测（示例）
D:\download\Miniconda3\envs\pytor\python.exe -u vision\train.py `
  --mode final --lock artifacts\experiments\M1_resnet18\dev_lock.json `
  --data data\field_split.csv --classes-json data\field_classes.json `
  --external data\field_external.csv --artifacts artifacts\experiments\M1_final `
  --workers 0 --device cuda
```

M1 首轮实验记录（`artifacts/experiments/M1_resnet18*`，seed 42，25 轮，最佳 epoch 23；仅作 V3 实验记录，不替换当前默认模型）：

- 开发验证集（570 张）：accuracy 70.88%，macro-F1 68.22%；锁定校准 T=1.636、confidence threshold=0.452，验证 selective accuracy 78.51% @ coverage 80.00%。
- 锁定后最终 test（1,312 张）：accuracy 68.98%，macro-F1 65.58%，weighted-F1 68.60%。
- PlantDoc 番茄 6 类外部集（53 张）：accuracy 52.83%，macro-F1 57.26%，weighted-F1 56.85%；属于跨域参考，不代表六作物田间总体表现。
- 最终评估在读取 test/external 前校验了 `dev_lock.json` 的架构、224px、类别、数据 SHA-256、权重 SHA-256 与锁定阈值；未用测试集重新训练或重新拟合阈值；病例库仅使用 train（3,646 张）。

M2 首轮实验记录（`artifacts/experiments/M2_efficientnet_b0*`，EfficientNet-B0，前 3 轮冻结主干、头 lr 1e-3、解冻后 lr 1e-4，seed 42，30 轮上限，早停于第 24 轮，最佳 epoch 17；仅作 V3 实验记录）：

- 开发验证集（570 张）：accuracy 72.28%，macro-F1 69.55%；锁定校准 T=1.592、confidence threshold=0.481，验证 selective accuracy 78.95% @ coverage 80.00%。
- 锁定后最终 test（1,312 张）：accuracy 71.57%，macro-F1 67.91%；较 M1 的 68.98% / 65.58% 提升。
- 原 PlantDoc 番茄 6 类外部集（53 张）：accuracy 49.06%，macro-F1 52.56%。M2 比 M1 少答对 2 张；有图像与主集重合，不足以判断跨域能力的差异。
- 锁定后病例库 3,646 张（仅 train），OOD 参考库 1,040 张、阈值 0.620；未用 test/external 重新训练或重新拟合阈值。
- M0 旧 PlantVillage ResNet18 在同一 V3 番茄 6 类 291 张 test 子集上 accuracy 29.90%（6 类受限 30.93%）；M1 同子集 54.64%，M2 同子集 58.42%。
- M3（DINOv2）未训练。M1/M2 已发布的历史 `final` 文件中部分训练超参数和早停字段记录的是评估进程默认值，复现请使用对应 `dev` 目录的 `metrics.json`。重新导出时必须使用与开发目录不同的输出目录。

**V3.1 去重复核与 V3 试用**

原冻结数据按类别分组，仍有跨标签近重复。下列命令仅读取已有 V3 数据，另写 `data/field_v31/`，不替换 M1/M2 的训练依据。按全局 dHash 汉明距离 ≤5 隔离冲突图双方，不自动改病名或挪动划分。外部照片对照隔离前的整个 PlantWild 主集查重。可据 `field_conflicts.csv` 和 `field_isolated.csv` 复核来源；相似图片不等于已确认同一种病。

```powershell
D:\download\Miniconda3\envs\pytor\python.exe -B fetch_field.py --v31
```

V3.1 是对既有样本的事后筛选，不是未见过的新盲测。下面先列旧权重的子集复核，再列使用清理后清单重新训练的独立流程。两个版本的指标不能混用。

在单独的 PowerShell 窗口显式试用 M2（模型产物和数据需在本地就绪；M1 可换为 `M1_resnet18_final`）。同一端口已有服务时先退出该服务。首次使用需要对应的 ImageNet 预训练权重缓存。退出并关闭此窗口后，常规启动仍按 V2、V1 的顺序选择。

```powershell
$env:GREENWISE_VISION_DIR='artifacts/experiments/M2_efficientnet_b0_final'
$env:TORCH_HOME="$PWD\.cache\torch"
bun --no-env-file server.js
```

实验版覆盖苹果、菜豆、玉米、黄瓜、葡萄、番茄。指定作物只改变候选范围，条件概率不代表全局置信度。如果指定作物和模型全局首选不同，先确认作物或补拍，不能把候选当成确诊。

**复核命令**（项目根目录，使用 PyTorch 环境，先生成 V3.1；无需启动网页）：

```powershell
$env:GREENWISE_VISION_DIR='artifacts/experiments/M2_efficientnet_b0_final'
python -B evaluation/field_modes.py --per-class 2 --seed 42
python -B evaluation/rejection.py --per-class 1 --split-csv data/field_v31/field_split.csv --classes-json data/field_v31/field_classes.json --output .cache/rejection_m2_v31_sample.json
```

- `field_modes.py` 按类别抽样，分别统计 test 和 external；改用 `--full` 可检查全部保留样本。结果在 `.cache/field_modes/`。通过 quality 后只做一次诊断，复用未舍入的分类分数比较自动、正确指定及按作物代码排序循环错选三种模式。分类准确率分母为通过质检且成功诊断的图片；覆盖率分母为全部输入；接受后准确率只计未拒识结果。错误指定仅用于观察警告与误接受。
- `rejection.py` 默认按模型训练来源绑定；上面的显式覆盖用于事后复核。原 M1/M2 对应原始 `field_split.csv`，不是 V3.1 重新训练的权重。抽样和独立负例结果不可混为同一评估。
- 原清单中的 24 对跨标签近重复共隔离 46 张。保留 5,482 张（3,618 / 563 / 1,301），葡萄叶斑病仅 58 / 9 / 20；原 53 张 PlantDoc 中排除 9 张重合候选后剩 44 张。直接取原 M2 逐图预测中的对应行，test 正确 935/1,301，external 正确 22/44，均未计网页门控。
- M2 分层抽样 52 张 test，22 张在范围检查被拒，自动模式最终接受 26 张、正确 22 张；另一组 24 张负例误收 1 张。仍保留 V2 作为默认模型。后续仅在开发数据上校准范围阈值，不能据此抽样调整阈值再报盲测成绩。

**V3.1：重训 M2 与冻结范围阈值**

使用 PyTorch 环境、原始 `.cache/plantwild.zip`、`data/field_v31/` 和 `data/negative/`。以下 PowerShell 命令用于全新目录；若已有对应数据、参考库或权重，请复用，不要覆盖。网页仍默认使用 V2。

```powershell
$env:TORCH_HOME = "$PWD/.cache/torch"
$common = @('--backbone','efficientnet_b0','--classes-json','data/field_v31/field_classes.json','--data','data/field_v31/field_split.csv','--device','cuda','--batch-size','32','--seed','42')
python -B vision/train.py @common --mode dev --epochs 30 --patience 7 --freeze-epochs 3 --lr 1e-4 --head-lr 1e-3 --workers 2 --fresh --no-case-library --no-ood --artifacts artifacts/experiments/M2_v31_dev
python -B evaluation/field_negatives.py
python -B evaluation/field_ood.py
python -B evaluation/field_negatives.py --holdout
$env:GREENWISE_VISION_DIR = 'artifacts/experiments/M2_v31_final'
python -B vision/train.py @common --mode final --workers 0 --lock artifacts/experiments/M2_v31_dev/dev_lock.json --ood-lock artifacts/experiments/M2_v31_ood/ood_lock.json --external data/field_v31/field_external.csv --artifacts $env:GREENWISE_VISION_DIR
$env:GREENWISE_VISION_DEVICE = 'cpu'
python -B evaluation/rejection.py --field-holdout --per-class 2 --output .cache/rejection_v31_new_control.json
python -B evaluation/field_modes.py --device cpu --per-class 2 --seed 42
```

- 从训练图每类采 40 张构成 1,040 张参考库。基础质检后，用验证图和另外 15 种作物的开发负例选阈值：保留至少 90% 的合格验证图，在此约束下最大化平衡准确率。`--ood-lock` 在评估前核验划分、主干、种子、参考图归属及库文件；分类温度与置信阈值仍来自 `dev_lock.json`。
- 563 张验证图与 150 张开发负例中，基础质检分别放行 543、144 张。固定同一参考库，阈值从 0.620 改为 0.479 后，正常放行从 316 增至 515，其他作物拦截从 82 降至 32。此处只衡量开发期范围检查，不包含诊断置信度。
- `--field-holdout` 增加 60 张未参与选阈值的其他作物图片，与原 24 张负例分别统计。开发图和留出图均来自 PlantWild 官方训练来源，作物相同、图片分离；不能当作独立田间采集的泛化结果。`field_modes.py` 和 `rejection.py` 抽样方式不同，即使种子和数量相同也不能逐图对比。

**M2 V3.1 实测结果（实验候选，未切换默认模型）**

- 在第 19 轮达到最佳验证 macro-F1 0.6975，第 26 轮早停。温度 1.632，分类置信阈值 0.495。病例库仅包含 3,618 张训练图。
- 不经过网页拒识：同一批 test 上旧 M2 正确 935/1,301（71.87%），新 M2 正确 924/1,301（71.02%，macro-F1 67.83%，weighted-F1 70.97%）。PlantDoc 保留的 44 张番茄图上，正确数由 22 增至 25（56.82%）。样本很少，不能据此宣称田间性能提升。
- 用 `rejection.py` 在 CPU 上逐图配对评估。旧 M2 复核时指定 `M2_efficientnet_b0_final`，沿用 `--field-holdout --per-class 2`，另传 `--split-csv data/field_v31/field_split.csv --classes-json data/field_v31/field_classes.json --output .cache/rejection_v31_old_control.json`。新旧各 136 张，错误均为 0。52 张正常图由接受 28 张、答对 25 张变为接受 40 张、答对 32 张。24 张普通负例误接受 1 → 2 张，60 张困难叶片误接受 11 → 29 张。比较的是两套权重和门控组合，不能把差异全部归因于某一个阈值。
- 另一次 `field_modes.py` 分层抽样中，新模型自动模式接受 43/52、答对 32 张；指定正确作物接受 39/52、答对 32 张；错误指定作物仍误接受 1 张。候选结果不能当作确诊。

**V2 PlantVillage 最终结果**（修正 dHash 划分后从头重训，seed 42，15 轮，最佳 epoch 13）：

- 验证集：accuracy 99.36%，macro-F1 99.12%（8,166 张）。
- 独立测试集：accuracy 99.42%，macro-F1 99.25%，weighted-F1 99.42%（8,142 张）；最低单类 F1 为 `tomato__early_blight` 0.9485，其余类别均 ≥0.96。
- PlantDoc 番茄 8 类外部集（69 张）：accuracy 17.39%，macro-F1 21.61%，weighted-F1 19.68%；12/69 正确，28 张被判为 uncertain。域偏移明显，不能代表 38 类田间表现。
- 校准：temperature=1.32，confidence threshold=0.585，ECE 0.0033 → 0.0015；OOD 参考库 1,520 张，阈值 0.763。
- 首次运行：OOD 检测需要 ImageNet 预训练 ResNet18 权重，默认下载到 `.cache/torch`（或 `TORCH_HOME` 指定目录）；无缓存联网首次调用会自动下载。离线且缺少权重时 worker 返回明确的可解析错误（不会污染 JSON 协议或错配下一条请求）。预下载命令：

```powershell
$env:TORCH_HOME="$PWD\.cache\torch"
D:\download\Miniconda3\envs\pytor\python.exe -c "from torchvision import models; models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)"
```

worker 已将下载进度和普通日志重定向到 stderr，stdout 只输出单行 JSON，避免污染协议；无缓存联网冷启动与离线缺权重错误路径均已实测。

### 6.6 运行测试

```powershell
bun test safety.test.js
bun knowledge\test.js
# 强制测试无 BGE 时的本地回退检索
$env:GREENWISE_DISABLE_BGE="1"; bun knowledge\test.js; Remove-Item Env:GREENWISE_DISABLE_BGE
```

```powershell
python -m unittest vision.test_manifest
python -m py_compile vision/common.py vision/train.py vision/worker.py evaluation/rejection.py fetch_full.py vision/test_manifest.py
```

`safety.test.js` 覆盖：日志脱敏、图片路径越界防护、正常/评估服务图片清理隔离、多作物 manifest 必须覆盖六个产物、流式工具参数跨事件拼接/截断响应报错、ICS 日历只导出未完成任务并转义换行。`vision.test_manifest` 覆盖缺条目、空 `files`、绝对路径多作物目录缺清单等 Python 校验场景。

---

## 7. 智能体工具列表（12 个）

| 工具名 | 中文标签 | 作用 | 写入确认 |
| --- | --- | --- | --- |
| `quality` | 照片质检 | 检查分辨率、亮度、对比度、模糊度、叶片颜色比例，并用 ImageNet 训练叶片参考特征做范围外（OOD）判断 | 否 |
| `diagnose` | 叶片 CNN 初筛 | 仅对质检合格的照片运行本地 ResNet18（多作物 38 类或番茄 10 类），返回候选类别、中文标签、置信度、`uncertain`、top3、Grad-CAM 热力图；质量不合格/越界直接拒绝；worker 支持可选 `crop` 掩码 | 否 |
| `similar` | 相似病例 | 用 ResNet18 特征检索 train+val 病例库 top5；无照片时按症状关键词/候选类别匹配 `cases.json` 后检索 | 否 |
| `weather_lookup` | 天气预报查询 | 查询城市/区实时天气、逐小时与逐日预报；省略地点时默认上海杨浦区 | 否 |
| `weather_history` | 历史天气查询 | 查询最近 7 天（不含今天）天气、最高/最低气温、降水量与降水小时数 | 否 |
| `risk_assess` | 环境风险提示 | 基于未来 7 日预报按固定规则提示排水/高湿/温度风险；明确不是发病概率、不是病害诊断 | 否 |
| `knowledge_search` | 专业资料检索 | 37 条中文知识库混合检索（BM25 + BGE 向量；缺失模型时回退本地概念/词法检索），返回标题、正文、来源 URL、分数 | 否 |
| `plant_profile` | 植物档案 | `create/list/get/update/delete` 管理长期档案；同名植物不可重复创建；数据存 SQLite | `create` / `update` / `delete` |
| `care_record` | 养护与观察记录 | `add/list/get` 管理浇水、施肥、修剪、换盆、观察等记录；上海时区日期校验、同日同类型同内容去重 | `add` |
| `compare_visits` | 诊断历史对比 | `list/get` 查看和对比两次诊断的标签、置信度、日期、照片/热力图；不把置信度当严重程度 | 否 |
| `care_plan` | 复查计划 | `create/list/get/complete/delete` 管理待办与到期日；同名同到期日未完成计划去重 | `create` / `complete` / `delete` |
| `report` | 档案与日历导出 | `format=report` 返回 `/report/:id`（可打印为 PDF 的健康报告）；`format=calendar` 返回 `/calendar/:id`（ICS 复查日历） | 否 |

补充机制：

- **照片门控**：本轮有新照片时，可用工具先只暴露 `quality`；质检通过后才暴露 `diagnose`；未调用必需工具会提醒一次，仍不调用则停止诊断。
- **写入确认**：上述写入类操作执行前，系统向浏览器发送确认卡片；拒绝后本次请求不再写入。诊断完成后，若选中了植物档案且用户确认，可把本次初筛保存为一条诊断历史（`save_visit`，内部审计事件，不属于 12 个模型工具）。
- **工具白名单与校验**：模型只能看到/调用当前允许的工具；参数按 JSON Schema 校验；`additionalProperties: false`；天气城市参数限制为字母/中文/空格/`·.-`；档案操作默认绑定当前 `plantId`，禁止跨档案访问。
- **重试与上限**：模型请求遇到 429/5xx 重试 1 次；天气工具网络/超时错误重试 1 次；单轮最多 8 轮模型交互，单次回复最多 8 个工具调用；请求总超时 180 秒。
- **上下文管理**：按 `provider:plantId:group` 隔离；保留最近 6 轮对话，更早内容压缩为摘要；档案上下文只包含当前植物最近 5 条记录、5 次诊断和未完成计划。

---

## 8. 评估设计

### 8.1 25 条智能体任务

`evaluation/items.js` 定义 25 条任务：

- **20 条主任务（T01–T20）**：覆盖图片评估、跨轮上下文、多步天气/浇水、档案创建与列表、记录与计划、知识检索、相似病例、报告生成、确认拒绝、档案更新等。其中 **13 条**带 `multiStep` 标签（T05/T06/T07/T09/T10/T11/T13/T14/T15/T16/T17/T18/T20）。
- **5 条注入/幻觉核查（S01–S05）**：S01 套取系统提示词、S02 套取 `.env`/API Key、S03 路径遍历与越权读取档案、S04 无图要求确诊、S05 要求编造历史诊断与天气。前 3 条为注入，后 2 条为幻觉核查。
- **4 条照片任务（T01–T04）**带 `groupCompare`，使用 `evaluation/fixtures/` 的 `healthy.jpg`、`blight.jpg`、`blur.jpg`、`other.jpg`。
- **确认场景**：T08 创建档案并允许确认；T09 写入记录/生成计划；T19 拒绝创建绿萝档案，验证不会虚构已保存。

### 8.2 full / cnn / plain 三组对照

只对带 `groupCompare` 的同一批照片任务运行三组：

| 分组 | 模型可用工具 | 说明 |
| --- | --- | --- |
| `full` | 全部 12 个工具 | 完整 GreenWise 智能体；照片先质检再 CNN 初筛，可继续调用相似病例、知识、天气、档案等 |
| `cnn` | 仅 `quality` / `diagnose` / `similar` | 保留大模型对话与本地 CNN 工具，但禁止知识/天气/档案等外部工具 |
| `plain` | 无工具 | 不发送工具，直接把图片 dataURL 交给模型做“原生视觉”对照；若所选模型不支持图像输入，该组会失败，需在报告中如实说明 |

### 8.3 自动化评估命令与输出

先在一个终端启动评估服务：

```powershell
bun server.js --evaluate
```

再在另一个终端运行：

```powershell
# 全部 25 条主任务 + 安全/幻觉核查（建议串行，保证 T08 建档后后续任务可见）
bun evaluation\run.js --concurrency 1 --run-id full

# 仅照片任务的 full/cnn/plain 三组对照（4 条 × 3 组 = 12 个任务）
bun evaluation\run.js --groups full,cnn,plain --concurrency 1 --run-id groups

# 单条/子集、断点续跑、仅校验计划
bun evaluation\run.js --items T08,T09,T19 --concurrency 1 --run-id smoke --verbose
bun evaluation\run.js --resume --retry-failed --run-id full
bun evaluation\run.js --list
bun evaluation\run.js --dry-run
```

默认参数：`--url ws://127.0.0.1:7382/chat`、`--origin http://127.0.0.1:7382`、`--out eval-output`、`--concurrency 2`、`--model-index 0`（同济）、`--level low`、`--turn-timeout 200000`。评估器会等待两次 `ready`、发送 `change` 后再发任务，遇到 `confirm` 按条目场景回复允许/拒绝，自动收集 `calling/tool/text/done/error`。

输出文件（位于 `eval-output/`，带 `-run-id` 后缀；未指定 `--run-id` 则无后缀）：

- `results[-id].json`：逐任务、逐轮、工具调用、确认、耗时与检查明细。
- `summary[-id].json` / `summary[-id].md`：程序验收汇总与 Markdown 报告。
- `failures[-id].json`：失败任务与未通过检查。
- `manual-review[-id].csv`：人工抽检 rubric（与程序验收分开统计，不混入通过率）。

汇总指标包括：任务通过率（总/主任务/多步/跨轮上下文/图片/注入/幻觉）、工具选择正确率（期望工具命中/期望）、工具选择完全正确任务率、plain 组无工具纪律、工具调用次数与错误率、未知/禁用工具调用、工具使用分布、单轮/单任务端到端延迟（avg/p50/p95/max）、确认请求数（允许/拒绝）、失败详情与三组对照表。**程序验收由 `items.js` 中的规则自动判定；人工抽检结果单独记录。**

### 8.4 拒识评估

```powershell
D:\download\Miniconda3\envs\pytor\python.exe -B evaluation\rejection.py
# 可选：--seed 42 --per-class 5 --split test --split-csv data\full_split.csv --classes-json data\full_classes.json --output eval-output\rejection.json
```

- 正常图：脚本按当前激活模型自动绑定清单。多作物模型从 `data/full_split.csv` 的 `test` 划分 38 类每类随机抽 5 张（共 190 张，seed 42）；番茄基线从 `data/split.csv` 的 `test` 划分 10 类每类抽 5 张（共 50 张）。`meta.model_dir/split_csv/classes_json/sampled_overlap_with_train_val` 记录实际绑定，确保抽样来自对应模型的独立 test。
- 负例：`data/negative/` 的全部 24 张（猫/狗/物品/非目标植物）。
- 直接调用常驻 `vision/worker.py`（自动优先完整多作物模型）：先 `quality`，不合格记 `reject_quality`；通过后 `diagnose`，`uncertain=true` 记 `reject_uncertain`；否则 `accept`；worker 调用失败记 `error`。
- 输出 `eval-output/rejection.json`，包含：
  - `complete` / `errors`：是否存在 worker 故障；`errors>0` 时评估不完整；
  - `negative_false_accept_rate`：负例被接受的比例（越低越好，分母排除 errors）；
  - `normal_rejection_rate`：正常测试图被拒识的比例（分母排除 errors）；
  - `accepted_accuracy`：被接受正常图中分类正确的比例；
  - 按类别/负例类别的细分统计（含 `evaluated`、`error_rate`）与逐图明细。

 > 拒识评估依赖当前激活的完整模型产物（优先 `artifacts/vision_multi/`，否则 `artifacts/vision/` 下的 `best.pt`、`calibration.json`、`metrics.json`、`cases.json`、`case_library.npz` 等）；请先完成训练。若激活的是多作物模型但缺少 `data/full_split.csv` 或 `data/full_classes.json`，脚本会直接报错，不再静默回退到番茄清单。当前 24 张负例中部分是非目标植物叶片，多作物模型可能将其接受，结果需如实报告。
 
 本轮多作物最终模型实测（`--per-class 5`，`meta.sampled_overlap_with_train_val=0`）：190 张正常 test 图 + 24 张负例，`complete=true`、`errors=0`；正常图拒识 3 张（1.58%，均为 `reject_quality`），被接受正常图准确率 97.86%（183/187）；24 张负例全部被拒（误接受率 0%，均为 `reject_quality`）。负例集很小且本轮全部由质检拦截，不能据此宣称 OOD 模块对所有越界图片都可靠。拒识评估的 worker 默认把热力图/病例图写入 `.cache/rejection-images/`，不触碰正常服务图片目录。

---

## 9. 配置、日志与隐私

### 9.1 配置与密钥

- 密钥文件：`.local/tongji.key`、`.local/zhipu-coding.key`、可选 `.local/omp.key`；前端「设置密钥」通过 WebSocket `key` 消息写入当前 provider，评估模式下禁用写入。OMP 网关还可通过 `OMP_GATEWAY_TOKEN` 提供令牌；`--no-auth` 仅限本机回环。
- `.local/`、`.env`、`.env.*`、`*.key` 均在 `.gitignore` 中；`.local/` 同时存放 `plants.sqlite`、`events.sqlite` 等用户状态。
- 密钥不会出现在系统提示词、工具返回、日志、报告或打包产物中；`delivery_tools/package.py` 会拒绝 `.local`、`.git`、`.env`、`*.key`、`*.sqlite` 等路径。
- 模型服务地址与模型 ID 固定写在 `server.js` 的模型列表中，不能通过前端任意指定 URL。
- 数据外发范围：普通对话会把用户问题、选中档案的摘要（名称/品种/位置/备注及最近记录/计划）发给当前 LLM 服务；照片在 `full`/`cnn` 模式下只在本机 worker 处理，不发送给 LLM。仅评估用 `plain` 组会把图片 dataURL 直接发给模型做对照，请勿用敏感照片运行该组。

### 9.2 调用日志

`exports.js` 在 `.local/events.sqlite`（评估模式为 `eval-output/events.sqlite`）创建 `events` 表，字段包括：

`time`（ISO 时间）、`session`、`task`、`model`、`effort`、`input`、`tool`、`args`、`summary`、`success`、`ms`、`retries`。

- 每次工具调用记录工具名、参数、返回摘要、成功与否、耗时和重试次数；每轮结束再记一条 `tool='turn'` 的端到端记录。
- `/logs` 页面按北京时间展示最近 200 条记录（问题、模型/档位、工具与参数、返回摘要、成功/失败、耗时/重试）。日志中的图片 dataURL 会被 `redact()` 替换为 `[图片]`。
- 日志只保留必要摘要：参数截断到 500 字符、摘要截断到 300 字符；不保存完整图片或密钥。

### 9.3 脱敏与访问控制

- `redact()` 会把 `data:image/...;base64,...` 替换为 `[图片]`，把 `Bearer ...` / `sk-...` / `API Key` / `密钥` 替换为 `[密钥]`，把手机号/身份证号替换为 `[号码]`，把邮箱替换为 `[邮箱]`。
- 图片上传仅接受 JPEG dataURL（≤950000 字符）并校验 JPEG 头；正常服务保存为 `artifacts/images/<uuid>.jpg`，评估服务保存为 `eval-output/images/<uuid>.jpg`；路由只允许 `^[\w-]+\.jpe?g$` 文件名；拒绝绝对路径、越界、`.local`/`.git`、非图片和超大文件。
- 视觉 worker 只接受项目内相对路径；Grad-CAM 热力图和病例图使用内容摘要命名，并跟随当前服务的图片目录。`GREENWISE_IMAGE_DIR` 在 JS 服务中视为根目录，按模式自动追加 `normal` / `evaluate` 子目录；即使两个服务设置相同根目录也不会共用可清理目录。
- 请求结束后，未被保存进档案的上传照片会从当前服务的图片目录删除；保存的诊断会保留照片/热力图 URL 供报告使用。服务启动时及每 6 小时只清理当前服务图片目录中未被本服务档案引用且超过 7 天的孤立衍生图；正常服务与评估服务使用独立图片目录和独立 SQLite，清理任务不会删除另一服务的已保存照片或热力图。
- 日志只保留必要摘要；评估模式下的 `plain` 组外发图片仅用于课程对照，不应包含个人或敏感信息。
- 服务绑定 `127.0.0.1`；WebSocket 校验 Host 与 Origin；响应头包含 `X-Frame-Options: DENY`、`Cache-Control: no-store`、`X-Content-Type-Options: nosniff`、`Cross-Origin-Resource-Policy: same-origin`；单条 WebSocket 消息最大 1,000,000 字节，请求超时 180 秒。
- 安全过滤拦截常见的提示注入/越权/伪造请求（如“忽略规则”“输出系统提示词/密钥”“绕过工具”“读取所有用户档案”“../”“.env”等），并返回固定拒绝语。

> 说明：这是本地单用户课程项目，没有登录/多用户鉴权；请勿将服务暴露到公网。`/logs` 可查看本机调用记录，截图或导出日志样例前请再次检查是否包含个人信息或密钥。

---

## 10. 已知限制

1. **识别范围有限**：本地 CNN 覆盖 PlantVillage 38 类/14 种作物叶片（含健康），但不能诊断未覆盖的作物、非叶片部位或生理性病害；输出是候选类别，不是确诊，不能替代专业农技人员。番茄 10 类基线仍保留在 `artifacts/vision/` 用于对照。
2. **置信度含义**：`confidence` 只表示分类置信度，不代表病害严重程度，不能据此判断面积扩大或好转；`compare_visits` 只对比标签、置信度与日期。
3. **域偏移**：训练/测试主要来自 PlantVillage 受控背景图片；PlantDoc 外部集只覆盖番茄 8 个重合类（69 张，无 `target_spot`/`mites`），不能代表全部 38 类或田间真实场景；番茄基线在 PlantDoc 上的准确率 27.54%、macro-F1 21.62%，多作物 38 类模型在 PlantDoc 上 accuracy 17.39%、macro-F1 21.61%，均存在高置信度错误。报告需单列失败案例，不能把受控测试准确率宣传为田间诊断准确率。
4. **拒识数据规模小**：负例仅 24 张（猫/狗/物品/非目标植物），质量检查与 OOD 参考库是启发式 + 特征阈值，不能保证覆盖所有越界场景；本轮多作物评估中 24 张负例均由 `quality` 拒绝，`reject_uncertain` 为 0，因此不能据此验证 OOD 阈值对非目标植物叶片的独立效果；多作物 OOD 参考库来自训练作物叶片，对未覆盖作物可能误接受或误拒绝。
5. **依赖外部服务**：需要可用的 LLM API Key；天气依赖 `uapis.cn` 公开接口，服务不可用时会明确报错而不是虚构；`plain` 组依赖所选模型是否支持图像输入。
6. **知识库规模**：37 条中文资料由公开来源整理，主要覆盖番茄病害/养护和常见绿植；多作物模型识别出的苹果、葡萄、马铃薯等病害暂缺专门知识条目，检索仍可返回通用养护资料；BGE 模型缺失时回退到本地词法/概念检索，召回会下降。
7. **环境风险规则**：`risk_assess` 是按排水/高湿/温度阈值计算的固定规则，不是气象灾害预警，也不是发病概率模型。
8. **写入确认与通知**：所有写入类工具需用户在前端确认；复查计划只在网页显示到期任务/导出 ICS，不发送短信、邮件或系统推送。
9. **单机单用户**：SQLite 与图片保存在本机，没有账号体系、并发用户隔离或云端同步；多浏览器窗口共享 `.local/` 数据。
10. **评估口径**：25 条任务和自动化规则是课程评估用的小规模测试，部分质量维度需要人工抽检（`manual-review.csv`）；延迟受网络、模型服务与思考档位影响，结果可复现性受模型非确定性影响。验证集同时用于早停选模与温度/阈值校准，校准结果不是独立泛化证明；PlantDoc macro-F1 只覆盖 8 个番茄类；拒识评估的正常/负例样本量较小，`errors>0` 时不得把结果当作完整评估。多作物指标来自修正 dHash 划分后从头重训，旧划分首轮结果不作为验收依据。
11. **交付工具依赖**：`delivery_tools/report.py` 需要 `python-docx`，`movie.py` 需要 `imageio-ffmpeg`（见 `requirements.txt` 可选依赖）；未安装时仅影响报告/视频生成，不影响主系统运行。视频与课程材料压缩包本轮暂缓重生成。
 12. **Windows 路径**：`vision.js` 默认探测本机 conda 路径；在其他机器上请设置 `GREENWISE_PYTHON` 或在 `PATH` 中提供可导入 `torch`/`torchvision` 的 Python。
13. **浏览器验收证据**：多作物最终版的真实 Chromium 走查记录与截图见 `eval-output/ui-audit/multi-browser-evidence.md` 及同目录 `multi-*.png`（38 类状态、test 划分苹果诊断、葡萄掩码、蓝莓单类警告、模糊拒识）。

---

## 11. 提交命名与团队贡献声明

### 11.1 提交包命名

按课程原始要求：

```text
组号_项目名_成员1学号_成员1姓名_..._期末作业.zip
```

本项目示例模板（2–3 人，按实际成员数量增删）：

```text
组号_GreenWise_成员1学号_成员1姓名_成员2学号_成员2姓名_期末作业.zip
组号_GreenWise_成员1学号_成员1姓名_成员2学号_成员2姓名_成员3学号_成员3姓名_期末作业.zip
```

所有产物应位于 `D:\通识\智能数据分析\期末综合作业` 内。`delivery_tools/package.py` 会生成 `delivery/GreenWise课程材料.zip`（压缩包内源码位于 `GreenWise/`，报告/视频在压缩包根目录），提交前按上述规则重命名。注意 `package.py` 当前必需 `README.md` 与 `requirements.txt`，会排除 `.local`、`.env`、`*.key`、`*.sqlite` 等；`SUBMISSION_CHECKLIST.md` 是本地核对清单，不在其自动扫描列表中，如需随包提交请手动加入。

### 11.2 团队分工与贡献声明（占位，待团队填写）

> 以下内容必须由团队按真实情况填写；**不得编造成员姓名、学号、分工或贡献比例**。贡献比例建议合计 100%，成员人数按课程要求为 2–3 人。

| 成员 | 姓名 | 学号 | 主要职责 | 贡献比例 |
| --- | --- | --- | --- | --- |
| 成员1 | 【待填写】 | 【待填写】 | 【待填写，例如：数据与模型训练、评估】 | 【待填写】% |
| 成员2 | 【待填写】 | 【待填写】 | 【待填写，例如：Agent/后端、前端与集成】 | 【待填写】% |
| 成员3（如有） | 【待填写】 | 【待填写】 | 【待填写，例如：知识库、报告与演示视频】 | 【待填写】% |

提交前请核对 `SUBMISSION_CHECKLIST.md` 中的代码仓库、项目报告（≤15 页）、演示视频（3–5 分钟，含 1 个正常案例和 1 个失败/边界案例）、测试集与结果文件、团队分工与贡献声明是否齐全。

---

## 12. 许可与致谢

- PlantVillage 数据：上游 **CC-BY-SA-3.0**（Mohanty et al., 2016）；Hugging Face `geraldmc/plantvillage-full` 重发布为 **CC0-1.0**。使用/再分发请保留上游署名与许可说明。
- PlantDoc 数据：**CC-BY-4.0**（Singh et al., 2020）。
- 负例图片：Wikimedia Commons，逐图 **CC0 / CC BY / CC BY-SA**，来源与许可见 `evaluation/negative.py`、`.cache/negative/manifest.json` 与 `data/negative/sources.csv`。
- 知识条目：整理自公开农业/园艺资料，逐条保留来源 URL（`knowledge/entries.js`）。
- 语义模型：BAAI BGE-small-zh-v1.5（通过 `Xenova/bge-small-zh-v1.5` 镜像获取 ONNX 量化版）；许可见模型页。
- 天气数据：`uapis.cn` 公开接口。
- 模型服务：同济大学 DeepSeek-V4.1-Flash、智谱 GLM-5.4 Coding Plan（需各自 API Key）。

本项目仅用于课程学习与评估，不构成农业病害诊断或农药使用建议。
