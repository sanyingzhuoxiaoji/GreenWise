# GreenWise 提交前核对清单

> 依据 `期末综合作业/原始要求.txt` 与本项目真实实现整理。  
> 本清单中的 `[ ]` 需由团队/主流程按**实际运行结果**勾选；未完成或未验证的项目不要勾选。本文档不代替验收，也不预填任何成员姓名、学号或贡献比例。

---

## 0. 提交信息（待团队填写）

| 项目 | 内容 |
| --- | --- |
| 组号 | 【待填写】 |
| 项目名 | GreenWise |
| 成员人数 | 【2 或 3，待填写】 |
| 提交包名 | `组号_GreenWise_成员1学号_成员1姓名_..._期末作业.zip` |
| 提交位置 | `D:\通识\智能数据分析\期末综合作业` 内 |

---

## 1. 提交包命名与目录

原始要求命名格式：

```text
组号_项目名_成员1学号_成员1姓名_..._期末作业.zip
```

本项目模板（按实际成员数增删）：

```text
组号_GreenWise_成员1学号_成员1姓名_成员2学号_成员2姓名_期末作业.zip
组号_GreenWise_成员1学号_成员1姓名_成员2学号_成员2姓名_成员3学号_成员3姓名_期末作业.zip
```

- [ ] 所有项目产物均位于 `D:\通识\智能数据分析\期末综合作业` 内。
- [ ] 压缩包按上述规则命名（不是仅 `GreenWise课程材料.zip`）。
- [ ] 压缩包内源码位于 `GreenWise/`，报告与演示视频位于压缩包根目录（`package.py` 约定）。
- [ ] 解压后按 README 命令可运行，不依赖作者机器上的 `.local/` 或 `.cache/` 私有状态。
- [ ] 不包含 `.local/`、`.env`、`*.key`、`*.sqlite*`、`.git/`、个人缓存或未脱敏日志。

---

## 2. 提交内容核对

### 2.1 代码仓库与运行脚本

- [ ] `README.md`（项目简介、架构流程、目录说明、数据来源与许可、环境、安装/运行、12 工具、密钥、评估、日志隐私、已知限制、提交命名/贡献声明占位）。
- [ ] `requirements.txt`（Python 依赖；Bun 侧无 npm 依赖）。
- [ ] `.gitignore`（已忽略 `.local/`、`.env`、`.env.*`、`data/`、`artifacts/`、`.cache/`、`eval-output/`、`delivery/`、`*.sqlite*`、`*.pt`、`*.onnx`、`*.key` 等）。
- [ ] `start.cmd`、`server.js`、`agent.js`、`chat.js`、`keys.js`、`environment.js`、`weather.js`、`memory.js`、`exports.js`、`vision.js`。
- [ ] `index.html`、`app.css`、`app.js`。
- [ ] `safety.test.js`、`fetch_data.py`。
- [ ] `knowledge/`（`entries.js`、`search.js`、`embed.py`、`fetch-model.mjs`、`build.js`、`test.js`）。
- [ ] `vision/`（`common.py`、`train.py`、`worker.py`、`__init__.py`）。
- [ ] `evaluation/`（`items.js`、`run.js`、`negative.py`、`rejection.py`）。
- [ ] `delivery_tools/`（`report.py`、`movie.py`、`package.py`）。
- [ ] `SUBMISSION_CHECKLIST.md`（本文件；注意 `package.py` 当前不自动打包此文件，如需随包提交请手动加入）。

### 2.2 数据说明与数据来源

- [ ] `data/source.json`：记录 PlantVillage 来源、HF revision、上游 commit、许可（HF CC0-1.0 重发布 / 上游 CC-BY-SA-3.0）、分组与划分、PlantDoc 外部集映射与排除原因。
- [ ] `data/split.csv`：18,160 行数据 + 表头；train 12,707 / val 2,732 / test 2,721；seed 42；按叶片组 70/15/15；跨 split 泄漏组 0。
- [ ] `data/metadata.csv`：逐图来源、leaf_id/group_id、MD5、dHash 等。
- [ ] `data/external.csv`：PlantDoc 8 个重合类共 69 张（无 `target_spot`/`mites`，原因已记录）。
- [ ] `data/negative/sources.csv`：24 张 Wikimedia Commons 负例的路径、类别、来源页；逐图许可在 `evaluation/negative.py` / `.cache/negative/manifest.json`。
- [ ] README/报告保留 PlantVillage 上游 **CC-BY-SA-3.0** 署名、PlantDoc **CC-BY-4.0** 署名、Wikimedia 逐图许可与来源链接。
- [ ] 原始图片（`data/tomato/`、`data/plantdoc/`、`data/negative/`）体积较大且被 gitignore；确认提交方式（由 `package.py` 打包清单或 README 下载脚本复现）。

### 2.3 模型权重、训练脚本与知识库模型

- [ ] `artifacts/vision/best.pt`（worker 固定读取的权重）已生成；未训练时 README 已说明不会伪造诊断。
- [ ] `artifacts/vision/case_library.npz`、`cases.json`（相似病例）。
- [ ] `artifacts/vision/ood_reference.npz`、`calibration.json`（范围外参考与校准阈值）。
- [ ] `artifacts/vision/metrics.json`、`per_class_f1.csv`、`confusion_matrix.png`、`confusion_matrix_val.png`、`confusion_matrix_external.png`、`training_curve.png`、`calibration_curve.png`、`label_map.json`、`test_predictions.csv`、`external_predictions.csv`。
- [ ] 训练脚本 `vision/train.py` 可复现：seed 42、ImageNet ResNet18、224px、batch 32、AMP、类别加权 CE、AdamW + CosineAnnealingLR、早停、GPU 温度 90°C 保护与 `last.pt` 续训。
- [ ] 知识库模型可下载：`bun knowledge/fetch-model.mjs` 将 BGE-small-zh ONNX 量化模型下载到 `.cache/bge-small-zh`；`bun knowledge/build.js` 生成 `artifacts/knowledge/doc-vectors.json`、`manifest.json`。
- [ ] 无 BGE 模型时检索自动回退到 BM25 + 本地概念/词法检索（`GREENWISE_DISABLE_BGE=1` 可验证）。

### 2.4 日志样例（可选，但建议提供脱敏样例）

- [ ] 从 `/logs` 截图或导出脱敏后的调用记录样例，包含时间、用户输入、工具名、参数、输出摘要、是否成功、耗时/重试。
- [ ] 日志样例已脱敏：无 API Key、无 `.local/` 路径、无手机号/身份证/邮箱、无完整图片 base64。
- [ ] 不直接提交 `.local/events.sqlite` 或含个人数据的 `.local/plants.sqlite`；`package.py` 会排除 SQLite。
- [ ] 若需日志样例文件，建议另存为脱敏文本/CSV/截图，并在 README 或报告中注明来源。

### 2.5 测试任务清单与结果

- [ ] 测试任务清单：`evaluation/items.js`（25 条 = 20 主任务 T01–T20 + 5 安全/幻觉核查 S01–S05；13 条 `multiStep`；T01–T04 带 `groupCompare`；T08/T09/T19 含确认场景）。
- [ ] 完整评估结果：`eval-output/results-full.json`、`summary-full.json`、`summary-full.md`、`failures-full.json`、`manual-review-full.csv`（文件名中的 `full` 为 `--run-id`）。
- [ ] 照片任务三组对照结果：`--groups full,cnn,plain --run-id groups` 生成的结果文件（4 条照片任务 × 3 组 = 12 个任务）。
- [ ] 拒识评估结果：`eval-output/rejection.json`（正常测试每类抽 5 张共 50 张 + 全部 24 张负例；指标含负例误接收率、正常图拒识率、通过后准确率）。
- [ ] 失败案例已保留在 `failures-*.json`，并在报告/演示视频中选取真实失败或边界案例说明。
- [ ] 人工抽检 `manual-review-*.csv` 已按 rubric 填写（若报告引用人工抽检结论）；未填写时报告只引用程序验收结果。

### 2.6 项目报告（≤15 页）

- [ ] 报告文件已生成（例如 `delivery/GreenWise项目报告.docx`，可另导出 PDF）。
- [ ] 页数不超过 **15 页**。
- [ ] 包含：问题定义与场景、数据来源与许可、技术路线选择理由（深度学习 + 大模型/智能体）、系统架构、实验指标与评估结果（25 任务、full/cnn/plain、拒识、失败案例）、局限与改进。
- [ ] 报告中的数字与 `eval-output/`、`artifacts/vision/` 实际结果一致，不编造指标。
- [ ] 报告包含团队分工与贡献声明（或与单独声明文件一致）。

### 2.7 演示视频（3–5 分钟）

- [ ] 视频时长 **3–5 分钟**，可正常播放。
- [ ] 包含 **1 个正常案例**：如照片诊断 → 质检 → CNN 初筛/热力图 → 相似病例/知识引用 → 养护建议。
- [ ] 包含 **1 个失败/边界案例**：如模糊照片被要求重拍、非番茄照片被拒识、无图请求确诊被拒绝、确认卡片被取消后未写入，或 `plain` 组无工具对照的限制。
- [ ] 展示完整流程：自然语言输入 → 智能体规划 → 工具调用 → 返回结果 → 日志记录。
- [ ] 视频/截图中无 API Key、`.local/` 密钥内容、个人信息；测试档案名称可公开。

### 2.8 团队分工与贡献声明

> 必须由团队按真实情况填写；**不得编造姓名、学号、职责或比例**。建议 2–3 人，贡献比例合计 100%。

| 成员 | 姓名 | 学号 | 主要职责 | 贡献比例 |
| --- | --- | --- | --- | --- |
| 成员1 | 【待填写】 | 【待填写】 | 【待填写】 | 【待填写】% |
| 成员2 | 【待填写】 | 【待填写】 | 【待填写】 | 【待填写】% |
| 成员3（如有） | 【待填写】 | 【待填写】 | 【待填写】 | 【待填写】% |
| 合计 | — | — | — | 【应为 100%】 |

- [ ] 每位成员的职责、贡献比例已确认并签字/署名。
- [ ] 报告、README 或单独声明文件中的分工信息一致。

---

## 3. 环境与可复现性核对

- [ ] 运行环境已注明：Windows 11 x64；Bun 1.5（本机实测 1.4.3，兼容）；Python 3.10.20（conda 环境 `pytor`）；PyTorch 2.10.0+cu128 / torchvision 0.25.0+cu128；NVIDIA GeForce RTX 5060 Laptop GPU。
- [ ] 随机种子固定 **42**（数据划分、训练、拒识抽样）。
- [ ] 运行命令已写入 README：`start.cmd`、`bun server.js`、`bun server.js --evaluate`、`vision/train.py`、`knowledge/fetch-model.mjs`、`evaluation/run.js`、`evaluation/rejection.py`。
- [ ] 模型/数据/知识库缓存均位于项目 `.cache/` 或项目目录内，不写系统目录。
- [ ] 明确需要网络的功能：LLM API、`uapis.cn` 天气、首次数据下载、BGE 模型下载；离线时知识检索回退、天气/LLM 明确报错。
- [ ] 明确需要 API Key：同济 `DeepSeek-V4.1-Flash` 或智谱 `glm-5.4`；密钥仅存 `.local/<provider>.key`。

---

## 4. 提交前命令核对（按实际输出勾选）

在项目根目录执行：

```powershell
cd D:\通识\智能数据分析\期末综合作业\GreenWise
```

### 4.1 基础测试与数据检查

```powershell
# 安全/边界测试（4 条）
bun test safety.test.js

# 知识库检索测试（可选：强制回退）
bun knowledge\test.js
$env:GREENWISE_DISABLE_BGE="1"; bun knowledge\test.js; Remove-Item Env:GREENWISE_DISABLE_BGE

# 数据规模检查（预期 split.csv 18161 行含表头；external.csv 70 行含表头；negative/sources.csv 25 行含表头）
(Get-Content data\split.csv | Measure-Object -Line).Lines
(Get-Content data\external.csv | Measure-Object -Line).Lines
(Get-Content data\negative\sources.csv | Measure-Object -Line).Lines

# 检查训练产物是否齐全（按实际输出核对）
Get-ChildItem artifacts\vision | Select-Object Name,Length
```

- [ ] `bun test safety.test.js` 全部通过。
- [ ] `bun knowledge\test.js` 通过（BGE 模式与回退模式均按预期）。
- [ ] 数据行数、训练产物与报告一致。

### 4.2 启动网页与浏览器走查

```powershell
.\start.cmd
# 或
bun server.js
```

打开 `http://127.0.0.1:7381/`，逐项走查：

- [ ] 模型/思考档位下拉、密钥状态、视觉状态（“本地 CNN 已就绪”/未就绪提示）正常。
- [ ] 文本提问可流式返回；工具卡片显示调用/参数/耗时/失败态；`/logs` 可看到脱敏记录。
- [ ] 上传 `healthy` / `blight` / `blur` / `other` 样图：分别验证质检、CNN 诊断、热力图、相似病例、知识引用、拒识/重拍提示。
- [ ] 创建档案/写入记录/生成计划/标记完成/删除等写入操作弹出确认卡片；允许后生效，取消后不写入。
- [ ] 档案侧栏、到期任务、报告 `/report/:id`（可打印 PDF）、日历 `/calendar/:id`（ICS）正常。
- [ ] 停止生成、新对话、移动端/窄屏布局、模型切换后的线程隔离正常。
- [ ] 无权重时上传照片不会伪造诊断，而是明确提示未训练。

### 4.3 训练与拒识评估

```powershell
# 训练（如尚未完成；已训练可直接核对产物）
D:\download\Miniconda3\envs\pytor\python.exe -u vision\train.py `
  --epochs 25 --patience 5 --batch-size 32 --workers 2 --device cuda --seed 42

# 拒识评估（需先有 best.pt / calibration.json / ood_reference.npz）
D:\download\Miniconda3\envs\pytor\python.exe -B evaluation\rejection.py
```

- [ ] `artifacts/vision/best.pt`、`metrics.json`、`calibration.json`、`cases.json`、`case_library.npz`、`ood_reference.npz` 均存在且非空。
- [ ] `metrics.json` 中 train/val/test/external 数据计数、指标与报告一致。
- [ ] `eval-output/rejection.json` 已生成，包含负例误接收率、正常图拒识率、通过后准确率与逐类统计。

### 4.4 智能体评估

```powershell
# 终端 A：独立评估服务（127.0.0.1:7382，使用 eval-output/）
bun server.js --evaluate

# 终端 B：完整 25 条（建议串行；如重跑全量，先确认/清理 eval-output 旧数据库）
bun evaluation\run.js --concurrency 1 --run-id full

# 照片任务 full/cnn/plain 三组对照
bun evaluation\run.js --groups full,cnn,plain --concurrency 1 --run-id groups
```

- [ ] 评估前已确认 `.local/` 中存在可用 API Key；评估模式会读取但禁止通过 WS 修改密钥。
- [ ] 如重跑全量，已处理 `eval-output/plants.sqlite` 旧测试档案，避免影响建档/档案任务。
- [ ] `eval-output/summary-full.md` / `summary-full.json` 已生成，包含任务通过率、工具选择正确率、延迟、失败案例、注入/幻觉核查结果。
- [ ] `eval-output/summary-groups.md` 已生成，包含 T01–T04 的 `full/cnn/plain` 对照。
- [ ] 失败任务与边界结果已如实记录，报告/视频引用的是本次真实运行结果。

### 4.5 交付物生成与打包（可选/按团队安排）

```powershell
# 如尚未安装交付工具依赖
D:\download\Miniconda3\envs\pytor\python.exe -m pip install python-docx imageio-ffmpeg

# 需先准备 delivery/report.json 与 delivery/scenes.json（及截图素材）
D:\download\Miniconda3\envs\pytor\python.exe delivery_tools\report.py
D:\download\Miniconda3\envs\pytor\python.exe delivery_tools\movie.py

# 白名单打包（会要求 README.md、requirements.txt 等必需文件存在；自动排除 .local/密钥/SQLite）
D:\download\Miniconda3\envs\pytor\python.exe delivery_tools\package.py
```

- [ ] `delivery/GreenWise项目报告.docx` 已生成且 ≤15 页。
- [ ] `delivery/GreenWise演示.mp4` 已生成且 3–5 分钟。
- [ ] `delivery/GreenWise课程材料.zip` 已生成，并通过 `package.py` 的禁止文件校验。
- [ ] 压缩包已按第 1 节规则重命名。

---

## 5. 安全、隐私与仓库卫生核对

```powershell
# 工作区状态（提交前确认没有意外纳入的数据/密钥/缓存）
git status --short

# 忽略规则抽查（应输出匹配的 .gitignore 规则）
git check-ignore -v .local\tongji.key .env data\split.csv artifacts\vision\best.pt eval-output\plants.sqlite

# 检查压缩包内是否含禁止文件（示例；按实际 zip 文件名替换）
tar -tf delivery\GreenWise课程材料.zip | Select-String -Pattern '\.local/|\.env|\.key|\.sqlite|\.git/'
```

- [ ] `git status --short` 中没有 `.local/`、`.env`、`*.key`、`*.sqlite*`、`data/`、`artifacts/`、`.cache/`、`eval-output/`、`delivery/`、`HANDOFF.md`。
- [ ] `git check-ignore` 确认 `.local/`、`.env`、`data/`、`artifacts/` 等已被忽略。
- [ ] 压缩包内无 `.local/`、`.env`、`.key`、`.sqlite*`、`.git/`。
- [ ] 报告、视频、截图、日志样例中没有 API Key、手机号、身份证、邮箱、`.local/` 路径等敏感信息。
- [ ] 演示/截图使用的测试档案与日志已检查，必要时清理 `.local/plants.sqlite` 中的测试数据（不要删除真实需要的材料）。
- [ ] 没有把 `HANDOFF.md`（内部交接说明）当作课程材料提交。
- [ ] 没有把 `.cache/` 中下载的模型/临时文件误打包；知识库模型由 `bun knowledge/fetch-model.mjs` 复现。

---

## 6. 已知限制（报告/答辩中如实说明）

- 本地 CNN 仅覆盖番茄叶片 10 类，输出是候选而非确诊；置信度不代表病害严重程度。
- PlantVillage 以受控背景为主；PlantDoc 外部集仅 8 个重合类、69 张，且无 `target_spot`/`mites`，存在域偏移。
- 负例仅 24 张；质量检查与 OOD 参考库是启发式 + 特征阈值，不能保证覆盖所有越界图片。
- 依赖 LLM API Key 与 `uapis.cn` 天气接口；`plain` 组依赖模型是否支持图像输入。
- 知识库 37 条，BGE 缺失时回退本地检索；不提供农药剂量，不替代专业农技诊断。
- 单机单用户、本地 SQLite、无登录鉴权；复查计划仅网页到期列表/ICS，不发送外部通知。
- 评估为 25 条课程任务 + 程序规则/人工抽检，延迟受网络与模型服务影响。

---

## 7. 最终签署

| 核对项 | 负责人 | 日期 | 备注 |
| --- | --- | --- | --- |
| 代码/数据/模型产物 | 【待填写】 | 【待填写】 | |
| 智能体评估与拒识评估 | 【待填写】 | 【待填写】 | |
| 项目报告（≤15 页） | 【待填写】 | 【待填写】 | |
| 演示视频（3–5 分钟） | 【待填写】 | 【待填写】 | |
| 打包命名与隐私检查 | 【待填写】 | 【待填写】 | |
