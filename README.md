# Complaint Handoff Workbench（银行投诉交接工作台）

课程 PoC：员工在一个收件箱里逐条处理投诉（New 粘贴一条，或 Import 从数据集导入）。每条案件分两步：

1. **确认分流**：**Laya**（本地 `POST /predict`）预填接收团队、紧急度、是否业务升级；Laya 弃答的字段留空并加描边，员工填完才能点 **Confirm routing**。
2. **审草稿并交接**：确认分流后，**生成模型**（默认 OpenAI Responses API + Structured Outputs）在后台按员工确认的分流起草内部交接单，员工同时去处理下一条；草稿到了进入 Review，员工修改后点 **Hand off**。

收件箱分 Routing / Review / Handed off 三组，组内按 升级=Yes → Critical → High → Medium → Low → 先到先处理 排序。每一步都记在本机 SQLite 的 `events` 表里，案件页底部显示为时间线。

## 目录

| 路径 | 作用 |
| --- | --- |
| `app.py` | Streamlit 页面：收件箱 + 案件页（确认分流 → 审草稿 → 交接、时间线、Details） |
| `workbench/drafting.py` | 后台起草线程池：确认分流后排队起草，调用与之前相同（`generate_handoff` + 规则检查） |
| `workbench/timeline.py` | 把 `events` 表变成案件时间线 |
| `workbench/taxonomy.py` | 标签表（课程数据集信用卡范围的 11 个 `routing_destination`，`urgency_level` 4 级，`escalation_required` Yes/No）、Laya 问题、各团队演示指引 |
| `workbench/laya_client.py` | Laya 请求与解析；弃答 / route=review / 置信度低于阈值 → “需人工决定” |
| `workbench/handoff.py` | `generate_handoff(complaint, triage, guidance)`；两个后端：`openai-responses` 与 `chat-completions`（DGX 上的 Qwen 可直接接） |
| `workbench/rules.py` | 规则检查：金额保留、无新增金额、时间保留、“发现日≠交易日”、禁止声称已退款/冻结/确认欺诈/完成调查、追问不重复 |
| `workbench/store.py` | SQLite：`runs`（原文、Laya 原始响应与解析、`stage`、确认的分流、最终版、耗时）、`drafts`（每次草稿尝试）和 `events`（时间线）。旧数据库启动时自动加列；没有 `stage` 的旧记录保留但不进收件箱 |
| `scripts/` | Laya 安装/启动、App 启动、Laya 在 Development 集上的评测 |
| `tests/` | 离线单元测试（无网络、无模型调用） |

## 设计决定

- **标签**用课程数据集原有类别，便于算准确率。范围按项目既定的“信用卡投诉”，取 Development 集中 `product == "Credit card"` 出现的 11 个接收团队。
- **“待人工复核”不是选项**，而是 Laya 弃答：请求里传 `min_confidence`；字段在 Laya 弃答、`route == "review"` 或置信度低于阈值时标为待人工决定，页面默认留空，员工必须选择后才能确认。
- **问题全部用英文**；升级问题用中性键 `A/B` 的 `choice`，不用 `noul`（Laya 文档指出 noul 可能跟随选项标签而不是原文）。中文投诉会被 Laya 自动路由到 multilingual checkpoint。
- **生成模型只写正文**（`customer_report` / `missing_information` / `next_action`）。团队、紧急度、升级标记由应用填入。
- **团队指引**取 Development 集中该团队最常见的 `recommended_next_action`，属团队级手册，不来自当前案件。
- 先确认分流再起草，草稿永远对应员工确认过的分流；在 Review 里点 Change routing 回到第一步，确认后重新起草。原建议、每次确认和每版草稿都保存。
- Laya 失败时直接报错，不显示任何预设标签；草稿失败时保留分流结果，可只重试草稿。
- 默认模型 `gpt-5-mini`（支持 Structured Outputs），可用 `DRAFT_MODEL` 改成 `gpt-4.1-mini` 等。`store=false`，不在 OpenAI 侧保存。

## 当前推荐配置（2026-11-23）

- Laya：DGX 微调模型 `models/typed-v1-372`，在本机用 CPU 运行：`powershell -File scripts\start_laya.ps1`（以 `card-ft` 名称注册）。`.env` 里已经设好 `LAYA_MODEL=card-ft`、`LAYA_QUESTIONS_FILE`，以及按选项数分档的 `LAYA_MIN_CONFIDENCE`。
- 本机 GPU 在持续计算时会掉线（TDR），不要用它训练或跑推理。
- Import：从 `DATASET_DIR` 里选一个数据集（也可以上传 CSV），设定起始行和条数，用 Laya 分流后放进收件箱。Heldout 文件会被直接拒绝，与 `HELDOUT_CSV` 重叠的案件（案件 ID 或正文相同）也会被排除。数据集原标签显示在案件的 Details 里。
- 评测与对比结果见 `reports/finetune_and_api_comparison_20261123.md`；界面的完整流程测试（New → Import → 确认分流 → 草稿 → 交接）：`.venv\Scripts\python scripts\ui_flow_check.py reports\ui_inbox\inbox`（默认测 8502 上的 ChatGPT 版本）。

## 当前采用的配置：Laya（微调后，全产品）+ Qwen 32B 起草（2026-11-25）

- **分流**：`models/allprod-v1-377`，以 `laya-ft` 名称注册（`scripts/start_laya.ps1` 默认加载它）。
- **起草**：Qwen2.5-32B 跑在 DGX 的 spark-4694 上。工作台通过 JupyterHub 的文件接口把请求写进 `~/abi-laya-dgx/queue`，DGX 上的 worker 读取后写回结果。全程只经过学校服务器，不开端口。
  - 用前先在 DGX 上启动 worker：`sbatch ~/abi-laya-dgx/qwen_worker.sbatch`，加载模型约 5–10 分钟，运行期间会独占那块 GPU。
  - 用完关掉：`scancel -n qwen32-worker`。
  - 本机需要用户环境变量 `DRAFT_API_KEY`，填 JupyterHub 令牌。
- **规则检查失败时**，会把失败原因告诉 Qwen 自动重写一次（`DRAFT_RULE_RETRY=1`）。
- **TLS**：学校服务器只发送了自己的证书，没有附带中间证书，所以 `certs/dgx_ca_bundle.pem` 补上了公开的 InCommon/emSign 中间证书，证书校验仍然完整。
- **实测**（30 条，一次起草一条）：中位数 90 秒，最长 214 秒。规则检查失败率：第一次 20%，自动重写后 10%（不能当作质量提升：规则会把“客户说账户被关闭”这类正确转述也算失败）。

## 运行

### 1. App 依赖（已装好）

```powershell
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 2. OpenAI 密钥（只放环境变量）

```powershell
[Environment]::SetEnvironmentVariable("OPENAI_API_KEY", "<your key>", "User")
```

设完后**重新打开**终端。其他配置见 `.env.example`（可复制为 `.env`）。

### 3. Laya（一次性安装，约 3–4 GB 下载）

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_laya.ps1
powershell -ExecutionPolicy Bypass -File scripts\start_laya.ps1
```

固定仓库 tag `v0.5.2`（commit `e150aa9`），实际 commit 写入 `vendor/LAYA_COMMIT.txt`。首次启动会从 Hugging Face 下载 checkpoint。

### 4. 启动工作台

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_app.ps1
```

打开 http://127.0.0.1:8501 。侧栏显示 Laya 地址、checkpoint、阈值、生成模型与后端。

### 5. 测试与评测

```powershell
.venv\Scripts\python -m pytest -q tests
.venv\Scripts\python scripts\eval_laya.py --csv "<06_Final>\ABI_Bank_Complaints_Development_8000.csv" --n 200
```

评测脚本默认拒绝 Held-out 文件。

## 换成 DGX 上的 Qwen

```text
DRAFT_BACKEND=chat-completions
DRAFT_BASE_URL=http://<dgx-host>:8000/v1
DRAFT_MODEL=Qwen/Qwen2.5-32B-Instruct
```

同一组输入、JSON schema、校验和规则检查。服务端需支持 `response_format: json_schema`（vLLM 支持）。

## 已知边界

- Laya 响应字段名按官方 README 解析（`choice`、`probabilities`、`answer_confidence`、`abstain`、`route`），解析器对 `confidence` 等别名做了兼容，原始响应全部入库。首次接上真实服务后应核对一次。
- Laya 基础 checkpoint 未在本数据集上微调，准确率需用 `eval_laya.py` 实测后再下结论；官方说明其置信度偏高。
- 规则检查是给复核员的提示，不能证明草稿正确。
- 只用于虚构投诉演示；“确认”只保存本地记录，不对任何账户执行操作。

## 两个可演示的版本

| 版本 | 启动 | 地址 |
|---|---|---|
| Laya（微调后，全产品）+ Qwen 32B | `powershell -ExecutionPolicy Bypass -File start.ps1` | http://127.0.0.1:8501 |
| Laya（微调后，全产品）+ ChatGPT | `powershell -ExecutionPolicy Bypass -File start.ps1 -Drafter chatgpt` | http://127.0.0.1:8502 |

两个版本可以同时运行，共用同一个 Laya 服务。起草相关的设置分别放在 `presets/qwen32b.env` 和 `presets/chatgpt.env`。

## 起草提示词（2026-11-30）

- ChatGPT 默认用新提示词 v2；Qwen 32B 保持原提示词 v1。可用 `DRAFT_PROMPT=v1|v2|v3` 切换。
- Qwen 的 v2 短 44%，但漏掉关键事实；v3 只减少约 15% 的生成量，等待时间没有变短。
- Qwen 生成速度约 2.9 token/秒。JupyterHub 与 worker 不在同一节点时，等待时间集中在约 91 秒和 151 秒，推测是共享存储的文件可见性延迟。
- Laya 没有系统提示词。给问题说明加角色前缀后团队准确率 0.705→0.665（200 条），因此保持训练时的写法。
