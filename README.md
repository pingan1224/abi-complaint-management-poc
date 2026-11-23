# Complaint Handoff Workbench（银行投诉交接工作台）

课程 PoC：一线客服输入一条**虚构**投诉，点一次 **Generate Handoff**，系统依次做两次真实模型调用：

1. **Laya**（本地 `POST /predict`）给出接收团队、紧急度、是否业务升级的建议，并可弃答。
2. **生成模型**（默认 OpenAI Responses API + Structured Outputs）根据原文、分流结果和团队指引起草内部交接单。

员工可改派、编辑草稿，确认后整条记录保存在本机 SQLite。

## 目录

| 路径 | 作用 |
| --- | --- |
| `app.py` | Streamlit 页面：输入、两步生成、复核、改派、确认、历史 |
| `workbench/taxonomy.py` | 标签表（课程数据集信用卡范围的 11 个 `routing_destination`，`urgency_level` 4 级，`escalation_required` Yes/No）、Laya 问题、各团队演示指引 |
| `workbench/laya_client.py` | Laya 请求与解析；弃答 / route=review / 置信度低于阈值 → “需人工决定” |
| `workbench/handoff.py` | `generate_handoff(complaint, triage, guidance)`；两个后端：`openai-responses` 与 `chat-completions`（DGX 上的 Qwen 可直接接） |
| `workbench/rules.py` | 规则检查：金额保留、无新增金额、时间保留、“发现日≠交易日”、禁止声称已退款/冻结/确认欺诈/完成调查、追问不重复 |
| `workbench/store.py` | SQLite：`runs`（原文、Laya 原始响应与解析、最终决定、确认版、耗时）和 `drafts`（每次草稿尝试） |
| `scripts/` | Laya 安装/启动、App 启动、Laya 在 Development 集上的评测 |
| `tests/` | 离线单元测试（无网络、无模型调用） |

## 设计决定

- **标签**用课程数据集原有类别，便于算准确率。范围按项目既定的“信用卡投诉”，取 Development 集中 `product == "Credit card"` 出现的 11 个接收团队。
- **“待人工复核”不是选项**，而是 Laya 弃答：请求里传 `min_confidence`；字段在 Laya 弃答、`route == "review"` 或置信度低于阈值时标为待人工决定，页面默认留空，员工必须选择后才能确认。
- **问题全部用英文**；升级问题用中性键 `A/B` 的 `choice`，不用 `noul`（Laya 文档指出 noul 可能跟随选项标签而不是原文）。中文投诉会被 Laya 自动路由到 multilingual checkpoint。
- **生成模型只写正文**（`customer_report` / `missing_information` / `next_action`）。团队、紧急度、升级标记由应用填入。
- **团队指引**取 Development 集中该团队最常见的 `recommended_next_action`，属团队级手册，不来自当前案件。
- 员工改了决定后，旧草稿标为过期，必须重新生成才能确认；原建议与最终决定都保存。
- Laya 失败时直接报错，不显示任何预设标签；草稿失败时保留分流结果，可只重试草稿。
- 默认模型 `gpt-5-mini`（支持 Structured Outputs），可用 `DRAFT_MODEL` 改成 `gpt-4.1-mini` 等。`store=false`，不在 OpenAI 侧保存。

## 当前推荐配置（2026-11-23）

- Laya：DGX 微调模型 `models/typed-v1-372`，在本机用 CPU 运行：`powershell -File scripts\start_laya.ps1`（以 `card-ft` 名称注册）。`.env` 里已经设好 `LAYA_MODEL=card-ft`、`LAYA_QUESTIONS_FILE`，以及按选项数分档的 `LAYA_MIN_CONFIDENCE`。
- 本机 GPU 在持续计算时会掉线（TDR），不要用它训练或跑推理。
- Batch 页：从 `DATASET_DIR` 里选一个数据集（也可以上传 CSV），设定起始行和条数，用 Laya 批量分流后，在队列里逐条打开、起草、确认。只导入信用卡投诉；Heldout 文件会被直接拒绝，与 `HELDOUT_CSV` 重叠的案件（案件 ID 或正文相同）也会被排除。测试：`.venv\Scripts\python scripts\ui_batch_check.py reports\ui_batch\batch 10`。
- 评测与对比结果见 `reports/finetune_and_api_comparison_20261123.md`；界面的完整流程测试：`.venv\Scripts\python scripts\ui_flow_check.py reports\ui_after\after`。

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
