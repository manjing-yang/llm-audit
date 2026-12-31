# 领域 RAG 系统 · 运行说明与结果复现

本文记录环境准备、执行链路与实际结果，供复现实验与核查数据使用。实验步骤与流程界定见 `../RAG实验实施流程.html`。
实验报告正文为 `reports/实验报告.docx`，同源 Markdown 定稿为 `reports/实验报告_定稿.md`。本代码包只收录系统代码、配置、数据与运行记录，报告正文、图表与说明文档随报告单独提交。

## 0. 当前状态（2026-12-26 实测）

| 环节 | 状态 | 证据 |
|---|---|---|
| 官方 Python 3.13.17 + 独立 `.venv` | 完成 | `python --version` = 3.13.17，`requirements.lock.txt` 118 行 |
| 依赖安装（torch 2.16.0+cpu / faiss-cpu 1.16.1 / ragas 0.4.4 等） | 完成 | `00_check_env.py` 16 项依赖全绿 |
| 本地权重 `BAAI/bge-small-zh-v1.5`、`BAAI/bge-reranker-base` | 完成 | HF 缓存已命中；均实跑过 CPU 前向 |
| 领域语料与 golden set | 完成 | 800 篇中文新闻 / 856 chunks / 60 条查询，见 `docs/corpus.md` |
| 离线链路 01→02→03、在线链路 04、检索评估 06 | 已跑通 | `reports/ablation_summary.csv` 六组指标 |
| 六组消融（B0/CHUNK256/CHUNK1024/BM25/HYBRID/RERANK） | 已跑完 | `runs/*/metrics.json`、`runs/*/config_snapshot.yaml` |
| 生成 05 + RAGAS 07 | **六组全部完整** | 每组 60/60 条 × 4 指标有效，零残留错误 |
| 端到端代理准确率、五类失败归因 | 完成 | `reports/end2end_metrics.csv`、`reports/case_study.md`、`reports/human_eval_template.csv` |
| 图表与参考文献 | 完成 | `reports/figures/` 5 张 SVG；`docs/references.md` 11 条 GB/T 7714 |
| 实验报告正文 | **已交付** | 按统一模板 10 章，含封面/摘要/图 3-1、3-2、7-1～7-3/表 3-1～8-1/引用 [1]–[11]/附录 |
| API 用量控制 | 按响应 `usage` 逐笔记账，触及上限前熔断 | `src/budget.py`、`runs/*/metrics.json` |

## 1. 本机环境

| 项 | 实测 | 结论 |
|---|---|---|
| 系统 | Windows 11 专业版 | 原生 Python，不需要 WSL |
| Python | 官方 CPython 3.13.17，pip 26.2.2、`py` launcher | 依赖统一装在 `.venv` 内，避免与其他 Python 解释器混用 |
| CPU / 内存 / 显卡 | 32 核 / 31.9 GB / Radeon RX550 4 GB（无 CUDA） | 纯 CPU 路线：torch CPU 版 + 本地 embedding/rerank |
| 磁盘 | C: 可用 765 GB | 充足 |
| **Smart App Control** | **开启**（`VerifiedAndReputablePolicyState=1`） | 阻止未签名 DLL；faiss 的 `_swigfaiss.pyd` 被 Code Integrity 事件 3077/3033 拦下 |

> **重要技术选型变更**：因 Smart App Control 阻止 faiss 未签名 DLL，索引层改用**等价的 NumPy 穷举内积精确检索**（`IndexFlatIP` 本质就是穷举内积）。向量存 `vectors.npy`，元数据存 `meta.jsonl`，BM25 存 `bm25.pkl`。报告第 3 章表 3-1 已写明替代理由，第 4 章环境表注明该策略约束，第 9 章列为局限；这不影响 10 个关键流程覆盖，也不改变任何指标定义。

## 2. 外部资源

1. **LLM API**：DeepSeek，`OPENAI_BASE_URL=https://api.deepseek.com`。**模型名必须用 `deepseek-flash`**（`deepseek-chat` 别名已于 2026/07/24 停用）。复制 `.env.example` 为 `.env` 后填入自有凭据与 `GEN_MODEL` / `JUDGE_MODEL`，凭据文件不纳入交付。单价（空闲时段）输入未命中 1 元/百万、命中 0.02 元/百万、输出 4 元/百万；工作日 9–12、14–18 时翻倍。
2. **评判 embedding**：`AnswerRelevancy` 是四指标中唯一依赖 embedding 的，已用本地 `BAAI/bge-small-zh-v1.5` 包装成 ragas 的 `BaseRagasEmbedding` 接口（`07_eval_ragas.py` 内 `LocalBGEEmbedding`），**无需额外 API embedding**。
3. **模型权重 + 领域语料**：权重已缓存；语料为公开中文数据集 `AndrewTsai0406/CRUD_RAG_3QA`（CRUD-RAG 基准子集，3199 行 parquet，9.7 MB），经 `src/build_corpus.py` 整理为 800 篇 TXT，来源、许可、构建规则见 `docs/corpus.md`。

## 3. 已执行的环境准备（可复现命令）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install faiss-cpu==1.16.1 --only-binary :all:
python -m pip install -r requirements.txt
python -m pip freeze > requirements.lock.txt
```

> `faiss-cpu` 虽已安装但因安全策略不可导入，保留在依赖清单里只为记录版本，实际索引不用它。

## 4. 实际运行链路（在 `.venv` 内）

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"; $env:HF_HUB_OFFLINE="1"

python src/build_corpus.py --n-events 100 --n-distractors 500 --n-queries 50 --n-unanswerable 10
python src/01_parse.py                 # 800 篇 -> 800 页节 / 358615 字
python src/02_chunk.py                 # 512/64 递归切分 -> 856 chunks
python src/finalize_gold.py            # 按 doc_id 展开 ground_truth_chunk_ids
python src/03_embed_index.py           # vectors.npy + meta.jsonl + bm25.pkl
python src/04_retrieve.py              # 60 条查询 -> runs/B0/retrieval.jsonl
python src/06_eval_retrieval.py        # Recall@1/3/5/10、MRR、nDCG@5

# 六组消融（单变量，--through 6 表示不跑需 API 的 05/07）
python src/08_ablation.py --runs B0,CHUNK256,CHUNK1024,BM25,HYBRID,RERANK --through 6
python src/08_ablation.py --summary-only     # 只汇总，不重跑
```

**API 阶段**（2026-12-26，逐组 `05_generate.py` → `07_eval_ragas.py`）：生成与评判分批执行，`07_eval_ragas.py --resume` 只重算缺失行与缺失指标，不重复调用已完成的评判。

```powershell
$env:BUDGET_LIMIT_CNY="10"; $env:HF_HUB_OFFLINE="1"   # 预算上限按需调整
foreach ($r in @("B0","HYBRID","RERANK","CHUNK256","BM25","CHUNK1024")) {
  python src/07_eval_ragas.py --config "configs/$r.yaml" --resume
}
python src/08_ablation.py --summary-only
python src/09_fusion_tax.py
python src/10_analyze.py
python src/11_end2end.py      # 离线，不调用 API
python src/12_figures.py      # 由 CSV 生成 SVG 图
python src/13_render_report.py
```

`src/budget.py` 通过 httpx hook 按每次响应的 `usage`（含 `prompt_cache_hit_tokens`）精确记账；`guard()` 预留 0.03 元在途余量，触及上限时写 `BUDGET_EXCEEDED.flag` 并让 05/07 以退出码 2 中止。评判模型名写入 `runs/*/metrics.json` 的 `judge_model` 字段。

### 六组消融结果（`reports/ablation_summary.csv`）

| run | 配置 | Recall@5 | MRR | nDCG@5 | hit@final | Faithfulness | ContextRecall |
|---|---|---|---|---|---|---|---|
| B0 | dense / 512 | 0.96 | 0.8317 | 0.8225 | 0.96 | 0.8109 | 0.7333 |
| CHUNK256 | 256 字符 | 0.94 | 0.8090 | 0.6762 | 0.94 | 0.6706 | 0.5296 |
| CHUNK1024 | 1024 字符 | 0.96 | 0.8317 | 0.8287 | 0.96 | 0.8025 | 0.7278 |
| BM25 | 稀疏 | 0.98 | 0.8285 | 0.7894 | 0.98 | 0.7418 | 0.7278 |
| HYBRID | RRF 融合 | 1.00 | 0.8567 | 0.8441 | 1.00 | 0.7777 | 0.7889 |
| RERANK | + cross-encoder | 0.96 | 0.8317 | 0.8225 | 0.98 | 0.7512 | 0.7861 |

完整生成侧四指标、端到端代理准确率、拒答正确率、引用覆盖率见 `reports/generation_analysis.md`、`reports/end2end_metrics.csv`；报告正文第 7 章给出逐项分析。

**核心结论**：CR≥0.85 组 224 条样本平均 Faithfulness 0.9651，CR<0.85 组 136 条仅 0.4198，检索质量构成生成忠实度的必要非充分条件；rerank 不改变 Recall（检索阶段封顶）却把 hit@final 从 0.96 提到 0.98；混合检索聚合最优但 26%（13/50）可答查询出现融合税（平均 ΔnDCG@5 = −0.0360）。

## 5. 运行注意事项

1. **依赖统一安装在项目 `.venv` 内**，避免与其他 Python 解释器混用。
2. **Smart App Control**：它按文件信誉逐个判定，未签名的 `.pyd` 会被拦。sklearn 的 DLL 被云端放行但 faiss 的没有；`Get-WinEvent -LogName Microsoft-Windows-CodeIntegrity/Operational` 可查事件 3077。本项目已绕开，不需要关闭系统安全功能。
3. **索引必须绑定语料指纹**：`common.index_root()` 把 `chunks.jsonl` 的内容哈希纳入分桶，`03` 还会校验 `meta.jsonl` 的 chunk_id 序列与当前语料一致，否则自动重建。换语料后命中陈旧向量会让所有指标失真。
4. **改 chunk_size 后必须重展开 gold**：`08_ablation.py` 已在 `02` 后自动调用 `finalize_gold.py`；也可改用 `src/map_gold.py` 的文本重叠重映射并记录映射率。
5. **RAGAS 0.4 API 已变**：指标类从 `ragas.metrics.collections` 导入，`llm_factory(model, provider, client=...)` 必须传 client，指标用 `ascore(user_input=..., response=..., retrieved_contexts=..., reference=...)`；`evaluate()` 已弃用。
6. **ragas 默认 `max_tokens=1024` 会截断 Faithfulness**：`InstructorModelArgs.max_tokens` 默认 1024，Faithfulness 要对多条 atomic statement 输出判定 JSON，偶发 `The output is incomplete due to a max_tokens length limit`。已按官方建议传 `max_tokens=4096`（`JUDGE_MAX_TOKENS`），并给 07 加 `--resume` 只重算缺失指标；补齐后六组均 60/60 有效，缺失值未插补。
7. **DeepSeek 默认开启思考模式**：`deepseek-flash` 默认 `thinking=enabled`、effort=high，思维链按输出 token 计费。首试跑单条生成 1024 completion tokens 中 926 是 `reasoning_tokens`，答案反被截断、引用编号残缺。已由 `budget.http_client()` 的 request hook 对所有 `/chat/completions` 请求注入 `{"thinking":{"type":"disabled"}}`（`DISABLE_THINKING=0` 可关），同时覆盖 05 生成端与 07 ragas/instructor 评判端。修复后单条输出降到 225 token 且答案完整；这也让 `temperature=0` 真正生效（思考模式下该参数被忽略）。

另：中文评分需抽样校准（RAGAS 提示词默认英文），`reports/human_eval_template.csv` 提供 10 条空白人工评分栏；评判模型名已写入 `runs/*/metrics.json` 的 `judge_model` 字段。

## 6. 配置文件与脚本清单

| 文件 | 作用 |
|---|---|
| `requirements.txt` / `requirements.lock.txt` | 依赖声明 / 实际锁定版本（报告第 4 章引用） |
| `configs/base.yaml` | B0 基线全字段；`configs/{run_id}.yaml` 为单变量消融差异 |
| `.env.example` | 凭据与运行参数模板，复制为 `.env` 后填写；`.env` 不纳入交付 |
| `src/budget.py` | API 记账与预算熔断、关闭思考模式的 httpx 双 hook |
| `src/00_check_env.py` | 只读自检：依赖、模型缓存、环境变量、配置与 golden 格式 |
| `src/build_corpus.py` | 公开数据集 -> 语料 + 查询（seed=42，可复现） |
| `src/01_parse.py` / `02_chunk.py` / `finalize_gold.py` | 解析 / 切分 / gold 展开 |
| `src/03_embed_index.py` / `04_retrieve.py` | 向量化索引 / dense·sparse·hybrid·rerank 检索 |
| `src/05_generate.py` / `07_eval_ragas.py` | 生成（需 API）/ RAGAS 四指标（需 API，`--resume` 增量续跑） |
| `src/06_eval_retrieval.py` / `08_ablation.py` | 检索指标 / 消融编排与汇总 |
| `src/map_gold.py` | 按文本重叠重映射 gold（chunk_size 变化的另一方案） |
| `src/09_fusion_tax.py` | 融合税逐查询分析 -> `reports/fusion_tax_cases.md` |
| `src/10_analyze.py` | 离线结果分析 -> `reports/generation_analysis.md` |
| `src/11_end2end.py` | 端到端代理准确率 + 五类失败归因 + 人工评估模板 |
| `src/12_figures.py` / `src/13_render_report.py` | 由 CSV 生成 SVG 图 / 由 Markdown 渲染 HTML 报告 |
| `src/prompt_template.txt` | 生成端系统提示词，含引用格式与拒答约束 |
| `reports/实验报告.docx` / `实验报告_定稿.md` | 实验报告正文（10 章模板，5 图 8 表，11 条参考文献） |
| `docs/references.md` | GB/T 7714 参考文献与正文引用落点 |

## 7. 复现自查

1. 按 `requirements.lock.txt` 与 `configs/base.yaml` 核对依赖版本和随机种子，六组配置快照见 `runs/*/config_snapshot.yaml`。
2. 核对 `runs/*/metrics.json` 与 `reports/ablation_summary.csv` 的六组指标是否一致。
3. 能说明关键设计选择，包括 RRF k=60、融合税判定、NumPy 等价替代、关闭思考模式、gold 重展开。
4. 后续可扩展的方向有 embedding 选型对比（m3e/GTE）、top-k 消融与引用/拒答指令消融，报告第 9 章已把这些列为明确局限。
