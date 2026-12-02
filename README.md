# Resume Scorer 简历智能评分与诊断系统

> **基于「规则引擎 + 轻量机器学习 (scikit-learn) + 项目四维防伪诊断」的简历质量评估与优化 Web 应用。**
>
> 零大模型 API 消耗、毫秒级本地响应、高度可解释，覆盖多格式文档解析、STAR 量化检测、防概念堆砌与 GitHub 仓库实时探活。

---

## 核心特性

1. **多格式简历解析（含脏排版容错）**
   - 支持 **PDF**（PyMuPDF 双栏坐标防交错重排 + `pypdf` 备用 + 可选 RapidOCR 扫描件兜底）、**Word (`.docx` / `.doc`)**（段落、表格、`w:txbxContent` 文本框及 Windows COM / `olefile` 降级）、**图片 (`.png` / `.jpg` / `.webp`)** 与 **纯文本 (`.txt`)**。
   - 限制单文件上传上限（10 MB），所有 CPU/IO 解析与评分任务通过线程池调度，不阻塞 FastAPI 事件循环。
2. **规则引擎与逐行批注诊断**
   - **结构与联系方式**：检测基本信息、教育背景、专业技能、项目经历、实习与工作五大板块；正则识别手机与邮箱。
   - **STAR 量化分析**：剔除日期、团队人数、`TOP250` 等非业务数字噪音后，统计主动行动词与真实性能/业务量化指标。
   - **多赛道技能提取**：覆盖后端、前端、数据与算法、C++与嵌入式、客户端、网络安全、测试运维、产品运营 8 大方向，精准处理 `C++` / `C#` / `Node.js` / `CI/CD` / `Go` 等词边界。
   - **实习企业与白名单竞赛分档**：严格限定在工作/实习经历区块内识别 `T1/T2/T3` 企业背书（避免项目中的外部 API 或仿写项目误判）；基于教育部白名单赛事标准对 ACM/蓝桥杯/数模/CCF CSP 等进行 `T1–T4` 含金量评级。
   - **逐行红黄绿高亮批注**：在原简历上定位高分 STAR 句、弱动词（“参与了/协助/了解”）与模板化课设预警。
3. **项目经历四维深度诊断与防伪**
   - **技术难度评级（L1–L4）**：区分入门课设（L1）、教程复现/API 套壳（L2）、工业级落地/硬核实训（L3）与底层自研/AI Infra/顶会 SOTA（L4）。
   - **防概念堆砌（Claim-Evidence Coupling）**：出现顶级技术名词但缺少问题背景或量化指标佐证时，强制降级至 L2 并触发防注水警示。
   - **GitHub 仓库实时探活**：并发探测开源仓库状态（原创 / Fork / 空壳 `<=5KB` / 404 不存在），支持通过环境变量 `GITHUB_TOKEN` 提升 API 配额，4.0s 超时自动降级。
4. **去偏校准机器学习模型群**
   - **去模板化双模质量预测与 OOF 自适应融合**：在 135 份去偏平衡语料上融合 TF-IDF（屏蔽`学生`/`求职意向`/`至今`等身份模板伪特征词）与 10 维去模板化内容深度密度特征，使用 `CalibratedClassifierCV` 概率校准并在训练集内部基于 5 折 Out-Of-Fold LogLoss 自动寻优双分支权重，同时比对校招/社招高分基准质心。
   - **8 赛道岗位自动识别**：基于均衡种子语料，采用 `(1, 2)` n-gram TF-IDF + `LinearSVC` 边距温度缩放 Softmax 预测候选人最契合的职业方向概率分布。
   - **双对称 JD 语义匹配**：融合词级 TF-IDF、字符 n-gram（3–5）余弦相似度、同义词归一化（如 `K8s ↔ Kubernetes`、`LLM ↔ 大语言模型`）与核心硬技能覆盖率。

---

## 系统架构

```mermaid
flowchart LR
    Input["简历上传/粘贴 + 目标 JD"] --> Parser["多格式解析器 (PDF双栏/Docx/Doc/OCR)"]
    Parser --> Rules["规则引擎 (结构/STAR/技能/实习区块/竞赛T1-T4)"]
    Parser --> ML["ML 引擎 (8赛道分类 + 校准质量预测 + 双模态质心)"]
    Parser --> Proj["项目 4D 诊断 (L1-L4难度/防堆砌/生命周期)"]
    Proj --> GH["GitHub REST API 并发探活 (4s超时降级)"]
    Input --> JD["JD 语义匹配 (词/字对称TF-IDF + 同义词归一化)"]
    Rules --> Score["加权综合评分 & 雷达图 & 逐行批注"]
    ML --> Score
    Proj --> Score
    GH --> Score
    JD --> Score
```

---

## 模型与 6 组公开基准评测表现

所有评测均在严格划分下执行（`TfidfVectorizer` 仅在训练集/折内拟合，无数据泄露；测试脚本见 [`evaluate_benchmarks.py`](data/public_benchmarks/evaluate_benchmarks.py) 与 [`evaluate_unseen_benchmarks.py`](data/public_benchmarks/evaluate_unseen_benchmarks.py)，完整数据见 [`benchmark_report.json`](data/public_benchmarks/benchmark_report.json) 与 [`unseen_benchmark_report.json`](data/public_benchmarks/unseen_benchmark_report.json)）：

| 评测实验 | 数据集与划分 | 实测指标 | 说明与客观局限 |
| :--- | :--- | :--- | :--- |
| **本地校准模型交叉验证** | 去偏平衡中文语料 135 份（正 74 / 负 61），5 折 CV & 80/20 留出集（n=27） | **5折 CV Acc: 99.26% \| F1: 99.33% \| AUC: 99.91% \| Brier: 0.0274**（OOF 自适应权重 `0.75/0.25`） | 留出集 Acc **100.0%**；样本规模偏中小，主要反映中文简历工程深度的区分能力 |
| **FairCV 外部零样本盲测** | 59 份独立去重中文简历（极低→极高 5 档，仅用非 FairCV 本地 90 份训练） | 综合分 Spearman **ρ = 0.800**（线上模型 **ρ = 0.817**，ML 通过率 **ρ = 0.775**）；8 赛道零样本 **Top-1: 98.3% (58/59), Top-2: 100.0%** | 极低档均分 60.4（ML 通过率 31.3%）→ 极高档 81.1（ML 通过率 82.1%），呈现清晰单调梯度 |
| **中文互斥跨源迁移盲测** | 本地 90 份 ↔ FairCV 高低梯队 45 份（完全互斥） | 本地→FairCV: **Acc 86.67% \| F1 88.46% \| AUC 99.01%**（结构单模 `80.0%`）；FairCV→本地: **Acc 86.67% \| F1 88.68% \| AUC 94.32%**（结构单模 `78.89%`） | 去模板化内容密度特征与 OOF 自适应权重显著消除了早期跨源域漂移 |
| **Meghdad-DTU 24 类岗位识别** | `Meghdad-DTU/Resume_classification` 官方 Train 1,737 → Test 497 | `Calibrated LinearSVC` **Top-1: 71.03% \| Top-3: 89.13% \| Weighted-F1: 70.82%**（较 LogReg +5.24%） | IT/设计/建筑等专业壁垒强类别 F1 达 86–88%；泛咨询/BPO 类受词袋特征上限制约 |
| **netsol 简历-JD 匹配与评分** | `netsol/resume-score-details` 392 组（80/20 划分：Train 313 / Test 79） | 无监督 `JDMatcher`: **AUC 79.12% \| ρ = 0.619**；有监督 OOF 集成 (`0.8/0.2`): **Acc 96.20% \| AUC 99.87% \| Brier 0.0327** | 相比固定 `50/50`（Brier 0.0684），OOF 自适应加权明显改善概率校准度 |
| **SantoshDN 录用决策盲测** | `SantoshDN/ai-resume-screening` 1,000 条（Train 800 / Test 200，**排除 AI Score 入模**） | 纯文本 AUC 仅 49.71%；OOF 自适应集成 (`0.0/1.0`): **Acc 96.50% \| F1 97.83% \| AUC 99.55% \| Brier 0.0247**，与独立 AI Score **ρ = 0.916** | 验证了结构化深度特征与 OOF 自动屏蔽失效文本分支的关键价值（固定 `50/50` 为 ρ=0.782 / Brier 0.0604） |
| **JD-Fit & Screening-1000** | `resume-job-description-fit` 官方 Test 600 & `Resume-Screening` 1,000（80/20） | 无监督 `JDMatcher` Good vs No Fit **AUC 63.65%**（有监督 RF 68.13%）；Screening Baseline **Acc 57.0% \| AUC 62.57%** | 证实轻量 TF-IDF 模型在英文长文本隐含语义推理与高噪通用筛查上存在天花板 |

---

## 技术栈

- **后端服务**：Python 3.10+ / FastAPI / Uvicorn
- **机器学习与 NLP**：scikit-learn / jieba / NumPy / joblib
- **文档解析**：PyMuPDF (`pymupdf`) / `pypdf` / `python-docx` / `olefile`（可选 `rapidocr-onnxruntime`、`pywin32`）
- **前端界面**：原生 HTML5 + Tailwind CSS (CDN) + Chart.js + FontAwesome

---

## 快速启动

### 1. 安装核心依赖

```bash
git clone https://github.com/FF-maker046/resume-scorer.git
cd resume-scorer
pip install -r requirements.txt
```

如需启用**扫描件 PDF / 图片 OCR** 或 **Windows 下复杂 `.doc` 形状文本框提取**，可额外安装可选依赖：

```bash
pip install -r requirements-optional.txt
```

### 2. 启动 Web 服务

```bash
python run.py
# Windows 若使用 py 启动器: py run.py
```

启动后在浏览器访问：[http://127.0.0.1:8000](http://127.0.0.1:8000)

> **提示（可选）**：GitHub 未认证 API 限流为 60 次/小时。若需高频使用 GitHub 仓库探活，可在启动前设置环境变量：
> ```bash
> export GITHUB_TOKEN=your_github_personal_access_token
> ```

### 3. 运行自动化测试与模型重训

```bash
# 运行全部单元测试与 API 回归测试（无需额外测试框架即可运行）
python -m unittest discover -s tests -v
# 或安装 pytest 后运行: pytest -v

# （可选）重新平衡语料、训练校准模型与跑公开基准评测
python data/balance_corpus.py
python train_model.py
python data/public_benchmarks/evaluate_benchmarks.py
```

---

## 项目结构

```text
resume-scorer/
├── .github/workflows/
│   └── ci.yml                       # GitHub Actions 自动回归测试
├── app/
│   ├── main.py                      # FastAPI 入口（lifespan 预热、线程池异步化、10MB 上传限制）
│   ├── models/
│   │   └── quality_model.joblib     # 校准后的质量分类模型与校招/社招双基准向量
│   ├── scorer/
│   │   ├── parser.py                # PDF(双栏/OCR)/Word(.docx/.doc)/图片/TXT 解析器
│   │   ├── rules.py                 # 规则引擎（结构、STAR量化、技能、实习分档、竞赛T1-T4、逐行批注）
│   │   ├── project_evaluator.py     # 项目四维诊断（L1-L4、防概念堆砌、GitHub 实时探活）
│   │   └── ml_model.py              # 8赛道分类、去偏质量评估、双对称 JDMatcher
│   └── static/
│       └── index.html               # 响应式 Web 前端、雷达图与本地历史对比
├── data/
│   ├── balance_corpus.py            # 正负语料校招/社招平衡脚本
│   ├── merge_faircv.py              # FairCV 去偏合并脚本
│   ├── rebuild_corpus.py            # 原始语料清洗扩充脚本
│   ├── resumes_corpus.json          # 去偏平衡后的中文简历语料库（135 份）
│   └── public_benchmarks/
│       ├── evaluate_benchmarks.py        # FairCV / Screening / JD-Fit 严格零泄露评测脚本
│       ├── evaluate_unseen_benchmarks.py # Meghdad-DTU / netsol / SantoshDN 评测脚本
│       ├── fetch_public_datasets.py      # 公开数据集获取脚本
│       ├── fetch_unseen_datasets.py      # 扩展公开数据集获取脚本
│       ├── benchmark_report.json         # 基础 3 组公开基准评测报告
│       └── unseen_benchmark_report.json  # 扩展 3 组公开基准评测报告
├── tests/
│   ├── test_rules.py                # 技能边界、实习防误判、量化去噪与竞赛分档测试
│   ├── test_project_evaluator.py    # 项目切分、防堆砌与 GitHub 探活 Mock 测试
│   └── test_ml_and_api.py           # 赛道识别、JD匹配、去偏停用词与 FastAPI 接口测试
├── train_model.py                   # 模型训练、概率校准与特征权重分析脚本
├── run.py                           # 本地一键启动脚本
├── requirements.txt                 # 核心运行依赖
├── requirements-optional.txt        # OCR / Windows COM / 测试可选依赖
└── README.md
```

---

## 开源许可

MIT License.
