<div align="center">

# Resume Scorer

### 轻量、极速、可解释的智能简历评分与优化系统

[![Live Demo](https://img.shields.io/badge/Live_Demo-在线体验-4F46E5?style=for-the-badge&logo=render&logoColor=white)](https://resume-scorer-gtmi.onrender.com)

[![CI](https://github.com/FF-maker046/resume-scorer/actions/workflows/ci.yml/badge.svg)](https://github.com/FF-maker046/resume-scorer/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)
![Zero LLM](https://img.shields.io/badge/LLM_API-Zero_Cost-10B981)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

<p>
  <strong>🌐 公网在线体验：<a href="https://resume-scorer-gtmi.onrender.com">https://resume-scorer-gtmi.onrender.com</a></strong><br/>
  <sub>（托管于 Render 免费实例，若长时间无人访问，首次打开需等待约 50 秒自动唤醒）</sub>
</p>

<p>
  <a href="#-界面预览">界面预览</a> •
  <a href="#-为什么选择-resume-scorer">方案对比</a> •
  <a href="#-核心亮点">核心亮点</a> •
  <a href="#-系统架构">系统架构</a> •
  <a href="#-公开基准评测">基准评测</a> •
  <a href="#-在线演示与一键部署">在线体验</a> •
  <a href="#-本地快速启动">快速启动</a>
</p>

</div>

---

**Resume Scorer** 是一款面向求职诊断与简历打磨场景的开源 Web 工具：无需任何大模型 API Key，纯本地毫秒级完成**多格式文档解析、六维质量评分、岗位赛道识别、JD 语义匹配、项目防注水四维诊断、GitHub 仓库实时探活**以及**逐行红黄绿高亮批注**。

## 📸 界面预览

### 1. 综合竞争力评分、六维雷达图与人岗语义匹配
> 自动识别职业赛道与目标 JD 同义词（如 `Spring Boot ↔ spring微服务`、`Redis ↔ 分布式缓存`），输出综合评分与六维雷达图。

![综合竞争力评分与六维雷达图](docs/screenshots/01-overview-radar.png)

### 2. ML 质量预测溯源、实习含金量与项目四维诊断
> 展示初筛通过概率、正向高分特征词（`核心`、`主导`、`耗时` 等）、实习企业分档及项目 `L1–L4` 深度诊断。

![ML 质量预测与项目四维诊断](docs/screenshots/02-ml-and-projects.png)

### 3. 简历原文逐行高亮批注与针对性优化建议
> 逐行标注优异学术/开源背书（绿）、弱动词与缺量化表达（黄）、模板化课设预警（红），并支持历史修改分数追踪对比。

![逐行高亮批注与优化建议](docs/screenshots/03-annotations-and-tips.png)

---

## ⚖️ 为什么选择 Resume Scorer？

| 对比维度 | 传统纯关键词工具 | 通用大模型 API 套壳 | **Resume Scorer（本项目）** |
| :--- | :---: | :---: | :---: |
| **响应速度** | 极快（毫秒级） | 较慢（2–10 秒） | **毫秒级本地推理**（GitHub 探活 4s 自动降级） |
| **使用成本** | 免费 | 持续消耗 Token 费用 | **零大模型 API 消耗**，完全免费自部署 |
| **结果稳定性 & 可解释性** | 稳定但机械 | 评分波动大、黑盒打分 | **可复现概率校准 + 特征词权重溯源 + 逐行批注** |
| **防堆砌 & 防伪造** | 易被关键词堆砌刷高分 | 仅从文字面判断 | **Claim-Evidence 耦合检测 + GitHub API 实测探活** |
| **隐私安全** | 本地运行 | 简历需发往第三方 LLM | **支持完全离线本地运行，数据不外泄** |

---

## ✨ 核心亮点

- **📄 脏排版多格式解析**
  - 支持 **PDF**（PyMuPDF 双栏坐标防交错重排 + `pypdf` 备用 + 可选 RapidOCR 扫描件兜底）、**Word (`.docx` / `.doc`)**（遍历正文、表格、`w:txbxContent` 文本框及 Windows COM / `olefile` 降级）、**图片 (`.png` / `.jpg` / `.webp`)** 与 **TXT**。
- **📏 面向国内招聘的规则与批注引擎**
  - **STAR 量化去噪**：自动剔除年份日期、团队人数、`TOP250` 等非业务数字噪音，精确识别真实业务与性能收益指标。
  - **实习与白名单竞赛分档**：严格限定在实习/工作区块内识别 `T1/T2/T3` 企业背书（杜绝把项目里提到的 `OpenAI API`、`仿网易云` 误判为大厂实习）；依据教育部白名单赛事标准对 ACM/蓝桥杯/数模/CCF CSP 等进行 `T1–T4` 评级。
- **🔍 项目四维深度诊断 & GitHub 防伪**
  - 从**技术难度（L1–L4）、真实性防虚构、工程生命周期（5 阶段）、岗位匹配度**四维拆解每个项目；对空堆 `vLLM` / `CUDA` 等名词但无量化/痛点证据的项目自动触发防注水降级。
  - 并发调用 GitHub REST API 探活开源链接，自动辨别**原创活跃仓库 / Fork / 空壳（≤5KB）/ 404 不存在**。
- **🧠 去偏校准轻量 ML 模型群**
  - 在 135 份去偏平衡语料（屏蔽`学生`/`求职意向`/`至今`等身份模板伪特征词）上融合 TF-IDF 与 **10 维去模板化内容深度密度特征**，采用 `CalibratedClassifierCV` 概率校准 + 训练集内部 5 折 **OOF 自适应融合权重**，并分别比对校招/社招双基准质心。
  - 8 赛道岗位分类采用 `(1, 2)` n-gram TF-IDF + `LinearSVC` 温度缩放 Softmax；JD 匹配采用词/字符 n-gram 双对称 TF-IDF + 技术同义词归一化。

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    Input["简历上传/粘贴 + 目标 JD"] --> Parser["多格式解析器 (PDF双栏/Docx/Doc/OCR)"]
    Parser --> Rules["规则引擎 (结构/STAR/技能/实习区块/竞赛T1-T4)"]
    Parser --> ML["ML 引擎 (LinearSVC 8赛道 + 去模板化校准质量预测)"]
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

## 📊 公开基准评测

所有实验均严格区分训练集与测试集（`TfidfVectorizer` 仅在训练集/折内拟合，零数据泄露）：

| 评测基准 | 任务与划分 | 核心实测结果 |
| :--- | :--- | :--- |
| **FairCV 中文外部零样本盲测** | 59 份独立简历（仅用非 FairCV 本地 90 份训练） | 综合分 Spearman **ρ = 0.800**（线上模型 **0.817**）；8 赛道零样本 **Top-1: 98.3% (58/59), Top-2: 100.0%** |
| **中文互斥跨源迁移盲测** | 本地 90 份 ↔ FairCV 高低梯队 45 份（完全互斥） | 本地→FairCV: **Acc 86.67% \| AUC 99.01%**；FairCV→本地: **Acc 86.67% \| AUC 94.32%**（结构单模由 46–51% 提升至 79–80%） |
| **Meghdad-DTU 24 类岗位识别** | 官方 Train 1,737 → Test 497（24 个跨行业岗位） | `Calibrated LinearSVC` **Top-1: 71.03% \| Top-3: 89.13% \| Weighted-F1: 70.82%** |
| **netsol 简历-JD 匹配与评分** | 392 组简历-JD 对（80/20 划分：Train 313 / Test 79） | 无监督 `JDMatcher` **AUC 79.12% \| ρ = 0.619**；有监督 OOF 集成 **Acc 96.20% \| AUC 99.87% \| Brier 0.0327** |
| **SantoshDN 录用决策盲测** | 1,000 条（Train 800 / Test 200，**排除 AI Score 入模**） | OOF 自适应集成 (`0.0/1.0`) **Acc 96.50% \| AUC 99.55% \| Brier 0.0247**，与独立 AI Score **ρ = 0.916** |

<details>
<summary>点击展开：查看全部 6 组公开基准完整消融数据、固定平权 vs OOF 自适应对比及局限性分析</summary>

1. **本地去偏平衡中文语料（135 份：正 74 / 负 61）**
   - 5 折 CV：`Acc = 99.26% | F1 = 99.33% | AUC = 99.91% | Brier = 0.0274`（学得 OOF 权重 `text=0.75 / struct=0.25`，Brier 优于固定 50/50 的 `0.0281`）
   - 80/20 留出测试（n=27）：`Acc = 100.00% | F1 = 100.00% | AUC = 100.00% | Brier = 0.0265`
2. **FairCV 59 份各梯队均分（严格零样本 vs 线上模型）**
   - 极低(11) `60.4 / 54.8` → 低(11) `64.3 / 56.9` → 中(14) `78.6 / 78.1` → 高(14) `79.5 / 79.6` → 极高(9) `81.1 / 81.0`；ML 通过率从 `31.3%` 单调升至 `82.1%`。
3. **OOF 自适应融合 vs 固定 50/50 消融对比**
   - `netsol`：固定 `50/50`（AUC `99.07%` / Brier `0.0684` / ρ `0.221`）→ OOF 自适应 `0.8/0.2`（**AUC `99.87%` / Brier `0.0327` / ρ `0.274`**）。
   - `SantoshDN`：纯文本单模失效（AUC `49.71%`），固定 `50/50`（Acc `96.00%` / Brier `0.0604` / ρ `0.782`）→ OOF 自适应 `0.0/1.0` 自动屏蔽失效文本分支（**Acc `96.50%` / Brier `0.0247` / ρ `0.916`**）。
4. **英文长文本天花板基准（能力边界诚实评估）**
   - `cnamuangtoun/resume-job-description-fit` 官方 Test 600 条：无监督 `JDMatcher` 区分 Good vs No Fit **ROC-AUC = 63.65%**（有监督 RF 2 分类 AUC = 68.13%）。
   - `AzharAli05/Resume-Screening-Dataset` 1,000 条（80/20）：Baseline TF-IDF + LogReg **Acc = 57.00% | AUC = 62.57%**。
   - **结论**：轻量级词面/TF-IDF 模型在结构规范与特征工程清晰的任务上极具性价比，但在复杂英文长文本的隐含语义推理上存在天然边界。

评测脚本与完整报告：[`evaluate_benchmarks.py`](data/public_benchmarks/evaluate_benchmarks.py) · [`evaluate_unseen_benchmarks.py`](data/public_benchmarks/evaluate_unseen_benchmarks.py) · [`benchmark_report.json`](data/public_benchmarks/benchmark_report.json) · [`unseen_benchmark_report.json`](data/public_benchmarks/unseen_benchmark_report.json)

</details>

---

## ☁️ 在线演示与一键部署

- **🌐 线上公网体验地址**：[https://resume-scorer-gtmi.onrender.com](https://resume-scorer-gtmi.onrender.com)（Render Singapore 节点免费容器托管；闲置休眠后首次请求约需 50 秒唤醒）

仓库已内置同时兼容 **Render** 与 **Hugging Face Spaces (Docker, 端口 `7860`)** 的标准容器配置，欢迎一键 Fork 部署你自己的实例：

- **方式 1：Render 免费一键部署（推荐）**

  [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/FF-maker046/resume-scorer)

  点击上方按钮登录 Render 后会自动读取 [`render.yaml`](render.yaml) 与 [`Dockerfile`](Dockerfile) 构建并分配公网 HTTPS 域名。

- **方式 2：Hugging Face Spaces 免费 Docker 部署**
  1. 在 [Hugging Face Spaces](https://huggingface.co/new-space) 新建 Space，SDK 选择 **Docker (Blank)**；
  2. 将本仓库代码（含 [`Dockerfile`](Dockerfile)）推送或关联至该 Space；
  3. 容器自动在端口 `7860` 启动服务并生成公网访问页面。

---

## 🚀 本地快速启动

### 1. 本地 Python 运行

```bash
git clone https://github.com/FF-maker046/resume-scorer.git
cd resume-scorer
pip install -r requirements.txt
# （可选）启用扫描件 PDF / 图片 OCR 或 Windows .doc COM 解析
# pip install -r requirements-optional.txt

python run.py
# Windows 若使用 py 启动器: py run.py
```

启动后访问：[http://127.0.0.1:8000](http://127.0.0.1:8000)

### 2. Docker 本地运行

```bash
docker build -t resume-scorer .
docker run -p 7860:7860 resume-scorer
```

### 3. 环境变量、测试与模型重训

```bash
# （可选）配置 GitHub Token 提升开源仓库探活 API 速率限制
export GITHUB_TOKEN=your_github_personal_access_token

# 运行全部 14 项单元测试与 API 回归测试
python -m unittest discover -s tests -v

# （可选）重新平衡语料、训练校准模型与跑公开基准评测
python data/balance_corpus.py
python train_model.py
python data/public_benchmarks/evaluate_benchmarks.py
```

---

<details>
<summary>📂 点击查看项目目录结构</summary>

```text
resume-scorer/
├── .github/workflows/
│   └── ci.yml                              # GitHub Actions 自动回归测试
├── app/
│   ├── main.py                             # FastAPI 入口（lifespan 预热、线程池异步化、10MB 上传限制）
│   ├── models/
│   │   └── quality_model.joblib            # 校准质量分类模型、OOF 融合权重与双模态质心
│   ├── scorer/
│   │   ├── parser.py                       # PDF(双栏/OCR)/Word(.docx/.doc)/图片/TXT 解析器
│   │   ├── rules.py                        # 规则引擎（结构、STAR量化、技能、实习分档、竞赛T1-T4、逐行批注）
│   │   ├── project_evaluator.py            # 项目四维诊断（L1-L4、防概念堆砌、GitHub 实时探活）
│   │   └── ml_model.py                     # LinearSVC 8赛道分类、去模板化质量评估、双对称 JDMatcher
│   └── static/
│       └── index.html                      # 响应式 Web 前端、雷达图与本地历史对比
├── data/
│   ├── balance_corpus.py                   # 正负语料校招/社招平衡脚本
│   ├── merge_faircv.py                     # FairCV 去偏合并脚本
│   ├── rebuild_corpus.py                   # 原始语料清洗扩充脚本
│   ├── resumes_corpus.json                 # 去偏平衡中文简历语料库（135 份）
│   └── public_benchmarks/                  # 6 组公开基准获取、评测脚本与 JSON 报告
├── docs/screenshots/                       # README 展示高清界面截图
├── tests/                                  # 14 项单元测试与 API 回归测试
├── Dockerfile                              # 兼容 HF Spaces (7860) 与 Render ($PORT) 的生产镜像
├── .dockerignore
├── render.yaml                             # Render 一键 Blueprint 部署配置
├── train_model.py                          # 模型训练、OOF 权衡寻优与概率校准脚本
├── run.py                                  # 本地一键启动脚本
├── requirements.txt                        # 核心运行依赖
└── requirements-optional.txt               # OCR / Windows COM / 测试可选依赖
```

</details>

## 📄 开源许可

本项目基于 [MIT License](https://opensource.org/licenses/MIT) 开源。
