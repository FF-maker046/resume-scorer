"""
Machine Learning module for resume analysis.
Includes:
1. Job Role Classification (TF-IDF + LogisticRegression)
2. Job Description (JD) Semantic Matching (TF-IDF + Cosine Similarity)
3. Resume Quality Classifier & Benchmark Centroid (Trained on Positive/Negative corpus)
"""
import os
import re
from typing import Dict, List, Any, Optional
import jieba
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC

from app.scorer.rules import (
    SKILL_CATEGORIES,
    evaluate_sections,
    evaluate_quantification,
    extract_skills,
    evaluate_readability_and_length
)


_NEUTRAL_PENALTY_SKIP_WORDS = {
    "python", "java", "sql", "mysql", "redis", "linux", "git", "docker", "c++", "golang",
    "数据库", "运维", "开发", "编程", "编写", "常用", "工具", "框架", "接口", "测试",
    "前端", "后端", "页面", "系统", "数据", "代码", "文档", "服务器", "软件", "平台",
    "应用", "模块", "功能", "设计", "界面", "项目", "技术", "工程", "服务", "网络",
    "管理", "学习", "环境", "相关", "以上", "一个", "部分", "主要"
}
for _cat_skills in SKILL_CATEGORIES.values():
    for _sk in _cat_skills:
        _NEUTRAL_PENALTY_SKIP_WORDS.add(_sk.lower())
        for _part in re.split(r"[\s/]+", _sk.lower()):
            if _part:
                _NEUTRAL_PENALTY_SKIP_WORDS.add(_part)


# Common Chinese, English, and demographic/template noise stopwords for de-biased resume modeling
STOPWORDS = set([
    "的", "了", "和", "与", "及", "在", "等", "进行", "负责", "参与", "熟练", "熟悉",
    "精通", "掌握", "具有", "能够", "以及", "并", "中", "对", "为", "以", "使用",
    "通过", "有", "良好", "经验", "能力", "相关", "工作", "主要", "基于", "完成",
    # Identity / boilerplate / format noise words (prevent spurious student/template bias)
    "学生", "在读", "应届", "求职", "求职意向", "意向", "期望", "希望", "机会",
    "至今", "一个", "个人", "简历", "本人", "联系方式", "姓名", "性别", "年龄",
    "学历", "专业", "学院", "大学", "本科", "硕士", "博士", "毕业", "院校",
    "电话", "邮箱", "手机", "地址", "城市", "行业", "公司", "部门", "团队",
    "项目", "时间", "目前", "期间", "任职", "岗位",
    "the", "and", "or", "in", "to", "of", "a", "for", "with", "on", "at",
    "edu", "cn", "com", "qq", "163", "126", "gmail", "http", "https", "www"
])


def jieba_tokenize(text: str) -> List[str]:
    """Tokenize text using jieba, filtering punctuation and stopwords."""
    words = jieba.cut(text)
    tokens = []
    for w in words:
        w_clean = w.strip().lower()
        if len(w_clean) >= 2 and w_clean not in STOPWORDS and not re.match(r"^[\d\W_]+$", w_clean):
            tokens.append(w_clean)
    return tokens


# Training data seeds for 8 core career roles (balanced 10 seeds per track)
CORPUS_SEEDS = {
    "后端开发": [
        "熟练掌握 Java 基础，深入理解 JVM 内存模型、垃圾回收机制、类加载机制及多线程高并发编程",
        "熟练使用 Spring Boot, Spring Cloud, MyBatis 微服务架构，具备微服务拆分与治理经验",
        "精通 MySQL 关系型数据库，具备 SQL 调优、索引优化、分库分表及主从复制实践经验",
        "熟悉 Redis 核心数据结构，精通缓存击穿、缓存穿透、缓存雪崩的解决方案及分布式锁实现",
        "掌握 Kafka, RabbitMQ, RocketMQ 等主流消息中间件，具备消息幂等性处理与分布式事务 Seata 经验",
        "精通 Python FastAPI, Django 框架，熟练构建高吞吐 RESTful API 与异步任务队列",
        "熟练使用 Golang 语言，理解 Goroutine 调度原理、Channel 通信机制，具备高性能网络编程经验",
        "熟练掌握 Linux 常用操作与 Shell 脚本编写，精通 Docker 容器化技术及 Kubernetes 集群部署",
        "具备系统架构设计能力，主导高并发系统重构，优化核心接口响应耗时降低 50%，QPS 提升至 10000+",
        "精通全栈后端接口设计与分布式网关限流熔断，熟练使用 gRPC, Netty, Etcd 构建高可用分布式服务"
    ],
    "前端开发": [
        "精通 HTML5, CSS3, JavaScript ES6+ 语法，深入理解事件循环、原型链及闭包机制",
        "熟练使用 Vue3, Vue2, Pinia, Vue Router，理解响应式原理及虚拟 DOM 渲染过程",
        "熟练掌握 React 18, React Hooks, Redux Toolkit，具备大型单页面应用架构设计与组件库封装经验",
        "精通 TypeScript，熟练编写高类型安全的业务代码与公共工具函数",
        "熟悉 Webpack, Vite 等现代前端工程化构建工具，具备打包体积压缩与首屏加载速度优化经验",
        "熟练使用 Tailwind CSS, Sass, Less 等预处理器，具备自适应与移动端响应式布局设计经验",
        "熟悉微信小程序开发流程，熟练对接微信支付、分享、定位等开放平台接口",
        "掌握前端性能监控、Core Web Vitals 指标优化，主导首屏 FCP 从 2.5s 优化至 0.8s",
        "精通 Next.js, Nuxt 服务端渲染 SSR 与微前端架构（qiankun/Module Federation）落地实战",
        "具备 WebGL, Three.js, ECharts 数据可视化及 Canvas 协同编辑与虚拟滚动长列表性能优化经验"
    ],
    "数据与算法": [
        "熟练掌握机器学习经典算法：逻辑回归、支持向量机、决策树、随机森林及梯度提升树 XGBoost, LightGBM",
        "熟练使用 PyTorch, TensorFlow 深度学习框架，掌握 CNN, RNN, Transformer 架构及预训练模型微调",
        "熟练使用 Pandas, NumPy, Scikit-Learn 进行大规模特征工程、数据清洗、归一化及异常值检测",
        "熟悉自然语言处理 NLP 技术，包括文本分类、命名实体识别 NER、语义匹配及大语言模型 LLM Prompt Engineering",
        "精通 SQL 数据分析，熟练掌握窗口函数、多表关联，具备 Hive, Spark, Flink 大数据离线与实时计算经验",
        "具备推荐系统召回与排序模型构建经验，主导点击率 CTR 预估模型迭代，使核心推荐指标提升 18%",
        "熟悉模型评估指标：AUC, ROC, Precision, Recall, F1-score, NDCG，具备严谨的模型实验与分析能力",
        "精通 RAG 检索增强生成架构、向量数据库 FAISS/Milvus、BGE 重排模型及 LoRA/SFT 大模型微调",
        "熟悉计算机视觉 CV 目标检测 YOLO、语义分割、多模态图文对齐与 TensorRT/ONNX 模型量化加速",
        "具备 vLLM/Triton 大模型推理吞吐调优、Speculative Decoding 与分布式训练优化经验"
    ],
    "C++与嵌入式": [
        "精通 Modern C++17/20（智能指针、右值引用、模板元编程、无锁并发队列），深入理解 STL 源码与内存管理",
        "熟悉 Linux 内核网络栈与高并发 I/O 多路复用（epoll, io_uring, Reactor 模型），具备百万连接服务开发经验",
        "熟练使用 CMake, GDB, Valgrind, ASan, Perf 进行系统内存泄漏排查与 CPU 热点 Profiling",
        "掌握 ARM Cortex-M/R、STM32、FreeRTOS 实时操作系统与嵌入式 Linux 底层驱动开发",
        "熟悉 CAN总线、SPI、I2C、DMA 零拷贝传输机制，具备汽车电子或物联网硬件调优经验",
        "独立实现关系型数据库存储引擎 Buffer Pool 与 B+ 树并发控制，或扩展操作系统内核虚拟内存写时复制",
        "熟悉 CUDA C++ 并行计算、共享内存访存优化与高性能算子 Kernel 编写，具备异构加速经验",
        "精通 DPDK 用户态协议栈、零拷贝网络转发与低延迟交易/音视频底层服务架构研发",
        "熟练开发 Linux 字符设备驱动、设备树 DTS 配置、U-Boot 移植与 Yocto 嵌入式系统裁剪",
        "具备跨平台 C/C++ 高性能基础设施开发能力，熟练处理多线程死锁、缓存伪共享与内存对齐优化"
    ],
    "客户端开发": [
        "精通 Android 开发与 Kotlin/Java 语言，深入理解 Handler、Binder、AMS 底层机制与 Jetpack 组件架构",
        "熟练掌握 iOS 开发（Swift, Objective-C, Combine），具备卡顿掉帧治理与离屏渲染优化经验",
        "熟悉 Flutter, React Native 等跨端框架，能够构建高帧率、低内存占用的移动端核心应用",
        "深入掌握移动端冷启动加速、OOM 崩溃率压降、LeakCanary 内存治理与包体积裁剪实战",
        "熟练使用 NDK, JNI 与 FFmpeg 进行音视频硬解码、推拉流播放器内核研发与首帧耗时优化",
        "精通鸿蒙 HarmonyOS NEXT 与 ArkTS 声明式 UI 开发，具备多端分布式流转与元服务开发经验",
        "熟悉移动端网络库 OkHttp/NSURLSession 弱网优化、HTTPDNS 与断点续传长连接保活机制",
        "掌握 OpenGL ES, Metal 图形渲染管线、滤镜特效开发与端侧 AI 模型部署推理",
        "具备大型 App 组件化/插件化架构演进经验，熟练使用 Gradle/CocoaPods 提升编译构建效率",
        "精通移动端自动化卡顿监控、ANR 堆栈归因分析及 FPS 掉帧治理实战"
    ],
    "网络安全": [
        "深入理解常见 Web 安全漏洞原理与利用手法（SQL注入、XSS、CSRF、SSRF、反序列化、逻辑漏洞）",
        "熟悉内网横向移动、红蓝对抗渗透测试与代码静态/动态审计（Fuzzing），具备漏洞挖掘与 CVE 发现经验",
        "熟练掌握 BurpSuite, Metasploit, Cobalt Strike 等攻防工具及 Python 自动化安全漏洞检测脚本开发",
        "熟悉企业级安全产品架构，包括 WAF 规则调优、RASP 运行时应用保护、HIDS 主机入侵检测与 eBPF 零拷贝采集",
        "具备高危安全事件应急响应、木马查杀与流量溯源分析能力，了解 ATT&CK 威胁模型",
        "熟练掌握二进制逆向工程、IDA Pro、GDB PWN 漏洞利用与固件安全分析能力",
        "熟悉云原生 Kubernetes 容器逃逸防护、零信任身份认证体系及 DevSecOps 安全左移流水线",
        "深入研究深度学习对抗攻击与模型安全加固，具备 AIGC 内容安全与大模型提示注入防护经验",
        "精通静态代码扫描 AST/污点分析引擎规则编写（CodeQL/Semgrep），大幅降低高危漏洞逃逸率",
        "具备等保合规建设、威胁情报关联分析及 SOC 安全运营中心自动化响应剧本编写经验"
    ],
    "测试与运维": [
        "熟练掌握软件测试理论与测试用例设计方法（等价类划分、边界值分析、因果图法）",
        "熟练使用 Python + Pytest / Unittest 编写自动化接口测试脚本，具备持续集成流水线搭建经验",
        "熟练使用 Selenium, Playwright 进行 Web UI 自动化回归测试，降低手工测试成本 60%",
        "掌握 JMeter, LoadRunner 等性能压测工具，精通性能瓶颈排查、并发线程压测与分析报告撰写",
        "精通 Linux 操作系统，熟练配置 Nginx 反向代理、负载均衡、SSL 证书及日志分析",
        "熟悉 CI/CD 流程，熟练使用 Git, Jenkins, GitHub Actions 搭建自动化打包部署流水线",
        "熟悉 Prometheus + Grafana 监控报警系统搭建，保障生产环境高可用性与故障快速定位",
        "精通 Kubernetes 容器编排、Helm Chart 模板管理、服务网格 Istio 与多云集群弹性伸缩 SRE 运维",
        "具备混沌工程故障演练平台建设与自动化故障自愈能力，有效缩短核心服务 MTTR 恢复耗时",
        "熟练使用 Ansible, Terraform 基础设施即代码（IaC）工具与 ELK/Loki 日志聚合分析体系"
    ],
    "产品与运营": [
        "主导互联网产品从 0 到 1 的全生命周期规划与落地，输出高质量 PRD 产品需求文档与功能流程图",
        "精通 Axure, Figma, Sketch 高保真原型设计工具，具备出色的用户体验与交互设计嗅觉",
        "负责用户增长策略制定与漏斗转化率分析，精通 A/B 测试设计、核心指标拆解与数据埋点规划",
        "具备出色的跨部门沟通协同与项目管理能力，推进敏捷开发 Scrum 流程，确保产品按期迭代上线",
        "深入洞察用户痛点，主导用户深度访谈与竞品调研，输出行业分析报告并指导产品战略布局",
        "主导核心业务流程改版，提升新用户次日留存率 12%，用户付费转化率提升 25%",
        "具备 B 端 SaaS 产品权限架构、复杂工作流引擎与商业化计费体系规划经验",
        "主导 AI 大模型产品落地与 Prompt 工作流设计，构建知识库评测体系并显著提升用户采纳率",
        "精通互联网精细化运营体系搭建（拉新、促活、留存、裂变转化），具备千万级活动统筹经验",
        "擅长 SQL 与 BI 看板自助取数归因分析，能够基于数据异动快速制定策略优化业务 ROI"
    ]
}


def optimize_ensemble_weights(
    p_text_oof: np.ndarray,
    p_struct_oof: np.ndarray,
    y_true: np.ndarray
) -> Dict[str, float]:
    """
    Grid-search convex combination weights (w_text, w_struct) minimizing OOF LogLoss.
    Preserves a [0.20, 0.80] hedge range when both branches are strong (AUC >= 0.70),
    and allows full [0.0, 1.0] pruning if one branch is weak or uninformative.
    """
    try:
        if len(np.unique(y_true)) == 2:
            auc_t = float(roc_auc_score(y_true, p_text_oof))
            auc_s = float(roc_auc_score(y_true, p_struct_oof))
        else:
            auc_t, auc_s = 0.5, 0.5
    except Exception:
        auc_t, auc_s = 0.5, 0.5

    if auc_t >= 0.70 and auc_s >= 0.70:
        grid = np.linspace(0.20, 0.80, 13)
        reg = 0.005
    else:
        grid = np.linspace(0.0, 1.0, 21)
        reg = 0.002

    best_w = 0.5
    best_loss = float("inf")
    for w in grid:
        p_mix = np.clip(w * p_text_oof + (1.0 - w) * p_struct_oof, 1e-6, 1.0 - 1e-6)
        loss = float(log_loss(y_true, p_mix, labels=[0, 1])) + reg * float((w - 0.5) ** 2)
        if loss < best_loss:
            best_loss = loss
            best_w = float(w)
    return {
        "text": round(best_w, 2),
        "struct": round(1.0 - best_w, 2)
    }


class RoleClassifier:
    """Predicts career track role probabilities using LinearSVC margins + temperature-scaled Softmax."""
    def __init__(self):
        self.roles = list(CORPUS_SEEDS.keys())
        self.vectorizer = TfidfVectorizer(
            tokenizer=jieba_tokenize,
            token_pattern=None,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=2000
        )
        self.clf = LinearSVC(C=1.0, class_weight="balanced")
        self._train()

    def _train(self):
        texts = []
        labels = []
        for role, samples in CORPUS_SEEDS.items():
            for s in samples:
                texts.append(s)
                labels.append(role)
        X = self.vectorizer.fit_transform(texts)
        self.clf.fit(X, labels)

    def predict(self, text: str) -> List[Dict[str, Any]]:
        X_test = self.vectorizer.transform([text])
        margins = np.asarray(self.clf.decision_function(X_test)[0], dtype=float)
        logits = margins * 3.0
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / (np.sum(exp_l) + 1e-12)
        classes = self.clf.classes_

        results = []
        for role, prob in zip(classes, probs):
            results.append({
                "role": str(role),
                "confidence": round(float(prob) * 100, 1)
            })

        results.sort(key=lambda x: x["confidence"], reverse=True)
        return results


_WEAK_DEPTH_RE = re.compile(
    r"基础掌握|了解基础|基本了解|初步了解|了解|参与了|协助|做过|校级三等奖|课设|课程设计|简单爬虫|管理系统|"
    r"日常维护|增删改查|CRUD|基础概念|协助完成|负责日常|切图|手工测试|维护老"
)
_HARDCORE_DEPTH_RE = re.compile(
    r"主导|架构|高并发|分布式|调优|重构|QPS|TPS|P99|压测|自研|内核|算子|微调|LoRA|RAG|论文|顶会|一作|专利|开源|万\+|亿|百万|"
    r"高可用|并发|千万|吞吐|延迟|下降|缩短|性能优化|集群|容灾|从0到1|发表"
)


def extract_structural_features(text: str) -> np.ndarray:
    """De-templated 10-dim content depth & density features (invariant to raw contact/length templates)."""
    sections = evaluate_sections(text)
    quant = evaluate_quantification(text)
    skills = extract_skills(text)
    readability = evaluate_readability_and_length(text)

    weak_hits = len(_WEAK_DEPTH_RE.findall(text))
    hardcore_hits = len(_HARDCORE_DEPTH_RE.findall(text))
    len_scale = max(0.5, readability["char_count"] / 600.0)

    features = [
        min(1.0, (quant["quant_count"] / len_scale) / 3.5),          # 1. 单位长度量化密度
        min(1.0, (quant["action_count"] / len_scale) / 4.5),         # 2. 单位长度强行动词密度
        min(1.0, (quant["star_count"] / len_scale) / 2.5),           # 3. 单位长度 STAR 密度
        min(1.0, (hardcore_hits / len_scale) / 5.0),                 # 4. 单位长度硬核深度词密度
        min(1.0, (weak_hits / len_scale) / 4.0),                     # 5. 单位长度弱表达词密度
        hardcore_hits / (hardcore_hits + weak_hits + 1.0),           # 6. 硬核词净占比（无量纲）
        weak_hits / (hardcore_hits + weak_hits + 1.0),               # 7. 弱表达词净占比（无量纲）
        quant["star_count"] / max(1.0, quant["action_count"] + 1.0), # 8. 行动句量化转化率（无量纲）
        min(1.0, skills["total_count"] / 10.0),                      # 9. 技能覆盖广度
        sections["score"] / 100.0,                                   # 10. 板块结构完整度
    ]
    return np.array(features, dtype=float)


class QualityEvaluator:
    """
    Evaluates resume quality against the positive/negative training corpus.
    Provides:
    - ML Pass Probability (初筛通过率预测)
    - Benchmark Centroid Similarity (大厂高分基准相似度)
    - Positive & Penalty Signal Extraction
    """
    def __init__(self):
        self.model_path = os.path.join(os.path.dirname(__file__), "..", "models", "quality_model.joblib")
        self.bundle = None
        self._load_or_train()

    def _load_or_train(self):
        if not os.path.exists(self.model_path):
            from train_model import train
            train()
        self.bundle = joblib.load(self.model_path)

    def extract_structural_features(self, text: str) -> np.ndarray:
        return extract_structural_features(text)

    def evaluate(self, text: str, mode: str = "auto") -> Dict[str, Any]:
        vectorizer = self.bundle["vectorizer"]
        text_clf = self.bundle["text_clf"]
        struct_clf = self.bundle["struct_clf"]
        pos_centroid = self.bundle["pos_centroid"]
        vocab = np.array(self.bundle["vocab"])
        coefs = np.array(self.bundle["coefs"])

        # Determine evaluation mode (campus vs social)
        is_campus = any(k in text for k in ["至今", "在读", "本科", "硕士", "学院", "大学", "专业", "GPA", "gpa", "蓝桥杯", "竞赛", "奖学金", "研究生"])
        active_mode = "campus" if (mode == "campus" or (mode == "auto" and is_campus)) else "social"

        if active_mode == "campus":
            target_centroid = self.bundle.get("campus_centroid", pos_centroid)
            benchmark_label = "校招优质基准重合度"
            mode_desc = "在校生 / 校招求职模式"
        else:
            target_centroid = self.bundle.get("social_centroid", pos_centroid)
            benchmark_label = "社招成熟工程基准重合度"
            mode_desc = "社招 / 职场跳槽模式"

        # 1. Text & Structural ML Predictions (with OOF-learned adaptive ensemble weights)
        X_tfidf = vectorizer.transform([text])
        text_prob = float(text_clf.predict_proba(X_tfidf)[0][1])

        struct_feats = self.extract_structural_features(text)
        struct_prob = float(struct_clf.predict_proba([struct_feats])[0][1])

        weights = self.bundle.get("ensemble_weights", {"text": 0.5, "struct": 0.5})
        w_text = float(weights.get("text", 0.5))
        w_struct = float(weights.get("struct", 1.0 - w_text))
        ensemble_prob = w_text * text_prob + w_struct * struct_prob
        pass_rate = int(round(ensemble_prob * 100))

        # 2. Benchmark Centroid Cosine Similarity
        vec_norm = X_tfidf.toarray() / (np.linalg.norm(X_tfidf.toarray()) + 1e-9)
        raw_sim = float(np.dot(vec_norm, target_centroid.T)[0][0])
        benchmark_sim = int(min(100, max(5, round(raw_sim * 135))))

        # 3. Signals in candidate resume
        resume_tokens = set(jieba_tokenize(text))
        pos_signals = []
        neg_signals = []

        top_pos_indices = np.argsort(coefs)[::-1]
        for idx in top_pos_indices:
            w = vocab[idx]
            if w in resume_tokens and coefs[idx] > 0.05:
                pos_signals.append(f"{w} (+{coefs[idx]:.2f})")
                if len(pos_signals) >= 6:
                    break

        top_neg_indices = np.argsort(coefs)
        for idx in top_neg_indices:
            w = vocab[idx]
            if w in resume_tokens and coefs[idx] < -0.25 and str(w).lower() not in _NEUTRAL_PENALTY_SKIP_WORDS:
                neg_signals.append(f"{w} ({coefs[idx]:.2f})")
                if len(neg_signals) >= 5:
                    break

        if pass_rate >= 80:
            quality_level = "大厂通关级 (高通过率)"
        elif pass_rate >= 60:
            quality_level = "良好竞争力 (具备面试潜力)"
        else:
            quality_level = "初筛淘汰风险较高 (需重点改进)"

        return {
            "mode": active_mode,
            "mode_desc": mode_desc,
            "pass_rate": pass_rate,
            "quality_level": quality_level,
            "benchmark_similarity": benchmark_sim,
            "benchmark_label": benchmark_label,
            "positive_signals": pos_signals,
            "penalty_signals": neg_signals,
            "ensemble_weights": {"text": round(w_text, 2), "struct": round(w_struct, 2)},
            "model_metrics": self.bundle.get("metrics", {})
        }


# Technical Synonym Normalization Table for semantic JD matching
TECH_SYNONYMS = [
    (r"\bk8s\b", "kubernetes"),
    (r"容器化|容器编排", "docker"),
    (r"\bllm\b|大模型", "大语言模型"),
    (r"retrieval[- ]augmented|rag", "检索增强"),
    (r"spring\s*boot|springboot", "spring微服务"),
    (r"spring\s*cloud|springcloud", "spring微服务"),
    (r"\bgolang\b", "go语言"),
    (r"(?<![a-z])go(?![a-z])", "go语言"),
    (r"\btypescript\b|\bts\b", "typescript"),
    (r"\bjavascript\b|\bjs\b", "javascript"),
    (r"\bpytorch\b|\btensorflow\b", "深度学习框架"),
    (r"\blora\b|\bqlora\b|\bsft\b|微调", "模型微调"),
    (r"\bmysql\b|\bpostgresql\b|\bpgsql\b", "关系型数据库"),
    (r"\bredis\b|\bmemcached\b", "分布式缓存"),
    (r"\bkafka\b|\brabbitmq\b|\brocketmq\b", "消息队列"),
    (r"高并发|高吞吐|qps|tps", "高并发系统"),
    (r"ci/cd|持续集成|自动化部署", "cicd"),
    (r"向量库|向量数据库|faiss|milvus", "向量检索"),
]

JD_NOISE_WORDS = {
    "岗位", "职责", "要求", "任职", "以上", "本科", "硕士", "学历", "专业", "相关", "优先", "具备", "良好",
    "熟练", "熟悉", "掌握", "精通", "经验", "能力", "工作", "负责", "参与", "团队", "协作", "沟通", "规范",
    "代码", "技术", "系统", "开发", "工程师", "研发", "以及", "能够", "至少", "了解", "使用", "解决", "问题",
    "company", "team", "experience", "years", "skills", "work", "working", "role", "responsibilities",
    "requirements", "position", "benefits", "equal", "opportunity", "ability", "strong", "including",
    "looking", "join", "must", "preferred", "degree", "bachelor", "master", "plus", "will", "our", "we",
    "are", "is", "be", "have", "has", "can", "this", "that", "from", "all", "new", "their", "your", "they",
    "more", "other", "well", "job", "across", "ensure", "using"
}


def normalize_tech_terms(text: str) -> str:
    """Append canonical technical terms alongside synonyms so TF-IDF catches semantic equivalents."""
    lowered = text.lower()
    extra_tokens = []
    for pat, canonical in TECH_SYNONYMS:
        if re.search(pat, lowered):
            extra_tokens.append(canonical)
    if extra_tokens:
        return text + " " + " ".join(extra_tokens)
    return text


def _extract_canonical_skill_set(text: str) -> set:
    """Extract hard skills normalized via TECH_SYNONYMS for robust JD skill-coverage calculation."""
    norm = normalize_tech_terms(text)
    raw_skills = extract_skills(norm)["all_skills"]
    canonical = {s.lower() for s in raw_skills}
    lowered = text.lower()
    for pat, canon in TECH_SYNONYMS:
        if re.search(pat, lowered):
            canonical.add(canon)
    return canonical


class JDMatcher:
    """Evaluates semantic matching via dual symmetric TF-IDF cosines (word + char n-gram) and hard-skill coverage."""
    @staticmethod
    def match(resume_text: str, jd_text: str) -> Dict[str, Any]:
        if not jd_text or len(jd_text.strip()) < 10:
            return {
                "has_jd": False,
                "similarity_score": 0,
                "matched_keywords": [],
                "missing_keywords": [],
                "synonym_matches": [],
                "skill_coverage": None
            }

        norm_resume = normalize_tech_terms(resume_text)
        norm_jd = normalize_tech_terms(jd_text)

        # 1. Word-level symmetric TF-IDF cosine
        vectorizer = TfidfVectorizer(tokenizer=jieba_tokenize, token_pattern=None)
        try:
            tfidf_matrix = vectorizer.fit_transform([norm_resume, norm_jd])
            sim_w = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
        except Exception:
            sim_w = 0.25
            tfidf_matrix = None

        # 2. Char n-gram symmetric TF-IDF cosine (resilient to long English/Chinese morphology variations)
        try:
            char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            char_mat = char_vec.fit_transform([norm_resume.lower(), norm_jd.lower()])
            sim_c = float(cosine_similarity(char_mat[0:1], char_mat[1:2])[0][0])
        except Exception:
            sim_c = sim_w

        matched_kw = []
        missing_kw = []
        if tfidf_matrix is not None:
            feature_names = np.array(vectorizer.get_feature_names_out())
            jd_tfidf = tfidf_matrix[1].toarray()[0]
            resume_tfidf = tfidf_matrix[0].toarray()[0]

            valid_indices = [
                idx for idx in np.argsort(jd_tfidf)[::-1]
                if jd_tfidf[idx] > 0 and feature_names[idx] not in JD_NOISE_WORDS
            ][:25]
            for idx in valid_indices:
                kw = feature_names[idx]
                if resume_tfidf[idx] > 0.01:
                    matched_kw.append(kw)
                else:
                    missing_kw.append(kw)

        # 3. Core hard-skill coverage (displayed whenever >= 2 skills exist; weighted into score when >= 3)
        res_skills = _extract_canonical_skill_set(resume_text)
        jd_skills = _extract_canonical_skill_set(jd_text)
        skill_coverage_pct: Optional[int] = None
        skill_cov = 0.0
        if len(jd_skills) >= 2:
            skill_cov = len(res_skills & jd_skills) / len(jd_skills)
            skill_coverage_pct = int(round(skill_cov * 100))

        if len(jd_skills) >= 3:
            raw = 0.55 * sim_w + 0.30 * sim_c + 0.15 * skill_cov
        else:
            raw = 0.60 * sim_w + 0.40 * sim_c

        score = int(min(100, max(5, round((max(0.0, raw) ** 0.72) * 135))))

        # Detect cross-term synonym matches (terms bridged by canonical normalization)
        raw_resume_tokens = set(jieba_tokenize(resume_text))
        raw_jd_tokens = set(jieba_tokenize(jd_text))
        synonym_hits = []
        for pat, canonical in TECH_SYNONYMS:
            if re.search(pat, resume_text.lower()) and re.search(pat, jd_text.lower()):
                if canonical not in raw_resume_tokens or canonical not in raw_jd_tokens:
                    if canonical not in synonym_hits:
                        synonym_hits.append(canonical)

        return {
            "has_jd": True,
            "similarity_score": score,
            "cosine_similarity": round(sim_w, 3),
            "skill_coverage": skill_coverage_pct,
            "matched_keywords": matched_kw[:8],
            "missing_keywords": missing_kw[:8],
            "synonym_matches": synonym_hits[:5]
        }


# Singleton instances
_ROLE_CLASSIFIER: Optional[RoleClassifier] = None
_QUALITY_EVALUATOR: Optional[QualityEvaluator] = None


def get_role_classifier() -> RoleClassifier:
    global _ROLE_CLASSIFIER
    if _ROLE_CLASSIFIER is None:
        _ROLE_CLASSIFIER = RoleClassifier()
    return _ROLE_CLASSIFIER


def get_quality_evaluator() -> QualityEvaluator:
    global _QUALITY_EVALUATOR
    if _QUALITY_EVALUATOR is None:
        _QUALITY_EVALUATOR = QualityEvaluator()
    return _QUALITY_EVALUATOR


def compute_composite_score(
    rule_res: Dict[str, Any],
    role_preds: List[Dict[str, Any]],
    jd_res: Dict[str, Any],
    quality_res: Dict[str, Any],
    project_res: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Calculate overall weighted score and letter rating combining rules, internships, ML, project 4D & JD match."""
    sec_score = rule_res["sections"]["score"]
    contact_score = rule_res["contact"]["score"]
    quant_score = rule_res["quantification"]["score"]
    skills_score = rule_res["skills"]["score"]
    read_score = rule_res["readability"]["score"]
    intern_score = rule_res.get("internships", {}).get("score", read_score)
    bench_score = quality_res["benchmark_similarity"]
    ml_pass_score = quality_res["pass_rate"]
    proj_score = project_res["overall_score"] if (project_res and "overall_score" in project_res) else sec_score
    has_jd = bool(jd_res and jd_res.get("has_jd"))

    if has_jd:
        jd_score = jd_res["similarity_score"]
        total = (
            sec_score * 0.08 +
            contact_score * 0.04 +
            proj_score * 0.20 +
            quant_score * 0.13 +
            skills_score * 0.10 +
            intern_score * 0.05 +
            jd_score * 0.15 +
            bench_score * 0.12 +
            ml_pass_score * 0.13
        )
        radar_scores = {
            "结构规范度": sec_score,
            "项目深度质量": proj_score,
            "量化成果(STAR)": quant_score,
            "JD岗位匹配度": jd_score,
            "大厂基准重合(ML)": bench_score,
            "初筛通过预测(ML)": ml_pass_score
        }
    else:
        total = (
            sec_score * 0.10 +
            contact_score * 0.05 +
            proj_score * 0.22 +
            quant_score * 0.15 +
            skills_score * 0.13 +
            intern_score * 0.05 +
            bench_score * 0.15 +
            ml_pass_score * 0.15
        )
        radar_scores = {
            "结构规范度": sec_score,
            "项目深度质量": proj_score,
            "量化成果(STAR)": quant_score,
            "技能树匹配": skills_score,
            "大厂基准重合(ML)": bench_score,
            "初筛通过预测(ML)": ml_pass_score
        }

    overall_score = int(round(total))

    if overall_score >= 90:
        grade = "S"
        level = "卓越 (大厂通过率极高)"
    elif overall_score >= 80:
        grade = "A"
        level = "良好 (具备强竞争力)"
    elif overall_score >= 70:
        grade = "B"
        level = "中等 (存在明确优化空间)"
    elif overall_score >= 60:
        grade = "C"
        level = "及格 (建议针对性调整)"
    else:
        grade = "D"
        level = "待完善 (核心要素缺失)"

    return {
        "overall_score": overall_score,
        "grade": grade,
        "level": level,
        "has_jd_weighted": has_jd,
        "radar": radar_scores
    }
