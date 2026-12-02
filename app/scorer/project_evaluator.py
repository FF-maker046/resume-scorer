"""
Project Deep Evaluation Engine (项目四维深度诊断引擎):
Evaluates:
1. 岗位匹配度 (Relevance / Alignment)
2. 技术难度与深度 (Difficulty & Complexity: L1 基础入门 -> L4 架构创新)
3. 工程完成度 (Engineering Completeness: 架构设计 -> 核心编码 -> 测试压测 -> 部署上线 -> 文档开源)
4. 真实性与可信度 (Authenticity & Anti-Fabrication: 开源代码/量化指标可信/真实问题解决推导)
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Any, Optional, Tuple

# In-memory cache for GitHub API probes: (owner, repo) -> (timestamp, result_dict)
_GITHUB_CACHE: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
_GITHUB_CACHE_TTL = 600.0


def verify_github_repo(owner: str, repo: str, timeout: float = 4.0) -> Dict[str, Any]:
    """
    Lightweight online verification of a GitHub repository via Public REST API (no LLM tokens).
    Handles 200 (verified original/fork/empty shell), 404 (fake/deleted), and 403/network errors gracefully.
    """
    key = (owner.lower(), repo.lower())
    now = time.time()
    cached = _GITHUB_CACHE.get(key)
    if cached and (now - cached[0]) < _GITHUB_CACHE_TTL:
        return cached[1]

    url = f"https://api.github.com/repos/{owner}/{repo}"
    headers = {
        "User-Agent": "ResumeScorer/2.0",
        "Accept": "application/vnd.github+json"
    }
    token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            size_kb = int(data.get("size", 0))
            res = {
                "status": "verified",
                "owner": owner,
                "repo": repo,
                "html_url": data.get("html_url", f"https://github.com/{owner}/{repo}"),
                "is_fork": bool(data.get("fork", False)),
                "stars": int(data.get("stargazers_count", 0)),
                "size_kb": size_kb,
                "language": data.get("language") or "未知",
                "updated_at": (data.get("pushed_at") or "")[:10],
                "is_empty_shell": size_kb <= 5
            }
            _GITHUB_CACHE[key] = (now, res)
            return res
    except urllib.error.HTTPError as e:
        if e.code == 404:
            res = {
                "status": "not_found",
                "owner": owner,
                "repo": repo,
                "html_url": f"https://github.com/{owner}/{repo}",
                "reason": "HTTP 404 仓库不存在或为私有"
            }
            _GITHUB_CACHE[key] = (now, res)
            return res
        return {
            "status": "unavailable",
            "owner": owner,
            "repo": repo,
            "html_url": f"https://github.com/{owner}/{repo}",
            "reason": f"HTTP {e.code} 限流或暂不可访问"
        }
    except Exception as e:
        return {
            "status": "unavailable",
            "owner": owner,
            "repo": repo,
            "html_url": f"https://github.com/{owner}/{repo}",
            "reason": f"网络超时或离线 ({type(e).__name__})"
        }


# Level 1: 基础入门 Demo / 模板课设 (Toy & Coursework)
TOY_PROJECT_PATTERNS = [
    r"(?:图书|学生|员工|宿舍|教务|选课|成绩|超市|酒店|车辆|仓库)?\s*(?:信息)?管理系统",
    r"(?:简易|简单|个人|基础)?\s*(?:博客|留言板|记事本|待办|todolist|todo)",
    r"(?:豆瓣|网易云|淘宝|微博)?\s*(?:电影|音乐)?\s*(?:TOP250|top250|简单)?爬虫",
    r"(?:仿)?(?:网易云|微信|淘宝|京东|小米)\s*(?:前端)?(?:界面|官网|商城|静态页)",
    r"(?:计算器|天气预报|贪吃蛇|五子棋|俄罗斯方块)"
]

# Level 2: 常见教程复现 / API包装应用 (Tutorial & API Wrapper)
TUTORIAL_WRAPPER_PATTERNS = [
    r"(?:FGSM|快速梯度符号)\s*(?:对抗)?\s*(?:攻击)?\s*(?:演示|可视化|demo|Demo|小工具|系统)?",
    r"(?:LangChain|Streamlit|Gradio|FastAPI)?[^\n]{0,20}(?:调用|对接|接入|封装|使用)[^\n]{0,20}(?:大模型|LLM|OpenAI|Kimi|GPT|GLM|通义|文心|API|接口)[^\n]{0,20}(?:智能|简易)?(?:问答|对话|助手|聊天|机器人)",
    r"(?:Streamlit|Gradio)\s*(?:调用|对接|搭建)?\s*(?:大模型|问答|对话|助手|聊天)",
    r"(?:单机|单体|基础|简易)?\s*(?:商城|商城系统|商城后台|增删改查|CRUD)",
    r"(?:MNIST|CIFAR|Iris|波士顿房价|手写数字|猫狗)\s*(?:识别|分类|预测)\s*(?:demo|Demo|小项目|系统)?"
]

# Level 3: 工业级落地应用 / 知名硬核实训 (Industrial & Heavyweight Coursework)
INDUSTRIAL_HEAVYWEIGHT_PATTERNS = [
    # 算法与硬核攻防/推荐
    r"(?:PGD|C&W|AutoAttack|对抗训练|对抗鲁棒性|模型加固)",
    r"(?:RAG|检索增强).*(?:重排|Rerank|Cross-Encoder|混合检索|切片治理|长文档优化)",
    r"(?:LoRA|QLoRA|微调|Fine-tuning|DPO|RLHF|量化|AWQ|GPTQ|ONNX|TensorRT)",
    r"(?:CTR预估|DIN|DIEN|DSSM|BERT4Rec|协同过滤|召回排序|AUC调优)",
    # 名校硬核实训 (CMU 15-445, MIT 6.824, xv6)
    r"(?:CMU\s*15-445|BusTub|Buffer\s*Pool|B\+\s*Tree|LRU-K|火山模型|Volcano)",
    r"(?:MIT\s*6\.824|Raft|线性一致性|共识算法|网络分区|混沌工程)",
    r"(?:MIT\s*6\.S081|xv6|写时复制|虚拟内存分页|系统调用)",
    # 高并发核心工程
    r"(?:秒杀|防超卖|分布式锁|RedLock|Lua脚本|缓存穿透|布隆过滤器)",
    r"(?:分库分表|Sharding|读写分离|分布式事务|Seata|TCC|两阶段提交)",
    r"(?:Netty|自研RPC|连接池|心跳保活|异步编排)",
    r"(?:JMeter|压测|TPS\s*\d+|QPS\s*\d+|P99|性能瓶颈排查)"
]

# Level 4: 顶级自研 / AI Infra / 顶会SOTA (Top-Tier Architecture & SOTA Research)
TOP_TIER_SOTA_PATTERNS = [
    # AI Infra 与底层高性能算子
    r"(?:vLLM|TensorRT-LLM|PagedAttention|连续批处理|Continuous\s*Batching|推测解码|Speculative\s*Decoding)",
    r"(?:FlashAttention|Triton\s*算子|CUDA\s*算子|Shared\s*Memory\s*优化|算子融合|Kernel)",
    r"(?:Megatron|3D并行|流水线并行|张量并行|ZeRO-3|MFU调优)",
    # 顶会一作与学术SOTA
    r"(?:NeurIPS|ICML|CVPR|ICLR|ACL|KDD|AAAI|IJCAI).*(?:一作|SOTA|Spotlight|Oral)",
    r"(?:刷新世界纪录|开源.*(?:1000|2000|3000|Star|Stars))",
    # 工业级百万QPS与内核自研
    r"(?:百万级?\s*QPS|自研.*网关|自研.*存储引擎|eBPF.*零拷贝|DPDK.*协议栈|Linux内核模块)"
]

# Full Lifecycle signals
LIFECYCLE_SIGNALS = {
    "需求与架构选型": [r"需求分析", r"技术选型", r"从0到1", r"架构设计", r"全流程"],
    "核心实现与攻坚": [r"核心开发", r"独立负责", r"主导", r"实现", r"重构", r"算法", r"模型训练"],
    "质量验证与压测": [r"压测", r"JMeter", r"单元测试", r"回归", r"验证", r"指标", r"可视化展示"],
    "交付与部署上线": [r"上线", r"部署", r"Docker", r"Streamlit", r"Web应用", r"网页应用", r"持久化", r"演示"],
    "规范与开源维护": [r"github\.com", r"gitee\.com", r"README", r"说明文档", r"开源", r"软著"]
}


def extract_project_blocks(text: str) -> List[Dict[str, str]]:
    """Split resume text into distinct project blocks intelligently."""
    # Locate project section
    proj_sec_match = re.search(
        r"(?:【?\s*(?:项目经历|项目经验|项目介绍|主要项目|核心项目|开发经历|项目与开源经历|科研与项目|代表项目)\s*】?)([\s\S]*?)(?=【?\s*(?:教育背景|教育经历|专业技能|技能清单|工作经历|工作经验|实习经历|实习经验|工作与实习经历|获奖证书|荣誉奖项|竞赛经历|自我评价|个人总结)\s*】?|$)",
        text
    )

    if not proj_sec_match:
        # Avoid mis-splitting education/work dates as projects when no project section exists
        cleaned_lines = [
            ln.strip() for ln in text.splitlines()
            if ln.strip() and not re.search(r"^(?:姓名|电话|手机|邮箱|求职意向|教育背景|教育经历|毕业院校|GPA)\b", ln.strip(), re.I)
        ]
        fallback_text = "\n".join(cleaned_lines).strip() or text.strip()
        return [{"title": "综合实践经历", "raw_text": fallback_text}]

    proj_text = proj_sec_match.group(1).strip() or proj_sec_match.group(0)

    # Split by explicit date periods or numbered items
    splits = re.split(r"(?=\b\d{4}[\.\-/]\d{2}\s*[-~至到]\s*(?:\d{4}[\.\-/]\d{2}|至今)?)", proj_text)
    
    # If date split gave multiple blocks
    if len(splits) > 1 and len(splits[1].strip()) > 30:
        raw_blocks = [s.strip() for s in splits if len(s.strip()) > 30 and not re.match(r"^(?:项目经历|项目经验|主要项目|核心项目)$", s.strip())]
    else:
        # Fallback split by project titles/bullets
        lines = proj_text.split("\n")
        blocks = []
        cur = []
        for line in lines:
            line_s = line.strip()
            if not line_s or re.match(r"^【?\s*(?:项目经历|项目经验|主要项目|核心项目)\s*】?$", line_s):
                continue
            if re.search(r"^(?:\d+[\.、]|【|◆|●|#)\s*[\u4e00-\u9fa5A-Za-z0-9]", line_s) and cur:
                blocks.append("\n".join(cur))
                cur = [line_s]
            else:
                cur.append(line_s)
        if cur:
            blocks.append("\n".join(cur))
        raw_blocks = blocks

    if not raw_blocks:
        raw_blocks = [proj_text]

    projects = []
    for idx, b_text in enumerate(raw_blocks):
        # Extract and clean project title
        first_line = b_text.split("\n")[0].strip()
        # Remove leading dates
        cleaned_first = re.sub(r"^\d{4}[\.\-/]\d{2}\s*[-~至到]\s*(?:\d{4}[\.\-/]\d{2}|至今)?\s*", "", first_line)
        cleaned_first = re.sub(r"^\d+[\.、]\s*", "", cleaned_first)
        # Split by keywords like 描述, 技术栈, 【
        title_candidate = re.split(r"描述|技术栈|项目介绍|职责|【|\|", cleaned_first)[0].strip()
        
        # If title is too long or empty
        if not title_candidate or len(title_candidate) > 25:
            match = re.search(r"[A-Za-z0-9\u4e00-\u9fa5\s]{2,20}(?:系统|助手|平台|爬虫|引擎|应用|项目|小程序|APP)", cleaned_first)
            title = match.group(0).strip() if match else f"核心技术项目 {idx + 1}"
        else:
            title = title_candidate

        projects.append({
            "title": title,
            "raw_text": b_text
        })

    return projects


def _extract_github_owner_repo(text: str) -> Optional[Tuple[str, str]]:
    m = re.search(r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", text, re.I)
    if not m:
        return None
    owner, repo = m.group(1), re.sub(r"\.git$", "", m.group(2))
    # Clean trailing Chinese/punctuation artifacts if attached
    repo = re.sub(r"[,;，。；)）]+$", "", repo)
    return (owner, repo)


def evaluate_single_project(
    proj: Dict[str, str],
    target_role: str = "数据与算法",
    github_info: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    text = proj["raw_text"]
    title = proj["title"]

    # 1. 难度与深度评级 (Technical Difficulty & Depth: L1 -> L4)
    is_top_tier = any(re.search(p, text, re.I) for p in TOP_TIER_SOTA_PATTERNS)
    is_industrial = any(re.search(p, text, re.I) for p in INDUSTRIAL_HEAVYWEIGHT_PATTERNS)
    is_tutorial = any(re.search(p, text, re.I) for p in TUTORIAL_WRAPPER_PATTERNS)
    is_toy = any(re.search(p, text, re.I) for p in TOY_PROJECT_PATTERNS)

    # Claim-Evidence Coupling check to catch keyword stuffing
    has_specific_metrics = bool(re.search(
        r"(?<!TOP)\b\d+(?:\.\d+)?%|QPS\s*\d+|TPS\s*\d+|\d+\s*ms|\d+\s*毫秒|提升\s*\d+|降低\s*\d+|\d+(?:\.\d+)?\s*倍|AUC\s*0\.\d+|\d+\s*万",
        text, re.I
    ))
    evidence_terms = [w for w in ["针对", "痛点", "瓶颈", "解决", "优化", "重构", "引入", "缓解", "实现", "压测", "对比", "降低", "提升", "消除", "调度"] if w in text]
    dense_char_len = len(re.sub(r"\s+", "", text))
    has_evidence_chain = has_specific_metrics or (dense_char_len >= 85 and len(evidence_terms) >= 2)
    stuffing_warning = False

    if is_top_tier:
        if not has_evidence_chain:
            stuffing_warning = True
            tier = "L2"
            tier_title = "L2 疑似概念堆砌（缺乏细节佐证）"
            diff_score = 60
            diff_desc = "文本中出现了顶级技术词汇（如 vLLM/CUDA/顶会等），但缺少问题背景、实现细节与量化数据支撑，面试极易被深挖穿帮。"
            upgrade_tip = "⚠️ 防注水警告：切勿仅罗列高深名词！请补全‘面临什么瓶颈 -> 采用了何种具体算子/架构改造 -> 改造前后性能指标对比（如 TTFT 降低 XX%、吞吐提升 XX 倍）’。"
        else:
            tier = "L4"
            tier_title = "L4 顶级自研 / AI Infra / 顶会SOTA"
            diff_score = 96
            diff_desc = "具备顶级技术壁垒与底层突破（识别到底层算子/分布式训练/顶会科研等核心创新），达到大厂 SSP / 顶尖核心团队直通车水准。"
            upgrade_tip = "技术壁垒极高。建议重点梳理系统级架构权衡（如 GPU 访存局部性、分布式跨节点通信拓扑），准备应对首席架构师级别的深度面试追问。"
    elif is_industrial:
        if not has_evidence_chain:
            stuffing_warning = True
            tier = "L2"
            tier_title = "L2 疑似概念堆砌（缺乏细节佐证）"
            diff_score = 60
            diff_desc = "识别到高并发或硬核实训词汇，但描述过于简略，缺少具体解决方案与性能数据支撑。"
            upgrade_tip = "⚠️ 防注水警告：请补充针对痛点的具体落地细节与压测数据（如 QPS、P99 延迟或并发锁方案对比），否则面试官会质疑项目真实深度。"
        else:
            tier = "L3"
            tier_title = "L3 工业级落地 / 名校硬核实训"
            diff_score = 88
            diff_desc = "具备扎实工业级工程落地或名校硬核系统实现（覆盖关键复杂机制），在名企技术面试中具备强技术区分度。"
            upgrade_tip = "项目具备良好技术深度。建议在简历中进一步丰富‘极限压测指标、性能瓶颈 Profiling 耗时拆解’，用更硬核的数据说话。"
    elif is_tutorial:
        tier = "L2"
        tier_title = "L2 教程复现 / API包装应用"
        diff_score = 72
        diff_desc = "具备基础动手实践与流程打通能力，但整体属于开源教程复现或第三方 API 封装调用，在大厂技术面试中技术壁垒偏薄弱。"
        if re.search(r"FGSM|MNIST|CIFAR|手写数字|猫狗", text, re.I):
            upgrade_tip = "当前属于基础算法或安全实验教程复现。建议升级为高阶工程/科研闭环：引入更强基线对比与消融实验（如 PGD/AutoAttack 对抗加固），并在真实大规模数据集上量化收益。"
        elif re.search(r"Streamlit|Gradio|大模型|LLM|API|问答|对话", text, re.I):
            upgrade_tip = "当前属于基础的大模型 API 封装与前端演示。建议升级为企业级低延迟检索/推理架构：引入重排模型（Rerank）、长文档切片治理、缓存与并发流式压测（TTFT/P99）。"
        else:
            upgrade_tip = "建议深入底层原理，补充真实高并发压测、性能调优或复杂场景容灾逻辑，脱离单纯的教程代码复现范畴。"
    elif is_toy:
        tier = "L1"
        tier_title = "L1 入门Demo / 常见课设"
        diff_score = 58
        diff_desc = "属于基础入门或常见初学者爬虫/增删改查模板，在应届求职中同质化极其严重，名企技术初筛区分度极低。"
        upgrade_tip = "此项目在应届求职中同质化较为严重。建议在描述中强化‘反爬对抗/高并发异步/断点续传/自动化ETL入库’等进阶工程特性，或将其定位为辅助项目让位给核心技术项目。"
    else:
        tier = "L2"
        tier_title = "L2 基础业务项目"
        diff_score = 70
        diff_desc = "具备基本的开发链路，建议进一步深挖底层原理与性能调优环节。"
        upgrade_tip = "建议在项目中补充具体的技术难点攻坚过程与量化数据支撑。"

    # 2. 真实性与可信度 (Authenticity & Live GitHub Anti-Fabrication)
    has_github = _extract_github_owner_repo(text) is not None
    has_demo_url = bool(re.search(r"https?://[^\s]+", text))
    has_problem_solution = any(w in text for w in ["针对", "痛点", "瓶颈", "解决", "优化", "重构", "引入", "缓解", "清洗与预处理"])

    auth_score = 55
    auth_evidence = []
    if has_github:
        if github_info and github_info.get("status") == "verified":
            if github_info.get("is_empty_shell"):
                auth_score -= 10
                auth_evidence.append(f"⚠️ GitHub 仓库疑似空壳 ({github_info['size_kb']}KB)")
            elif github_info.get("is_fork"):
                auth_score += 5
                auth_evidence.append(f"⚠️ GitHub 仓库为 Fork 项目 ({github_info['language']})")
            else:
                auth_score += 25
                auth_evidence.append(
                    f"GitHub 实测存活 · 原创 ({github_info['language']}, ★{github_info['stars']}, {github_info['size_kb']}KB)"
                )
        elif github_info and github_info.get("status") == "not_found":
            auth_score -= 25
            auth_evidence.append("❌ GitHub 链接实测 404 不存在（极高风险）")
        else:
            auth_score += 18
            auth_evidence.append("已附带 GitHub 仓库链接（离线或限流暂未探活）")
    elif has_demo_url:
        auth_score += 15
        auth_evidence.append("附带在线演示/文档链接")

    if has_specific_metrics:
        auth_score += 15
        auth_evidence.append("具备具体量化指标佐证")

    if has_problem_solution:
        auth_score += 10
        auth_evidence.append("具备真实业务痛点分析与落地推导")

    if stuffing_warning:
        auth_score -= 25
        auth_evidence.append("⚠️ 疑似概念堆砌（缺细节证据链）")

    auth_score = max(15, min(100, auth_score))
    if auth_score >= 85:
        auth_level = "极高 (实测开源且数据翔实)"
    elif auth_score >= 70:
        auth_level = "良好 (有具体实现或开源支撑)"
    elif auth_score >= 50:
        auth_level = "一般 (缺乏代码地址或具体技术细节)"
    else:
        auth_level = "存疑 (链接失效或疑似空洞堆砌)"

    # 3. 完成度 (Completeness & Full Lifecycle)
    lifecycle_found = []
    for stage, pats in LIFECYCLE_SIGNALS.items():
        if any(re.search(p, text) for p in pats):
            lifecycle_found.append(stage)

    comp_score = min(100, int((len(lifecycle_found) / 5.0) * 100) + 15)

    # 4. 岗位匹配度 (Relevance across 8 career tracks)
    relevance_score = 78
    if "算法" in target_role or "数据" in target_role:
        if any(w in text for w in ["PyTorch", "FGSM", "LLM", "FAISS", "对抗", "大模型", "爬虫", "数据清洗", "算法", "Streamlit", "RAG", "CUDA", "Transformer", "AUC"]):
            relevance_score = 95
        elif any(w in text for w in ["Java", "Spring", "微服务"]):
            relevance_score = 65
    elif "后端" in target_role:
        if any(w in text for w in ["Java", "Spring", "MySQL", "Redis", "微服务", "并发", "API", "Go", "Golang", "Kafka", "网关", "Raft", "QPS"]):
            relevance_score = 95
        else:
            relevance_score = 70
    elif "前端" in target_role:
        if any(w in text for w in ["Vue", "React", "HTML", "CSS", "TypeScript", "Streamlit", "前端", "页面", "Vite", "Webpack"]):
            relevance_score = 95
        else:
            relevance_score = 65
    elif "C++" in target_role or "嵌入式" in target_role:
        if any(w in text for w in ["C++", "RTOS", "STM32", "ARM", "Linux", "CUDA", "内核", "驱动", "BusTub", "epoll", "DPDK", "CMake"]):
            relevance_score = 95
        else:
            relevance_score = 68
    elif "客户端" in target_role:
        if any(w in text for w in ["Android", "iOS", "Kotlin", "Swift", "Flutter", "鸿蒙", "App", "音视频", "FFmpeg"]):
            relevance_score = 95
        else:
            relevance_score = 68
    elif "安全" in target_role:
        if any(w in text for w in ["渗透", "漏洞", "WAF", "CTF", "对抗", "安全", "逆向", "审计", "RASP"]):
            relevance_score = 95
        else:
            relevance_score = 68
    elif "测试" in target_role or "运维" in target_role:
        if any(w in text for w in ["测试", "JMeter", "Pytest", "Selenium", "Docker", "K8s", "Kubernetes", "CI/CD", "监控"]):
            relevance_score = 95
        else:
            relevance_score = 70
    elif "产品" in target_role:
        if any(w in text for w in ["需求", "PRD", "原型", "用户增长", "A/B", "埋点", "Streamlit", "产品"]):
            relevance_score = 92
        else:
            relevance_score = 72

    # Composite project quality score
    proj_composite = int(diff_score * 0.32 + auth_score * 0.28 + comp_score * 0.22 + relevance_score * 0.18)

    # Append authenticity advice if missing link or dead link
    if github_info and github_info.get("status") == "not_found":
        upgrade_tip += " ❌ 警告：检测到简历中的 GitHub 链接实测返回 404，请检查链接拼写或将仓库设为公开（Public）。"
    elif not has_github and not has_demo_url and not stuffing_warning:
        upgrade_tip += " 另外建议在简历中附带公开可访问的 GitHub 仓库或在线 Demo 地址以增强工程可信度。"
    elif not has_specific_metrics and tier in ["L2", "L3"] and not stuffing_warning:
        upgrade_tip += " 另外建议补充具体的实验/压测数字（如延迟毫秒数、吞吐量或准确率变化），用数据支撑技术成果。"

    return {
        "title": title,
        "composite_score": proj_composite,
        "difficulty_tier": tier,
        "difficulty_title": tier_title,
        "difficulty_score": diff_score,
        "difficulty_desc": diff_desc,
        "authenticity_score": auth_score,
        "authenticity_level": auth_level,
        "authenticity_evidence": auth_evidence,
        "completeness_score": comp_score,
        "lifecycle_stages": lifecycle_found,
        "relevance_score": relevance_score,
        "stuffing_warning": stuffing_warning,
        "github_verification": github_info,
        "upgrade_tip": upgrade_tip
    }


def evaluate_all_projects(
    text: str,
    target_role: str = "数据与算法",
    verify_github: bool = True
) -> Dict[str, Any]:
    """Extract and comprehensively evaluate all resume projects with concurrent GitHub verification."""
    raw_projects = extract_project_blocks(text)
    if not raw_projects:
        raw_projects = [{"title": "核心技术项目", "raw_text": text}]

    github_infos: List[Optional[Dict[str, Any]]] = [None] * len(raw_projects)
    if verify_github:
        targets = {}
        for idx, p in enumerate(raw_projects):
            pair = _extract_github_owner_repo(p["raw_text"])
            if pair:
                targets[idx] = pair

        if targets:
            with ThreadPoolExecutor(max_workers=4) as executor:
                future_map = {
                    idx: executor.submit(verify_github_repo, owner, repo)
                    for idx, (owner, repo) in targets.items()
                }
                for idx, fut in future_map.items():
                    try:
                        github_infos[idx] = fut.result(timeout=4.5)
                    except Exception:
                        github_infos[idx] = None

    evaluated = [
        evaluate_single_project(p, target_role=target_role, github_info=github_infos[idx])
        for idx, p in enumerate(raw_projects)
    ]

    avg_score = int(sum(p["composite_score"] for p in evaluated) / len(evaluated))
    avg_diff = int(sum(p["difficulty_score"] for p in evaluated) / len(evaluated))
    avg_auth = int(sum(p["authenticity_score"] for p in evaluated) / len(evaluated))
    avg_comp = int(sum(p["completeness_score"] for p in evaluated) / len(evaluated))
    avg_rel = int(sum(p["relevance_score"] for p in evaluated) / len(evaluated))

    return {
        "overall_score": avg_score,
        "project_count": len(evaluated),
        "avg_difficulty": avg_diff,
        "avg_authenticity": avg_auth,
        "avg_completeness": avg_comp,
        "avg_relevance": avg_rel,
        "projects": evaluated
    }
