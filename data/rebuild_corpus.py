"""
Corpus Rebuild & Cleaning Script:
1. Backs up data/resumes_corpus.json -> data/resumes_corpus.bak.json
2. Strips noisy JobDeer/GeekCompany template placeholder resumes containing prompt comments & word-count lists
3. Preserves clean student, social, elite, and negative samples
4. Expands dataset with diverse realistic positive & negative resumes across 8 career tracks (~70 samples total).
"""
import json
import os
import shutil

DATA_DIR = os.path.dirname(__file__)
CORPUS_PATH = os.path.join(DATA_DIR, "resumes_corpus.json")
BACKUP_PATH = os.path.join(DATA_DIR, "resumes_corpus.bak.json")


ADDITIONAL_POSITIVE_SAMPLES = [
    # --- 后端开发 ---
    {
        "role": "后端开发",
        "label": 1,
        "is_student": True,
        "category": "campus_backend",
        "text": """刘宇轩 | 求职意向：Java/Go 后端研发工程师（校招）
电话：13611224455 | 邮箱：liuyx_cs@hust.edu.cn | 武汉
【教育背景】
2022.09 - 2026.06 华中科技大学 计算机科学与技术 本科（GPA: 3.78/4.00）
【专业技能】
* 精通 Go 与 Java 语言，深入理解 Goroutine 调度、GMP 模型与 JVM 垃圾回收调优
* 熟练使用 MySQL, Redis, Kafka, gRPC 进行高可用微服务系统设计与开发
* 熟悉 Docker 容器化及 Kubernetes 编排部署
【实习经历】
2025.06 - 2025.09 字节跳动 基础架构部 后端研发实习生
* 独立负责内容审核异步任务调度模块重构，采用 Kafka 延迟队列与幂等消费机制消除重复审核问题，日均处理 300 万+ 审核事件。
* 针对热点缓存雪崩隐患，引入本地缓存 + Redis 布隆过滤器，核心查询接口 P99 延迟从 140ms 降至 24ms。
【项目经历】
高并发分布式短链与统计分析平台
* 技术栈：Golang + Gin + Redis + MySQL + Kafka
* 使用雪花算法结合发号器生成全局唯一短码，解决海量写入热点，单机压测 QPS 突破 18000，系统可用性达 99.99%。"""
    },
    {
        "role": "后端开发",
        "label": 1,
        "is_student": False,
        "category": "social_backend",
        "text": """张泽华 | 资深后端工程师（4年经验）
手机：13922334455 | 邮箱：zhangzh_dev@163.com | 北京
【工作经历】
2022.05 - 至今 美团 到店事业群 高级后端研发工程师
* 主导核心订单中心分库分表架构演进，通过 ShardingSphere 与读写分离解决单表 8000 万行性能瓶颈，慢 SQL 告警减少 95%。
* 设计并落地分布式锁与 Seata TCC 分布式事务方案，保障跨库存与账户系统的资金一致性，大促峰值承载 32000 TPS 零资损。
2020.07 - 2022.04 携程 机票研发部 后端开发工程师
* 负责机票搜索聚合服务性能调优，利用 CompletableFuture 并行异步编排降低外部航司接口串行等待耗时，查询响应提速 62%。
【专业技能】
* Java, Spring Cloud, MySQL 索引与事务隔离深度调优, Redis 集群架构, Kafka, Docker/K8s"""
    },
    {
        "role": "后端开发",
        "label": 1,
        "is_student": True,
        "category": "campus_bigdata",
        "text": """陈思远 | 求职意向：大数据开发工程师
电话：13755667788 | 邮箱：chensy_bd@uestc.edu.cn | 成都
【教育背景】
2022.09 - 2026.06 电子科技大学 数据科学与大数据技术 本科
【实习与项目】
2025.07 - 2025.10 阿里云 大数据平台 实习生
* 基于 Flink + Kafka + ClickHouse 搭建实时用户行为数仓，解决高峰期背压阻塞，端到端写入延迟稳定在 1.5 秒内。
* 优化 Hive/Spark 离线 ETL 任务数据倾斜问题，通过加盐打散重组 Shuffle，核心宽表产出耗时从 4.5 小时缩短至 55 分钟，节省集群计算资源 40%。"""
    },
    # --- 前端开发 ---
    {
        "role": "前端开发",
        "label": 1,
        "is_student": False,
        "category": "social_frontend",
        "text": """林若溪 | 高级前端开发工程师（3年经验）
手机：13866778899 | 邮箱：linrx_fe@qq.com | 杭州
【工作经历】
2023.03 - 至今 小红书 社区前端团队 前端研发工程师
* 主导商家后台低代码表单引擎研发（React 18 + TypeScript + Vite），通过 JSON Schema 驱动与虚拟滚动列表，支撑万级表单节点流畅渲染（FPS 稳定 58+）。
* 推进核心 H5 活动页首屏性能治理，实施路由懒加载、Tree Shaking 与 WebP 渐进加载，FCP 从 2.4s 优化至 0.7s，构建包体积减小 48%。
【专业技能】
* 精通 TypeScript, React, Vue3, Pinia, Vite, Webpack, Node.js, 前端性能监控与工程化"""
    },
    {
        "role": "前端开发",
        "label": 1,
        "is_student": True,
        "category": "campus_frontend",
        "text": """许嘉诚 | 求职意向：前端研发实习/校招
电话：13544332211 | 邮箱：xujc_web@nju.edu.cn | 南京
【教育背景】
2022.09 - 2026.06 南京大学 软件工程 本科（GPA: 3.85/4.0）
【项目与开源经历】
在线协同文档与 Canvas 富文本编辑器（github.com/xujc/collab-editor）
* 技术栈：TypeScript + Vue3 + Vite + WebSocket + CRDT
* 针对多人同时编辑冲突痛点，基于 Yjs CRDT 算法与增量同步协议实现毫秒级光标与文本一致性协同，延迟低于 45ms。
* 使用 Web Worker 异步处理大文档词法高亮与导出 PDF，避免主线程长任务阻塞。"""
    },
    # --- 数据与算法 ---
    {
        "role": "数据与算法",
        "label": 1,
        "is_student": True,
        "category": "campus_llm_rag",
        "text": """周明哲 | 求职意向：大模型与 NLP 算法工程师（硕士校招）
电话：13988776611 | 邮箱：zhoumz_nlp@fudan.edu.cn | 上海
【教育背景】
2023.09 - 2026.06 复旦大学 人工智能 硕士（发表 ACL Findings 1 篇）
【实习经历】
2025.05 - 2025.10 腾讯 混元大模型团队 算法实习生
* 负责企业级长文档 RAG 检索增强系统精度优化：设计「BM25 稀疏检索 + BGE 稠密召回 + Cross-Encoder Rerank 重排」混合链路，问答准确率（Recall@5）从 71% 提升至 90.5%。
* 使用 QLoRA 与 DPO 对齐技术对 Qwen2.5-14B 进行垂直金融领域微调，并用 vLLM 部署 FP8 量化推理，吞吐提升 2.3 倍，P99 延迟降至 320ms。"""
    },
    {
        "role": "数据与算法",
        "label": 1,
        "is_student": True,
        "category": "campus_cv",
        "text": """黄一鸣 | 求职意向：计算机视觉 / 多模态算法工程师
手机：13699001122 | 邮箱：huangym_cv@zju.edu.cn | 杭州
【教育背景】
2023.09 - 2026.06 浙江大学 模式识别与智能系统 硕士
【科研与工程经历】
* 针对工业缺陷小目标漏检率高问题，重构 YOLOv8 特征金字塔与动态蛇形卷积模块，在公开缺陷数据集 mAP@0.5 提升 4.8%。
* 基于 TensorRT 对检测模型进行 INT8 校准量化与算子融合部署至 Jetson Orin，端到端推理帧率从 22 FPS 提升至 76 FPS，满足产线实时质检要求。"""
    },
    # --- C++ 与嵌入式 ---
    {
        "role": "C++与嵌入式",
        "label": 1,
        "is_student": True,
        "category": "campus_cpp",
        "text": """高远 | 求职意向：C++ 后台 / 基础架构研发（校招）
电话：13877665500 | 邮箱：gaoyuan_cpp@hitsz.edu.cn | 深圳
【教育背景】
2022.09 - 2026.06 哈尔滨工业大学 计算机科学与技术 本科
【专业技能】
* 精通 Modern C++17/20（智能指针、右值引用、模板元编程、无锁队列），熟悉 Linux 内核网络栈（epoll, io_uring）
* 熟练使用 CMake, GDB, Perf, ASan, Valgrind 进行性能剖析与内存泄漏定位
【核心项目经历】
基于 Reactor 模式的高性能 C++ 异步网络框架与 HTTP 服务器
* 自主实现基于 epoll ET 模式 + One Loop Per Thread + 时间轮定时器 + 环形缓冲区的异步并发架构。
* 针对频繁小内存分配引发的锁竞争，设计线程局部内存池，在 WebBench 压测下支撑 8 万+ 并发 QPS，内存碎片率降低 60%。"""
    },
    {
        "role": "C++与嵌入式",
        "label": 1,
        "is_student": False,
        "category": "social_embedded",
        "text": """马志强 | 资深嵌入式系统开发工程师
手机：13711009988 | 邮箱：mazq_emb@126.com | 深圳
【工作经历】
2022.04 - 至今 大疆 车载系统部 嵌入式软件工程师
* 负责基于 ARM Cortex-R5 与 FreeRTOS 的车规级域控制器底层驱动研发，优化 CAN-FD 与 SPI DMA 零拷贝传输机制，总线丢包率降至 0.001% 以下。
* 解决高负载下的任务优先级反转与中断响应延迟抖动，系统任务调度最坏响应延迟缩短至 45 微秒。
【专业技能】
* C/C++, ARM, STM32, FreeRTOS, Linux 驱动开发, CAN总线, SPI, I2C, DMA, 示波器与逻辑分析仪"""
    },
    {
        "role": "C++与嵌入式",
        "label": 1,
        "is_student": True,
        "category": "campus_kernel",
        "text": """郑思齐 | 求职意向：操作系统与 C++ 底层研发
电话：13933445566 | 邮箱：zhengsq_os@ustc.edu.cn | 合肥
【教育背景】
2022.09 - 2026.06 中国科学技术大学 计算机学院 本科（GPA: 3.9/4.0）
【硬核实训项目】
MIT 6.S081 xv6 操作系统内核扩展（github.com/zhengsq/xv6-labs）
* 深入理解 RISC-V 页表映射机制，独立实现写时复制（Copy-on-Write）Fork 与惰性内存分配，降低进程创建物理页占用 70%。
* 实现内核级多线程调度器与多核自旋锁死锁检测，通过全部官方极限并发测试用例。"""
    },
    # --- 客户端开发 ---
    {
        "role": "客户端开发",
        "label": 1,
        "is_student": False,
        "category": "social_android",
        "text": """林子豪 | 资深 Android 客户端开发工程师
电话：13855443322 | 邮箱：linzh_app@gmail.com | 北京
【工作经历】
2022.06 - 至今 字节跳动 抖音音视频团队 Android 研发工程师
* 主导短视频播放页冷启动与滑动卡顿治理：通过异步预加载、Looper IdleHandler 任务拆解与 LeakCanary 内存泄漏清零，冷启动耗时缩短 38%，线上 OOM 崩溃率下降至 0.02%。
* 基于 NDK/JNI 与 FFmpeg 封装跨端硬件编解码播放器内核，首帧起播耗时降低至 160ms。
【专业技能】
* Kotlin, Java, Android Jetpack, Handler/Binder 底层原理, Flutter, NDK, JNI, 音视频 FFmpeg"""
    },
    {
        "role": "客户端开发",
        "label": 1,
        "is_student": True,
        "category": "campus_ios_flutter",
        "text": """苏晓彤 | 求职意向：客户端开发工程师（iOS / Flutter）
手机：13622110099 | 邮箱：suxt_ios@sysu.edu.cn | 广州
【教育背景】
2022.09 - 2026.06 中山大学 软件工程 本科
【实习与项目】
2025.06 - 2025.09 网易 互娱移动研发中心 iOS 实习生
* 使用 Swift 与 Combine 重构直播间弹幕渲染管线，针对高频刷新掉帧问题引入离屏缓冲池，页面帧率从 41 FPS 提升至满帧 60 FPS，内存峰值下降 35%。
* 独立开发基于 Flutter 的跨端校园课表与笔记应用，覆盖 iOS/Android 双端，累计服务校内用户 6000+。"""
    },
    # --- 网络安全 ---
    {
        "role": "网络安全",
        "label": 1,
        "is_student": True,
        "category": "campus_sec",
        "text": """谢天宇 | 求职意向：网络安全工程师 / 红队渗透测试
电话：13966554433 | 邮箱：xiety_sec@xidian.edu.cn | 西安
【教育背景】
2022.09 - 2026.06 西安电子科技大学 网络与信息安全学院 本科
【竞赛与实践】
* 全国大学生信息安全竞赛（创新实践能力赛）全国一等奖（2025.08）
* 2025.06 - 2025.09 华为 安全产品部 安全攻防实习生
* 独立负责企业微服务网关自动化代码审计与动态模糊测试（Fuzzing）工具研发，累计发现并修复高危 SSRF 与反序列化漏洞 11 个（包含 2 个公开 CVE 编号）。
【专业技能】
* 精通 Web 安全（SQL注入/XSS/SSRF/反序列化）、内网渗透、BurpSuite、Python 安全脚本编写、WAF 与 RASP 防护原理"""
    },
    {
        "role": "网络安全",
        "label": 1,
        "is_student": False,
        "category": "social_sec",
        "text": """罗振 | 高级安全研发与应急响应工程师
手机：13577889900 | 邮箱：luozhen_sec@163.com | 上海
【工作经历】
2021.08 - 至今 蚂蚁集团 安全实验室 资深安全研发工程师
* 主导基于 eBPF 的容器运行时入侵检测（HIDS）探针自研，实现系统调用无侵入零拷贝采集，CPU 额外开销控制在 2.5% 以内，成功拦截多次线上容器逃逸攻击。
* 统筹公司级红蓝对抗演练与 RASP 运行时应用自我保护规则优化，高危漏洞平均应急响应时间缩短至 15 分钟。"""
    },
    # --- 测试与运维 ---
    {
        "role": "测试与运维",
        "label": 1,
        "is_student": True,
        "category": "campus_qa",
        "text": """吴佳妮 | 求职意向：测开 / SRE 运维研发工程师
电话：13844556677 | 邮箱：wujn_qa@bupt.edu.cn | 北京
【教育背景】
2022.09 - 2026.06 北京邮电大学 通信工程 本科
【实习经历】
2025.06 - 2025.10 京东 零售技术部 测开实习生
* 基于 Python + Pytest + Allure 搭建微服务全链路接口自动化回归平台，接入 Jenkins/GitLab CI/CD 流水线，核心链路回归测试耗时从 2 人天缩短至 12 分钟，线上缺陷逃逸率下降 55%。
* 使用 JMeter 实施大促全链路压测并结合 Prometheus + Grafana 定位数据库连接池泄漏隐患，支撑系统稳定承载 20000 QPS。"""
    },
    # --- 产品与运营 ---
    {
        "role": "产品与运营",
        "label": 1,
        "is_student": True,
        "category": "campus_pm",
        "text": """沈思思 | 求职意向：AI 产品经理 / 策略产品经理
手机：13900998877 | 邮箱：shenss_pm@ruc.edu.cn | 北京
【教育背景】
2022.09 - 2026.06 中国人民大学 信息管理与信息系统 本科（GPA: 3.88/4.0）
【实习经历】
2025.05 - 2025.09 腾讯 微信事业群 产品策划实习生
* 负责搜索大模型摘要卡片改版从 0 到 1 推进：主导 35 份深度用户访谈与竞品拆解，输出完整 PRD 与 Figma 交互原型。
* 设计多维度 A/B 实验评估检索满意度与首屏点击转化，上线后核心场景用户次日留存提升 8.4%，无效反馈率下降 22%。"""
    },
    # --- 更多均衡多样化正样本 (含普通邮箱+扎实战果) ---
    {
        "role": "后端开发",
        "label": 1,
        "is_student": True,
        "category": "campus_backend_qq",
        "text": """唐宇航 | 求职意向：Java 后端研发工程师
手机：13744556612 | 邮箱：284910293@qq.com | 广州
【教育背景】
2022.09 - 2026.06 华南理工大学 软件工程 本科（GPA: 3.72/4.0）
【实习经历】
2025.07 - 2025.10 网易 云计算后端研发实习生
* 负责对象存储网关限流与鉴权模块开发，基于 Redis + Lua 实现分布式令牌桶限流，拦截异常突发流量 99.8%，平均鉴权耗时控制在 4ms 内。
* 主导慢查询排查与复合索引重建，将对象元数据检索接口 P95 响应时间从 240ms 优化至 38ms。
【项目经历】
高可用分布式任务调度中心（github.com/tangyh/dist-scheduler）
* 基于 Netty 自研长连接心跳检测与故障自动摘除机制，支持秒级任务分片路由，单集群可承载 5000+ 定时任务并发调度。"""
    },
    {
        "role": "数据与算法",
        "label": 1,
        "is_student": False,
        "category": "social_algo_rec",
        "text": """方知微 | 搜索推荐算法工程师（3年经验）
手机：13822119933 | 邮箱：fangzw_algo@163.com | 北京
【工作经历】
2023.04 - 至今 快手 电商推荐算法团队 高级算法工程师
* 主导双塔向量召回模型与多目标排序模型（MMoE + DIN）迭代，引入用户实时行为序列交叉特征，核心场景商品点击率（CTR）提升 6.2%，转化率（CVR）提升 4.8%。
* 推进模型蒸馏与离线特征压缩，将线上推理单次打分耗时的 P99 从 28ms 降至 11ms，节省 GPU 算力集群成本 25%。"""
    },
    {
        "role": "前端开发",
        "label": 1,
        "is_student": True,
        "category": "campus_fe_qq",
        "text": """杨一帆 | 求职意向：大前端研发工程师
手机：13588774422 | 邮箱：yangyf_web@qq.com | 上海
【教育背景】
2022.09 - 2026.06 同济大学 计算机科学与技术 本科
【实习与项目】
2025.06 - 2025.09 蚂蚁集团 体验技术部 前端实习生
* 基于 React + TypeScript 封装企业级可编辑数据透视表格组件，引入 Canvas 虚拟渲染引擎解决 10 万行数据卡顿问题，滚动帧率保持 60 FPS。
* 搭建前端灰度异常监控 SDK（SourceMap 自动反解），线上 JS 运行报错捕获率达 99.5%，故障定位耗时缩短 70%。"""
    },
    {
        "role": "C++与嵌入式",
        "label": 1,
        "is_student": False,
        "category": "social_cpp_engine",
        "text": """宋明泽 | C++ 高性能存储研发工程师
电话：13633221144 | 邮箱：songmz_cpp@126.com | 杭州
【工作经历】
2022.07 - 至今 阿里云 存储产品部 C++ 研发工程师
* 负责分布式 KV 存储引擎核心模块开发，基于 io_uring 与内存池零拷贝技术重构 WAL 日志持久化路径，随机写入 IOPS 提升 1.8 倍，尾延迟 P999 下降 45%。
* 运用 Perf 与 FlameGraph 定位多线程锁竞争热点，通过无锁队列（Lock-Free Queue）改造消除自旋阻塞，CPU 利用率下降 22%。"""
    },
    {
        "role": "数据与算法",
        "label": 1,
        "is_student": True,
        "category": "campus_agent",
        "text": """季星辰 | 求职意向：大模型 Agent 与应用研发
电话：13955442211 | 邮箱：jixc_ai@qq.com | 深圳
【教育背景】
2023.09 - 2026.06 深圳大学 计算机技术 硕士（排名前 8%）
【核心项目经历】
企业级多智能体代码审计与 RAG 知识库引擎（github.com/jixc/code-agent）
* 针对单模型长代码上下文幻觉问题，搭建 AST 抽象语法树分块 + Milvus 混合向量检索 + BGE-Reranker 精排链路，跨文件漏洞定位召回率提升 29%。
* 引入沙箱动态执行验证机制自动剔除伪阳性报告，推理成本下降 52%，平均单仓库扫描耗时缩短至 18 秒。"""
    },
    {
        "role": "测试与运维",
        "label": 1,
        "is_student": False,
        "category": "social_sre",
        "text": """郭建国 | 云原生 SRE / DevOps 高级工程师
电话：13877661122 | 邮箱：guojg_ops@163.com | 北京
【工作经历】
2021.09 - 至今 京东云 基础设施运维平台 SRE 工程师
* 主导 Kubernetes 多集群高可用治理与 GitOps（ArgoCD + Terraform）自动化发布体系建设，核心服务发布回滚耗时从 15 分钟压缩至 40 秒。
* 搭建 Prometheus + Thanos + AlertManager 全链路可观测告警体系，结合自动扩缩容 HPA 策略，全年核心业务 SLA 达 99.995%。"""
    },
    {
        "role": "客户端开发",
        "label": 1,
        "is_student": False,
        "category": "social_harmony",
        "text": """叶青 | 移动跨端与鸿蒙开发工程师
电话：13699884411 | 邮箱：yeqing_mob@qq.com | 深圳
【工作经历】
2022.08 - 至今 华为 终端云服务 客户端开发工程师
* 负责 HarmonyOS NEXT 核心原生应用 ArkTS 重构与性能调优，通过组件复用与状态粒度拆解，复杂列表滑动掉帧率从 8.2% 降至 0.4%。
* 封装跨端网络弱网重试与断点续传底层库，弱网环境下文件下载成功率由 83% 提升至 98.6%。"""
    },
    {
        "role": "产品与运营",
        "label": 1,
        "is_student": False,
        "category": "social_b2b_pm",
        "text": """许文静 | B端 SaaS 数据产品经理（3年经验）
手机：13511229900 | 邮箱：xuwj_pm@163.com | 上海
【工作经历】
2022.06 - 至今 携程 企业商旅平台 资深产品经理
* 主导商旅费控与 BI 智能看板体系从 0 到 1 建设，梳理 18 家大客户采购审批痛点并落地自动化规则引擎，客户人工对账工时下降 68%。
* 建立全链路转化漏斗埋点与指标监控体系，推进签约审批流程精简，企业客户线上自助开通率由 31% 提升至 59%。"""
    }
]

ADDITIONAL_NEGATIVE_SAMPLES = [
    # 负样本 A：典型概念堆砌无细节无数据（用于反刷分防注水识别）
    {
        "role": "数据与算法",
        "label": 0,
        "is_student": True,
        "category": "keyword_stuffing",
        "text": """个人简历
求职意向：AI大模型算法工程师
姓名：王某
教育：某本科大学
技能：精通 Python, PyTorch, vLLM, FlashAttention, Triton, CUDA, Megatron 3D并行, RAG, LoRA, Kubernetes。
项目经历：
1. 基于 vLLM 和 FlashAttention 的大模型推理加速系统。我主导做了这个项目，用到了 PagedAttention 和连续批处理。
2. 百万 QPS 高并发分布式微服务商城系统。使用了 Spring Cloud, Kafka, Redis, 分库分表，性能很好。
自我评价：我热爱学习，希望贵公司给我一个机会。"""
    },
    # 负样本 B：大杂烩流水账、被动动词、无技术深度与量化
    {
        "role": "后端开发",
        "label": 0,
        "is_student": True,
        "category": "poor_passive",
        "text": """小李的简历
我是一名大学生，性格开朗，平时喜欢打篮球和看电影。
学校上过 Java、C语言、数据库、操作系统这些课程，成绩及格。
实习做过一些打杂的事情，跟着学长写过页面，帮团队测试了一下 bug，也参与了一个网站的前后端对接。
项目经历：
做过一个图书馆信息管理系统，实现了登录注册和图书增删改查功能。还做过一个个人博客和贪吃蛇小游戏。
希望未来能在贵公司好好学习，努力工作，服从领导安排。"""
    },
    # 负样本 C：缺少核心联系方式与项目细节，空洞自我吹捧
    {
        "role": "前端开发",
        "label": 0,
        "is_student": True,
        "category": "missing_structure",
        "text": """求职前端开发
我的能力非常强，精通 HTML、CSS、JavaScript，能够熟练做网页。
大学期间做过仿网易云音乐界面和小米官网静态网页，界面很漂亮，得到了老师的好评。
平时经常浏览技术博客，学习能力极强，能吃苦耐劳，有很强的团队合作精神，希望能尽快入职。"""
    },
    # 负样本 D：跨行混杂、缺乏聚焦与实际工程落地
    {
        "role": "通用",
        "label": 0,
        "is_student": False,
        "category": "unfocused_shallow",
        "text": """个人简历
姓名：赵先生 | 期望薪资：面议
工作经验：
2023年 在某公司做行政文员兼网管，平时负责修电脑、重装系统、维护办公室打印机，偶尔用 Excel 统计考勤表。
2024年 自学了一段时间 Python 爬虫，爬取过几次网页图片和天气预报数据，了解一点数据库建表语句。
目前想转行做全栈开发或算法工程师，欢迎联系。"""
    },
    # 负样本 E：纯课程作业列表充当项目
    {
        "role": "C++与嵌入式",
        "label": 0,
        "is_student": True,
        "category": "pure_coursework",
        "text": """姓名：周某 | 邮箱：zhou@126.com
教育背景：某学院 电子信息工程 本科
专业技能：了解 C语言、单片机、Word、PPT。
项目经历：
1. 基于51单片机的交通灯控制课程设计：按照实验指导书焊接了电路板，实现了红绿灯倒计时显示功能。
2. 简易计算器程序设计：大一时用 C语言写的控制台加减乘除计算器。
3. 学生成绩管理系统课设：使用结构体数组保存学生分数。"""
    },
    # 负样本 F：概念堆砌 + 伪造不合理表述
    {
        "role": "网络安全",
        "label": 0,
        "is_student": True,
        "category": "shallow_sec",
        "text": """求职网络安全工程师
手机：13800001111
技能：了解 Linux、渗透测试、Kali。
经历：在学校上过网络安全导论课程，平时用过几次扫描器扫过靶场，做过 SQL 注入实验作业。希望能进入安全大厂实习。"""
    },
    # 负样本 G：虽有985/大学邮箱格式但项目全为空洞大词或基础API套壳无任何细节与量化
    {
        "role": "数据与算法",
        "label": 0,
        "is_student": True,
        "category": "empty_hype_wrapper",
        "text": """陈某某 | 邮箱：chenmm@stu.edu.cn
教育：2023-2027 计算机专业
技能：Python, PyTorch, LLM, CUDA, vLLM, TensorRT。
项目：
1. 调用 OpenAI API 做了一个简单的智能聊天窗口网页，按照教程跑通了本地运行。
2. 声称实现了分布式训练 Megatron 3D 并行和百万 QPS 推理系统，但没有展开说明任何架构设计、遇到的问题或性能数据。
3. 做了个豆瓣电影爬虫和天气预报小程序作业。"""
    },
    # 负样本 H：只有空泛岗位标题和软实力鸡汤，无任何硬技能和真实项目
    {
        "role": "产品与运营",
        "label": 0,
        "is_student": True,
        "category": "soft_fluff",
        "text": """个人求职简历
姓名：林某 | 意向：产品经理 / 运营
自我评价：我沟通能力极强，性格外向，大学做过学生会干事，组织过迎新晚会和篮球赛。
平时喜欢刷小红书和抖音，对互联网非常感兴趣，学习能力强，抗压能力强，希望能得到一份实习机会。"""
    },
    # 负样本 I：简单前后端增删改查外加无意义流水账
    {
        "role": "后端开发",
        "label": 0,
        "is_student": True,
        "category": "crud_template",
        "text": """张同学 | 电话：13600009999 | 邮箱：zhang@qq.com
教育背景：某理工大学 软件工程
项目经历：
1. 酒店客房管理系统：使用 SpringBoot + MySQL 实现用户登录、房间查询、退房和管理员后台删改功能，页面用了 Bootstrap 模板。
2. 在线考试系统课程设计：参考网上的开源教学视频完成题库录入和客观题判分。"""
    },
    # 负样本 J：篇幅极短且缺乏基本联系方式与教育背景
    {
        "role": "前端开发",
        "label": 0,
        "is_student": True,
        "category": "too_short",
        "text": """做过 Vue 页面开发，会一点 HTML 和 CSS，写过 todo-list 和个人博客界面，求前端实习。"""
    }
]


def is_noisy_template(sample: dict) -> bool:
    """Detect old GeekCompany/JobDeer template resumes polluted with guide text & keyword tables."""
    txt = sample.get("text", "")
    noise_markers = [
        "括号里的是我们的顾问编写的说明",
        "本技能关键字列表是从最近招聘",
        "我在此项目负责了哪些工作，分别在哪些地方做得出色",
        "下边内容是虚构的"
    ]
    return any(m in txt for m in noise_markers)


def rebuild():
    if os.path.exists(CORPUS_PATH):
        shutil.copy2(CORPUS_PATH, BACKUP_PATH)
        print(f"Backed up original corpus to {BACKUP_PATH}")
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            old_data = json.load(f)
    else:
        old_data = {"positive": [], "negative": []}

    clean_pos = []
    removed_noisy = 0
    seen_texts = set()

    for s in old_data.get("positive", []):
        if is_noisy_template(s):
            removed_noisy += 1
            continue
        key = s["text"][:100]
        if key not in seen_texts:
            seen_texts.add(key)
            clean_pos.append(s)

    for s in ADDITIONAL_POSITIVE_SAMPLES:
        key = s["text"][:100]
        if key not in seen_texts:
            seen_texts.add(key)
            clean_pos.append(s)

    clean_neg = []
    for s in old_data.get("negative", []):
        key = s["text"][:100]
        if key not in seen_texts:
            seen_texts.add(key)
            clean_neg.append(s)

    for s in ADDITIONAL_NEGATIVE_SAMPLES:
        key = s["text"][:100]
        if key not in seen_texts:
            seen_texts.add(key)
            clean_neg.append(s)

    rebuilt = {
        "positive": clean_pos,
        "negative": clean_neg,
        "positive_count": len(clean_pos),
        "negative_count": len(clean_neg),
        "total_count": len(clean_pos) + len(clean_neg)
    }

    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(rebuilt, f, ensure_ascii=False, indent=2)

    print(f"Removed {removed_noisy} noisy GeekCompany templates.")
    print(f"Rebuilt clean corpus -> Positive: {len(clean_pos)}, Negative: {len(clean_neg)}, Total: {rebuilt['total_count']}")


if __name__ == "__main__":
    rebuild()
