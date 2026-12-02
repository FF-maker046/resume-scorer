"""
Corpus De-biasing & Balancing Script:
1. Backs up data/resumes_corpus.json -> data/resumes_corpus.v3.bak.json on first run (idempotent on re-runs).
2. Normalizes missing is_student flags on legacy samples based on explicit text cues.
3. Appends 18 diverse social/experienced negative samples and 12 diverse campus positive samples
   across all 8 career tracks so student vs experienced distribution is balanced across positive/negative classes.
"""
import json
import os
import re
import shutil

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(DATA_DIR, "resumes_corpus.json")
BACKUP_PATH = os.path.join(DATA_DIR, "resumes_corpus.v3.bak.json")


SOCIAL_NEGATIVE_SAMPLES = [
    {
        "role": "后端开发",
        "label": 0,
        "is_student": False,
        "category": "social_neg_backend_crud",
        "text": """王伟 | Java开发工程师（4年工作经验）
手机：13800001122 | 邮箱：wangwei_java@163.com
【工作经历】
2021.03 - 至今 某信息技术有限公司 后端开发工程师
* 负责公司内部OA与后台管理系统的日常维护与需求开发，主要使用SpringBoot编写增删改查接口。
* 协助团队处理日常线上Bug修复，配合前端同事联调接口，参与需求评审会议。
* 使用MySQL进行常规表结构建表和简单SQL查询编写。
【项目经验】
企业考勤后台系统
* 参与了考勤打卡和请假审批模块的CRUD开发，按时完成了领导安排的任务。"""
    },
    {
        "role": "后端开发",
        "label": 0,
        "is_student": False,
        "category": "social_neg_backend_outsource",
        "text": """刘洋 | 后端研发（3年经验）
13911223344 | liuyang_dev@qq.com
【工作背景】
2022.04 - 至今 某软件外包公司 Java工程师
* 驻场某传统企业客户，负责老旧系统的日常运维与页面报表接口开发。
* 了解Spring Cloud和Redis的基础概念，平时主要以维护SSM框架老代码为主，协助做过数据导出功能。
* 能够使用SVN和Git提交代码，具备一定的团队沟通能力，希望有机会进入互联网公司学习高并发技术。"""
    },
    {
        "role": "后端开发",
        "label": 0,
        "is_student": False,
        "category": "social_neg_go_shallow",
        "text": """周敏 | Go后端开发（2年经验）
【职业经历】
2023.02 - 至今 某创业公司 研发工程师
* 负责公司小程序后端接口编写，使用Gin框架完成用户登录、个人资料修改及订单列表查询功能。
* 配合运维部署服务到测试环境，参与了部分第三方短信接口对接。
* 熟悉基础Linux命令，了解Docker和MySQL基本操作，对分布式系统和微服务有初步了解。"""
    },
    {
        "role": "前端开发",
        "label": 0,
        "is_student": False,
        "category": "social_neg_fe_static",
        "text": """赵静 | 前端开发工程师（3年经验）
电话：13722334455 | 邮箱：zhaojing_fe@126.com
【工作经历】
2021.08 - 至今 某网络科技有限公司 前端工程师
* 根据UI设计师提供的蓝湖设计稿，使用HTML、CSS、Vue2和ElementUI还原官网及管理后台页面。
* 负责调用后端提供的REST接口展示表格数据和表单提交，配合测试人员修复页面样式错位问题。
* 了解React和TypeScript的基础语法，平时以业务页面切图和组件复用为主。"""
    },
    {
        "role": "前端开发",
        "label": 0,
        "is_student": False,
        "category": "social_neg_fe_passive",
        "text": """孙磊 | Web前端（2.5年经验）
【工作经验】
2022.07 - 至今 某电商服务公司 前端开发
* 协助资深前端完成营销活动H5页面制作，主要处理页面布局调整和简单交互弹窗。
* 参与公司后台商城的日常维护，做过商品列表筛选和购物车展示页面，熟悉jQuery和Vue基础用法。
* 希望换一个技术氛围更好的平台，提升工程化与性能优化能力。"""
    },
    {
        "role": "数据与算法",
        "label": 0,
        "is_student": False,
        "category": "social_neg_algo_stuffing",
        "text": """陈浩 | AI算法工程师（3年工作经验）
手机：13511112222 | chenhao_ai@qq.com
【工作经历】
2022.03 - 至今 某智能科技公司 算法工程师
* 精通大模型LLM、RAG、LoRA微调、CUDA算子优化、TensorRT加速及多模态Transformer架构。
* 负责公司智能客服对话机器人的研发，主要通过调用第三方大模型API并搭建Streamlit演示页面完成内部展示。
* 熟悉PyTorch和Python，做过图像分类和文本情感分析相关小工具，对算法前沿技术有浓厚兴趣。"""
    },
    {
        "role": "数据与算法",
        "label": 0,
        "is_student": False,
        "category": "social_neg_data_sql",
        "text": """杨帆 | 数据分析师（3年经验）
13688997766 | yangfan_data@163.com
【工作经历】
2021.11 - 至今 某零售企业 数据专员
* 每天使用SQL和Excel提取各门店销售流水数据，整理成周报和月报发送给业务部门领导。
* 协助业务方制作Tableau数据看板，参与部门例会汇报基础指标波动情况。
* 了解Python Pandas基础语法和机器学习常见概念，希望转型成为算法或数据挖掘工程师。"""
    },
    {
        "role": "C++与嵌入式",
        "label": 0,
        "is_student": False,
        "category": "social_neg_cpp_legacy",
        "text": """胡军 | C++研发工程师（4年工作经验）
【工作经历】
2021.05 - 至今 某传统工业软件公司 软件开发
* 负责维护公司现有的MFC桌面端客户端软件，解决客户反馈的界面卡顿和弹窗报错问题。
* 配合硬件同事通过串口读取传感器报文，按固定协议解析后存入本地SQLite数据库。
* 熟悉C/C++基础语法和VS调试工具，了解Linux环境编译，未接触过大规模网络并发服务。"""
    },
    {
        "role": "C++与嵌入式",
        "label": 0,
        "is_student": False,
        "category": "social_neg_embedded_shallow",
        "text": """高明 | 嵌入式工程师（2年经验）
电话：13855443322 | gaoming_mcu@163.com
【职业经历】
2023.01 - 至今 某电子厂 研发技术员
* 参与公司小家电控制板单片机程序编写，基于现成STM32标准库例程修改GPIO和串口波特率参数。
* 协助硬件工程师在实验室焊接电路板并用万用表测试通断，配合产线处理烧录工装问题。
* 初步了解FreeRTOS，希望往嵌入式Linux驱动开发方向发展。"""
    },
    {
        "role": "客户端开发",
        "label": 0,
        "is_student": False,
        "category": "social_neg_android_ui",
        "text": """徐峰 | Android开发工程师（3年经验）
13966554433 | xufeng_and@qq.com
【工作经历】
2022.02 - 至今 某移动应用公司 客户端研发
* 负责公司资讯类App日常版本迭代，主要工作为使用RecyclerView和Retrofit实现列表展示与网络请求。
* 配合产品经理修改界面文案与图标样式，协助排查部分机型上的权限弹窗兼容问题。
* 熟悉Java和基础Android四大组件，了解Kotlin和Flutter，平时未负责过底层架构或性能优化。"""
    },
    {
        "role": "客户端开发",
        "label": 0,
        "is_student": False,
        "category": "social_neg_ios_maint",
        "text": """宋佳 | iOS开发工程师（3年经验）
【工作经验】
2021.09 - 至今 某教育App公司 iOS开发
* 维护老旧Objective-C项目代码，按时完成新功能页面跳转和接口数据绑定。
* 负责App Store定期提审打包和证书更新，处理部分第三方SDK版本升级导致的编译报错。
* 了解Swift基本语法，正在学习音视频与跨端开发相关内容。"""
    },
    {
        "role": "网络安全",
        "label": 0,
        "is_student": False,
        "category": "social_neg_sec_scan",
        "text": """马超 | 安全运维工程师（2年经验）
电话：13799887766 | machao_sec@163.com
【工作经历】
2023.03 - 至今 某系统集成公司 安全服务工程师
* 负责驻场客户网站的定期漏扫工作，使用商业扫描器生成PDF扫描报告并转发给客户开发整改。
* 协助值守安全监测平台告警，查看WAF拦截日志并按手册封禁异常IP地址。
* 了解SQL注入和XSS原理，会使用BurpSuite抓包改包，缺少实际代码审计或深度攻防经验。"""
    },
    {
        "role": "测试与运维",
        "label": 0,
        "is_student": False,
        "category": "social_neg_qa_manual",
        "text": """林丹 | 软件测试工程师（3年工作经验）
手机：13577665544 | lindan_qa@qq.com
【工作经历】
2021.06 - 至今 某互联网公司 功能测试工程师
* 负责Web端和App端日常功能测试与回归点检，根据产品原型编写Excel手工测试用例。
* 每日在禅道中提交界面和业务流Bug，跟踪开发修复状态并在上线前进行验证。
* 了解Python和Postman接口测试工具，希望未来能够逐步转向自动化测试开发。"""
    },
    {
        "role": "测试与运维",
        "label": 0,
        "is_student": False,
        "category": "social_neg_ops_basic",
        "text": """吴强 | 运维工程师（3年经验）
【工作背景】
2022.01 - 至今 某企业IT部门 系统运维
* 负责公司内部机房服务器及办公网络日常巡检，安装Windows和CentOS操作系统，配置基础防火墙规则。
* 协助开发同事手动打包上传Jar包并重启Tomcat服务，定期备份数据库文件。
* 了解Docker和Kubernetes基础概念，暂无大型云原生集群运维实战。"""
    },
    {
        "role": "产品与运营",
        "label": 0,
        "is_student": False,
        "category": "social_neg_pm_executor",
        "text": """冯雪 | 产品经理（3年经验）
13844556677 | fengxue_pm@163.com
【工作经历】
2021.10 - 至今 某软件公司 产品专员
* 负责收集客户和老板提出的零散需求，使用Axure绘制简单页面线框图并转交给开发团队排期。
* 跟进项目开发进度并组织每日站会，测试完成后协调客户进行验收签字。
* 具备较好的沟通和文档撰写能力，但缺少数据指标拆解、AB测试和用户增长实战经历。"""
    },
    {
        "role": "产品与运营",
        "label": 0,
        "is_student": False,
        "category": "social_neg_ops_copy",
        "text": """郭敏 | 运营专员（2年经验）
【工作经历】
2023.04 - 至今 某新媒体公司 内容运营
* 负责公司微信公众号和小红书账号日常文案排版、配图发布与粉丝评论回复。
* 协助市场部门筹备线上抽奖活动，整理每日阅读量和点赞收藏数据表格。
* 工作认真踏实，希望应聘大型互联网公司产品运营岗位。"""
    },
    {
        "role": "后端开发",
        "label": 0,
        "is_student": False,
        "category": "social_neg_no_metrics",
        "text": """郑凯 | 高级软件工程师（5年经验）
【工作经历】
2020.03 - 至今 某信息科技公司 研发工程师
* 参与公司多个信息化平台后端开发与架构维护，配合团队按期完成各项模块交付。
* 负责部分基础接口优化与数据库表结构调整，保障系统稳定运行，获得同事一致好评。
* 熟悉Java、Python、MySQL、Redis等常见技术，学习能力强，抗压能力好。"""
    },
    {
        "role": "数据与算法",
        "label": 0,
        "is_student": False,
        "category": "social_neg_hype_empty",
        "text": """彭涛 | 资深AI研发（4年经验）
【工作经历】
2021.07 - 至今 某科技公司 算法开发
* 熟悉分布式训练、Megatron、vLLM、FlashAttention、强化学习RLHF、知识图谱等前沿方向。
* 参与公司多个AI项目调研与技术方案文档编写，配合工程团队完成基础模型部署脚本调试。
* 具备良好的科研阅读习惯，希望参与千亿级大模型底层研发。"""
    },
]

CAMPUS_POSITIVE_SAMPLES = [
    {
        "role": "后端开发",
        "label": 1,
        "is_student": True,
        "category": "campus_pos_backend_go",
        "text": """陆明远 | 求职意向：后端研发工程师（校招）
电话：13600112233 | 邮箱：lumy@zju.edu.cn
【教育背景】
2022.09 - 2026.06 浙江大学 计算机科学与技术 本科（GPA: 3.88/4.00，专业前5%）
【实习经历】
2025.06 - 2025.09 腾讯 WXG 后台研发实习生
* 独立负责消息推送异步削峰服务重构（Go + Kafka + Redis），引入时间轮延迟重试与本地二级缓存，核心链路 P99 延迟从 125ms 降至 19ms。
* 编写压测脚本定位 Goroutine 泄漏瓶颈并修复，支撑单集群峰值 45000 QPS 稳定运行，零线上告警。
【开源项目】
分布式高可用 KV 存储引擎（github.com/lumy-dev/raft-kv）
* 基于 Raft 共识算法实现日志复制、Leader 选举与 Snapshot 快照压缩，通过 Jepsen 网络分区与节点宕机测试，随机写入吞吐提升 2.8 倍。"""
    },
    {
        "role": "后端开发",
        "label": 1,
        "is_student": True,
        "category": "campus_pos_backend_java",
        "text": """沈佳妮 | 求职意向：Java 后端开发工程师
电话：13711223344 | 邮箱：shenjn@nju.edu.cn
【教育背景】
2022.09 - 2026.06 南京大学 软件工程 本科（专业排名 4/160）
【实习经历】
2025.07 - 2025.10 蚂蚁集团 支付核心组 后端研发实习生
* 参与对账异步核销链路改造，基于 Seata TCC 与分库分表路由优化解决大促数据积压，对账作业耗时从 90 分钟缩短至 14 分钟，吞吐提升 5.4 倍。
【项目经历】
高并发秒杀与分布式限流网关
* 技术栈：Spring Boot + Netty + Redis Lua + RocketMQ + MySQL
* 设计令牌桶 + 滑动窗口双层限流及 Redis Lua 原子预扣减方案，消除超卖隐患，JMeter 压测单机 TPS 达到 11200，错误率 0.00%。"""
    },
    {
        "role": "前端开发",
        "label": 1,
        "is_student": True,
        "category": "campus_pos_fe",
        "text": """林子墨 | 求职意向：前端架构研发工程师
电话：13822334455 | 邮箱：linzm@sjtu.edu.cn
【教育背景】
2022.09 - 2026.06 上海交通大学 信息工程 本科（GPA: 3.82/4.0）
【实习经历】
2025.05 - 2025.09 字节跳动 飞书前端团队 前端实习生
* 主导大表格公式渲染模块性能优化，采用 Web Worker 增量计算与 Canvas 离屏缓冲，10 万单元格滚动帧率从 22 FPS 提升至 59 FPS，内存占用下降 42%。
【开源项目】
轻量级前端性能监控 SDK（github.com/linzm/web-vitals-tracer）
* 采集 FP/FCP/LCP/INP 与长任务栈，基于 Beacon 批量上报与 SourceMap 自动化反解，在 3 个校内应用接入，捕获率达 99.6%。"""
    },
    {
        "role": "数据与算法",
        "label": 1,
        "is_student": True,
        "category": "campus_pos_llm",
        "text": """顾辰 | 求职意向：大模型算法工程师（校招）
电话：13933445566 | 邮箱：guchen@tsinghua.edu.cn
【教育背景】
2023.09 - 2026.06 清华大学 计算机技术 硕士
【实习与科研经历】
2025.06 - 2025.10 智谱AI 推理优化团队 算法实习生
* 主导 Speculative Decoding 推测解码在长上下文场景的草稿模型对齐调优，在保持输出无损的前提下将 70B 模型生成吞吐提升 2.3 倍，TTFT 降低 38%。
* 以第一作者在 ACL 发表长文本检索优化论文，构建混合检索 + Cross-Encoder 重排链路，Recall@5 提升 14.6%，端到端幻觉率下降 31%。"""
    },
    {
        "role": "数据与算法",
        "label": 1,
        "is_student": True,
        "category": "campus_pos_rec",
        "text": """唐语嫣 | 求职意向：推荐/广告算法工程师
电话：13544556677 | 邮箱：tangyy@ustc.edu.cn
【教育背景】
2023.09 - 2026.06 中国科学技术大学 大数据学院 硕士
【实习经历】
2025.07 - 2025.10 快手 推荐算法部 实习生
* 优化多任务排序模型 MMoE 的长尾特征交叉结构并引入自适应负采样，离线 AUC 提升 +0.0082，线上 A/B 实验使人均观看时长提升 2.9%，次留提升 0.6%。
【项目经历】
大规模双塔向量召回与 FAISS HNSW 索引构建
* 针对千万级候选集检索耗时高痛点，量化压缩向量维度并优化倒排探针参数，Top-100 召回 P99 耗时从 48ms 降至 11ms。"""
    },
    {
        "role": "C++与嵌入式",
        "label": 1,
        "is_student": True,
        "category": "campus_pos_cpp",
        "text": """魏哲 | 求职意向：C++ 系统研发工程师
电话：13655667788 | 邮箱：weizhe@hit.edu.cn
【教育背景】
2022.09 - 2026.06 哈尔滨工业大学 计算机科学与技术 本科（GPA: 3.86/4.0）
【项目与竞赛经历】
2025.03 - 2025.08 自主实现关系型数据库存储引擎（CMU 15-445 BusTub 进阶版）
* 基于 Modern C++20 实现 LRU-K 缓冲池替换策略、并发 B+ 树索引（Latch Crabbing）及 MVCC 事务隔离，在 16 线程并发压测下吞吐提升 3.4 倍，ASan/TSan 零内存泄漏。
* 获得 ACM-ICPC 亚洲区域赛银奖；使用 io_uring 重构异步网络框架，单机百万长连接内存开销压降 35%。"""
    },
    {
        "role": "C++与嵌入式",
        "label": 1,
        "is_student": True,
        "category": "campus_pos_embedded",
        "text": """曹宇航 | 求职意向：嵌入式底层/自动驾驶中间件开发
电话：13766778899 | 邮箱：caoyh@buaa.edu.cn
【教育背景】
2023.09 - 2026.06 北京航空航天大学 自动化 硕士
【实习经历】
2025.06 - 2025.09 大疆创新 嵌入式系统部 实习生
* 基于 ARM Cortex-M7 + FreeRTOS 实现飞控高优先级传感器 DMA 零拷贝采集链路，中断响应抖动由 85us 降低至 12us，CPU 占用率降低 22%。
* 针对车载 CAN FD 总线丢帧问题，引入环形无锁队列与 CRC 校验重传机制，高负载下连续 72 小时压测丢帧率降至 0.00%。"""
    },
    {
        "role": "客户端开发",
        "label": 1,
        "is_student": True,
        "category": "campus_pos_client",
        "text": """何明轩 | 求职意向：Android / 音视频客户端开发
电话：13877889900 | 邮箱：hemx@whu.edu.cn
【教育背景】
2022.09 - 2026.06 武汉大学 软件工程 本科（GPA: 3.79/4.0）
【实习经历】
2025.07 - 2025.10 哔哩哔哩 播放内核团队 Android 实习生
* 排查播放器首帧渲染与音画同步抖动瓶颈，优化 FFmpeg 硬解码 SurfaceTexture 缓冲区预热策略，首帧起播耗时降低 34%，OOM 崩溃率下降 45%。
* 主导启动阶段异步任务 DAG 调度框架改造，端到端冷启动耗时从 1.9s 压降至 1.1s。"""
    },
    {
        "role": "网络安全",
        "label": 1,
        "is_student": True,
        "category": "campus_pos_sec",
        "text": """严峻 | 求职意向：安全研发/漏洞挖掘工程师
电话：13988990011 | 邮箱：yanjun_sec@seu.edu.cn
【教育背景】
2022.09 - 2026.06 东南大学 网络空间安全 本科
【实习与竞赛经历】
2025.06 - 2025.09 蚂蚁集团 安全实验室 研发实习生
* 基于 eBPF 开发容器运行时 syscall 零拷贝采集与异常提权检测探针，内核态过滤降低 78% 冗余事件上报，CPU 额外开销控制在 1.5% 以内。
* 独立使用 AFL++ 结合污点分析对开源协议解析库进行 Fuzzing 测试，挖掘并提交 2 个高危内存越界漏洞（获 CVE 编号）；获全国大学生信息安全竞赛国一。"""
    },
    {
        "role": "测试与运维",
        "label": 1,
        "is_student": True,
        "category": "campus_pos_sre",
        "text": """罗翔宇 | 求职意向：SRE / 云原生测开工程师
电话：13599001122 | 邮箱：luoxy@scu.edu.cn
【教育背景】
2022.09 - 2026.06 四川大学 计算机学院 本科
【实习经历】
2025.07 - 2025.10 阿里云 容器服务团队 SRE 实习生
* 基于 Go + Kubernetes Operator 搭建微服务混沌工程故障注入与自动回滚平台，在压测集群模拟网络延迟与 Pod 驱逐，将核心故障 MTTR 从 15 分钟缩短至 45 秒。
* 主导搭建 GitHub Actions + Pytest + Playwright 全链路 CI/CD 质量门禁，接口回归耗时压缩 65%，拦截 18 次高危线上变更。"""
    },
    {
        "role": "产品与运营",
        "label": 1,
        "is_student": True,
        "category": "campus_pos_pm",
        "text": """苏婉清 | 求职意向：AI 产品经理（校招）
电话：13612349876 | 邮箱：suwq@fudan.edu.cn
【教育背景】
2023.09 - 2026.06 复旦大学 管理科学与工程 硕士（专业前 8%）
【实习经历】
2025.06 - 2025.09 美团 平台产品部 产品经理实习生
* 主导商家智能客服工作台从 0 到 1 方案设计，完成 25 位核心商家深度访谈并输出 40 页 PRD 与漏斗埋点体系，推动 RAG 知识库自动回复采纳率达到 74%，人工转接率下降 28%。
* 针对新客下单转化瓶颈设计 3 组 A/B 测试实验，最终推动实验组转化率提升 11.4%，次周留存提升 6.2%。"""
    },
    {
        "role": "客户端开发",
        "label": 1,
        "is_student": True,
        "category": "campus_pos_harmony",
        "text": """叶知秋 | 求职意向：鸿蒙 / 跨端客户端开发工程师
电话：13723458765 | 邮箱：yezq@xjtu.edu.cn
【教育背景】
2022.09 - 2026.06 西安交通大学 软件工程 本科（GPA: 3.81/4.0）
【实习经历】
2025.06 - 2025.09 华为 终端BG HarmonyOS 应用开发实习生
* 负责平板端多窗口协同白板模块研发（ArkTS + C++ NDK），通过局部脏矩形重绘与手写笔预测插值算法，将触控书写延迟从 32ms 压降至 9ms，帧率稳定 120Hz。
* 优化图片瀑布流组件内存复用池，连续滑动 5000 张高清图内存峰值降低 38%，彻底消除滑动掉帧。"""
    },
]


def _infer_is_student(sample: dict) -> bool:
    if isinstance(sample.get("is_student"), bool):
        return sample["is_student"]
    txt = sample.get("text", "")
    if re.search(r"年(?:工作)?经验|资深|高级.*工程师|20\d{2}\.\d{2}\s*[-~至到]\s*至今[^\n]*(?:公司|集团)", txt):
        if not re.search(r"实习生|在读|校招|本科\s*\(|硕士\s*\(|202[56]\.06\s*毕业", txt):
            return False
    return bool(re.search(r"本科|硕士|学院|大学|GPA|实习生|校招|应届", txt, re.I))


def main():
    if not os.path.exists(CORPUS_PATH):
        raise FileNotFoundError(CORPUS_PATH)

    if not os.path.exists(BACKUP_PATH):
        shutil.copy2(CORPUS_PATH, BACKUP_PATH)
        print(f"Backed up corpus to {BACKUP_PATH}")
    else:
        shutil.copy2(BACKUP_PATH, CORPUS_PATH)
        print(f"Restored base corpus from {BACKUP_PATH} before balancing")

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    pos_list = []
    for s in corpus.get("positive", []):
        item = dict(s)
        item["label"] = 1
        item["is_student"] = _infer_is_student(item)
        pos_list.append(item)

    neg_list = []
    for s in corpus.get("negative", []):
        item = dict(s)
        item["label"] = 0
        item["is_student"] = _infer_is_student(item)
        neg_list.append(item)

    seen = {s["text"].strip() for s in pos_list + neg_list}

    added_pos = 0
    for s in CAMPUS_POSITIVE_SAMPLES:
        key = s["text"].strip()
        if key not in seen:
            seen.add(key)
            pos_list.append(dict(s))
            added_pos += 1

    added_neg = 0
    for s in SOCIAL_NEGATIVE_SAMPLES:
        key = s["text"].strip()
        if key not in seen:
            seen.add(key)
            neg_list.append(dict(s))
            added_neg += 1

    merged = {
        "positive": pos_list,
        "negative": neg_list,
        "positive_count": len(pos_list),
        "negative_count": len(neg_list),
        "total_count": len(pos_list) + len(neg_list),
    }

    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    pos_stu = sum(1 for s in pos_list if s["is_student"])
    neg_stu = sum(1 for s in neg_list if s["is_student"])
    print(f"Added balanced samples -> Positive: +{added_pos}, Negative: +{added_neg}")
    print(f"Total corpus: {merged['total_count']} (Pos: {len(pos_list)}, Neg: {len(neg_list)})")
    print(f"Student ratio -> Positive: {pos_stu}/{len(pos_list)} ({pos_stu/len(pos_list)*100:.1f}%) | Negative: {neg_stu}/{len(neg_list)} ({neg_stu/len(neg_list)*100:.1f}%)")


if __name__ == "__main__":
    main()
