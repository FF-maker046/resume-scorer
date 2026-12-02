import asyncio
import io
import json
import unittest
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException, UploadFile

from app.main import MAX_UPLOAD_BYTES, health, score_resume
from app.scorer.ml_model import (
    JDMatcher,
    STOPWORDS,
    extract_structural_features,
    get_quality_evaluator,
    get_role_classifier,
    jieba_tokenize,
    optimize_ensemble_weights,
)


class TestMLAndAPI(unittest.TestCase):
    def test_role_classifier_and_jd_matcher(self):
        clf = get_role_classifier()
        backend_text = "精通 Java、Spring Boot、MySQL 分库分表与 Redis 缓存，主导高并发微服务架构重构。"
        preds = clf.predict(backend_text)
        self.assertEqual(preds[0]["role"], "后端开发")

        jd = "招聘 Golang/Go 与 Kubernetes (K8s) 容器编排后端研发工程师，负责高并发分布式系统。"
        resume = "熟练使用 Go 语言与 Docker 容器化部署，具备高吞吐 QPS 压测与微服务经验。"
        match_res = JDMatcher.match(resume, jd)
        self.assertTrue(match_res["has_jd"])
        self.assertGreater(match_res["similarity_score"], 45)
        self.assertIn("go语言", match_res["synonym_matches"])

        unrelated_jd = "招聘电商视觉设计师，熟练使用 Figma、PS 制作商品海报与品牌 VI。"
        unrelated_res = JDMatcher.match(resume, unrelated_jd)
        self.assertLess(unrelated_res["similarity_score"], match_res["similarity_score"])

    def test_stopwords_filter_spurious_identity_tokens(self):
        tokens = jieba_tokenize("在校学生 求职意向 软件工程 本科 至今 希望 机会 独立主导架构重构")
        for noise in ("学生", "求职意向", "本科", "至今", "希望", "机会"):
            self.assertNotIn(noise, tokens)

        qual = get_quality_evaluator()
        res = qual.evaluate(
            "独立主导高并发分布式网关架构重构，基于 Redis 与 Kafka 将核心链路 P99 延迟从 150ms 降至 25ms，QPS 提升至 18000。",
            mode="campus"
        )
        self.assertGreaterEqual(res["pass_rate"], 60)

    def test_api_endpoints_and_upload_limit(self):
        h = asyncio.run(health())
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["version"], "2.1.0")
        self.assertIsInstance(h["ocr_available"], bool)

        sample_resume = """张伟 | 后端开发工程师
电话：13812345678 | 邮箱：zw@163.com
【教育背景】2020.09 - 2024.06 某大学 软件工程 本科
【专业技能】Java, Spring Boot, MySQL, Redis, Kafka, Docker
【项目经历】高并发秒杀系统
* 主导 Redis Lua 预扣减与 Kafka 异步削峰改造，压测 QPS 提升至 10000，响应延迟降低 60%。
"""
        resp = asyncio.run(
            score_resume(file=None, text=sample_resume, jd="招聘 Java Spring Boot Redis 高并发后端工程师", mode="auto", verify_github=False)
        )
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.body.decode("utf-8"))
        self.assertTrue(body["success"])
        self.assertIn("overall", body)
        self.assertIn("projects", body)
        self.assertIn("ml", body)

        # Too short text -> 400
        with self.assertRaises(HTTPException) as ctx_400:
            asyncio.run(score_resume(file=None, text="太短了", jd=None, mode="auto", verify_github=False))
        self.assertEqual(ctx_400.exception.status_code, 400)

        # Oversized file (>10MB) -> 413
        oversized = UploadFile(filename="huge.txt", file=io.BytesIO(b"a" * (MAX_UPLOAD_BYTES + 10)))
        with self.assertRaises(HTTPException) as ctx_413:
            asyncio.run(score_resume(file=oversized, text=None, jd=None, mode="auto", verify_github=False))
        self.assertEqual(ctx_413.exception.status_code, 413)


    def test_role_classifier_linearsvc_tracks(self):
        clf = get_role_classifier()
        cases = [
            ("精通 Java、Spring Boot、MySQL 分库分表与 Redis 缓存，主导高并发微服务架构重构。", "后端开发"),
            ("熟练使用 React 18、TypeScript、Vite、Pinia 与 Tailwind CSS，主导首屏 FCP 优化。", "前端开发"),
            ("深入研究 PyTorch、Transformer、RAG 重排与 LoRA 微调，优化大模型推理吞吐。", "数据与算法"),
            ("精通 Modern C++20、epoll、io_uring、CMake 与 STM32 FreeRTOS 嵌入式驱动开发。", "C++与嵌入式"),
            ("熟悉渗透测试、Web 安全漏洞挖掘、BurpSuite、WAF、RASP 与 eBPF 安全采集。", "网络安全"),
        ]
        for txt, expected_role in cases:
            preds = clf.predict(txt)
            self.assertEqual(preds[0]["role"], expected_role)

    def test_oof_weight_optimizer_and_template_invariance(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        p_strong = np.array([0.92, 0.88, 0.95, 0.85, 0.08, 0.12, 0.05, 0.15])
        p_noise = np.array([0.52, 0.48, 0.49, 0.51, 0.53, 0.49, 0.51, 0.50])
        w = optimize_ensemble_weights(p_strong, p_noise, y)
        self.assertGreaterEqual(w["text"], 0.85)
        self.assertAlmostEqual(w["text"] + w["struct"], 1.0, places=2)

        # De-templated structural features & quality pass_rate should stay invariant when contact info is omitted
        with_contact = """张伟 | 后端开发工程师
电话：13812345678 | 邮箱：zw@163.com
【教育背景】2020.09 - 2024.06 某大学 软件工程 本科
【专业技能】Java, Spring Boot, MySQL, Redis, Kafka, Docker
【项目经历】高并发秒杀系统
* 独立主导 Redis Lua 预扣减与 Kafka 异步削峰架构重构，压测 QPS 提升至 12000，P99 延迟从 180ms 降至 28ms。"""
        without_contact = """【教育背景】2020.09 - 2024.06 某大学 软件工程 本科
【专业技能】Java, Spring Boot, MySQL, Redis, Kafka, Docker
【项目经历】高并发秒杀系统
* 独立主导 Redis Lua 预扣减与 Kafka 异步削峰架构重构，压测 QPS 提升至 12000，P99 延迟从 180ms 降至 28ms。"""

        f1 = extract_structural_features(with_contact)
        f2 = extract_structural_features(without_contact)
        l1_diff = float(np.mean(np.abs(f1 - f2)))
        self.assertLess(l1_diff, 0.08)

        qual = get_quality_evaluator()
        q1 = qual.evaluate(with_contact, mode="campus")
        q2 = qual.evaluate(without_contact, mode="campus")
        self.assertIn("ensemble_weights", q1)
        self.assertAlmostEqual(q1["ensemble_weights"]["text"] + q1["ensemble_weights"]["struct"], 1.0, places=2)
        self.assertGreaterEqual(q2["pass_rate"], 70)

    def test_penalty_signals_exclude_neutral_tech_terms(self):
        sample = """张三 | 后端开发工程师
【专业技能】
* 熟悉 Python, Java, MySQL 数据库编写、常用 Linux 运维命令与 Docker
【工作经历】
* 主导高并发网关与分布式缓存重构，P99 延迟从 180ms 降至 35ms，QPS 提升至 12000。
"""
        res = get_quality_evaluator().evaluate(sample, mode="campus")
        joined = " ".join(res["penalty_signals"]).lower()
        for neutral in ("python", "数据库", "编写", "常用", "运维"):
            self.assertNotIn(neutral, joined)

    def test_ocr_unavailable_friendly_error(self):
        with patch("app.main.has_ocr_support", return_value=False), patch("app.main.extract_text", return_value=""):
            img_file = UploadFile(filename="resume.png", file=io.BytesIO(b"fake-png-bytes"))
            with self.assertRaises(HTTPException) as ctx_img:
                asyncio.run(score_resume(file=img_file, text=None, jd=None, mode="auto", verify_github=False))
            self.assertEqual(ctx_img.exception.status_code, 400)
            self.assertIn("OCR", ctx_img.exception.detail)

            pdf_file = UploadFile(filename="scan.pdf", file=io.BytesIO(b"%PDF-1.4 fake"))
            with self.assertRaises(HTTPException) as ctx_pdf:
                asyncio.run(score_resume(file=pdf_file, text=None, jd=None, mode="auto", verify_github=False))
            self.assertEqual(ctx_pdf.exception.status_code, 400)
            self.assertIn("OCR", ctx_pdf.exception.detail)


if __name__ == "__main__":
    unittest.main()
