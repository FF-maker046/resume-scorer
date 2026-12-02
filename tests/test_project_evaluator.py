import io
import json
import os
import unittest
from unittest.mock import patch

import app.scorer.project_evaluator as pe


class _FakeHttpResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestProjectEvaluator(unittest.TestCase):
    def setUp(self):
        pe._GITHUB_CACHE.clear()

    def tearDown(self):
        pe._GITHUB_CACHE.clear()

    def test_extract_project_blocks_supports_project_experience_header(self):
        text = """【教育背景】
2020.09 - 2024.06 某大学 计算机本科
【项目经验】
2023.06 - 2023.12 分布式高并发秒杀系统
* 技术栈：Spring Boot + Redis + Kafka
* 针对超卖痛点设计 Redis Lua 预扣减，压测 QPS 达 8500。
2024.01 - 2024.05 智能文档 RAG 检索平台
* 技术栈：Python + FAISS + BGE-Reranker
* 优化长文档切片与重排链路，Recall@5 提升 18%。
"""
        blocks = pe.extract_project_blocks(text)
        self.assertEqual(len(blocks), 2)
        self.assertIn("秒杀", blocks[0]["title"])
        self.assertIn("RAG", blocks[1]["title"])

    def test_extract_project_blocks_does_not_mis_split_without_header(self):
        text = """张三 | 13812345678
【教育背景】
2020.09 - 2024.06 北京某大学 软件工程 本科
【工作经历】
2024.07 - 至今 某公司 研发工程师
* 负责系统日常接口开发与运维。
"""
        blocks = pe.extract_project_blocks(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["title"], "综合实践经历")

    def test_anti_keyword_stuffing_downgrade_vs_real_l4(self):
        stuffed = {
            "title": "大模型推理引擎",
            "raw_text": "使用 vLLM、PagedAttention、FlashAttention 与 CUDA 算子开发推理系统。"
        }
        res_stuffed = pe.evaluate_single_project(stuffed, target_role="数据与算法")
        self.assertTrue(res_stuffed["stuffing_warning"])
        self.assertEqual(res_stuffed["difficulty_tier"], "L2")

        solid = {
            "title": "大模型推理引擎优化",
            "raw_text": "针对长上下文首字延迟过高瓶颈，基于 vLLM PagedAttention 与 Triton 算子融合重构 KV Cache 调度，经过并发压测将生成吞吐提升 2.4 倍，TTFT 降低 41%。"
        }
        res_solid = pe.evaluate_single_project(solid, target_role="数据与算法")
        self.assertFalse(res_solid["stuffing_warning"])
        self.assertEqual(res_solid["difficulty_tier"], "L4")

    def test_verify_github_repo_mocked_and_token_header(self):
        captured_headers = {}

        def fake_urlopen(req, timeout=4.0):
            captured_headers.update(dict(req.header_items()))
            return _FakeHttpResponse({
                "html_url": "https://github.com/demo/raft-kv",
                "fork": False,
                "stargazers_count": 42,
                "size": 320,
                "language": "Go",
                "pushed_at": "2026-10-01T00:00:00Z"
            })

        with patch.dict(os.environ, {"GITHUB_TOKEN": "ghp_test_token_123"}):
            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                res = pe.verify_github_repo("demo", "raft-kv")

        self.assertEqual(res["status"], "verified")
        self.assertFalse(res["is_empty_shell"])
        self.assertEqual(res["stars"], 42)
        self.assertEqual(captured_headers.get("Authorization"), "Bearer ghp_test_token_123")

        # 404 case
        import urllib.error
        err_404 = urllib.error.HTTPError(
            url="https://api.github.com/repos/demo/missing",
            code=404,
            msg="Not Found",
            hdrs=None,
            fp=io.BytesIO(b"")
        )
        with patch("urllib.request.urlopen", side_effect=err_404):
            res_404 = pe.verify_github_repo("demo", "missing")
        self.assertEqual(res_404["status"], "not_found")


if __name__ == "__main__":
    unittest.main()
