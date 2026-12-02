import unittest

from app.scorer.rules import (
    evaluate_competitions,
    evaluate_contact,
    evaluate_internships,
    evaluate_quantification,
    evaluate_sections,
    extract_skills,
)


class TestRuleEngine(unittest.TestCase):
    def test_extract_skills_special_symbols_and_boundaries(self):
        text = "熟练掌握 C++ 与 C#，熟悉C++, Python、Node.js、Next.js、CI/CD 及 Go 语言开发。"
        skills = extract_skills(text)["all_skills"]
        for expected in ("C++", "Python", "Node.js", "Next.js", "CI/CD", "Go"):
            self.assertIn(expected, skills)

        # Avoid false positives like Google -> Go or JavaScript -> Java
        false_pos_text = "使用 Google Cloud 与 JavaScript 构建网页，表现 Good。"
        fp_skills = extract_skills(false_pos_text)["all_skills"]
        self.assertNotIn("Go", fp_skills)
        self.assertNotIn("Java", fp_skills)
        self.assertIn("JavaScript", fp_skills)

    def test_internship_scope_avoids_project_company_false_positive(self):
        resume_without_bigtech_intern = """张三 | 求职意向：算法工程师
电话：13812345678 | 邮箱：test@163.com
【教育背景】
2022.09 - 2026.06 某大学 计算机科学与技术 本科
【实习经历】
2025.07 - 2025.09 某本地软件有限公司 后端开发实习生
* 负责内部管理接口日常维护与文档整理。
【项目经历】
1. 基于 OpenAI API 与 Google BERT 的智能问答助手
2. 仿网易云音乐界面及京东商品数据爬虫
"""
        intern = evaluate_internships(resume_without_bigtech_intern)
        self.assertTrue(intern["has_internship"])
        self.assertEqual(intern["tier"], "T3")
        self.assertEqual(intern["companies"], [])

    def test_internship_detects_real_t1_employer(self):
        resume_with_t1 = """李四 | 后端研发
【实习经历】
2025.06 - 2025.09 字节跳动 基础架构部 后端研发实习生
* 主导核心网关限流模块重构，P99 延迟降低 45%，QPS 提升至 15000。
"""
        intern = evaluate_internships(resume_with_t1)
        self.assertTrue(intern["has_internship"])
        self.assertEqual(intern["tier"], "T1")
        self.assertIn("字节跳动", intern["companies"])
        self.assertEqual(intern["score"], 98)

    def test_quantification_filters_non_business_noise(self):
        noise_only = """2023.09 - 2024.06 豆瓣电影 TOP250 爬虫
* 3人小组在2周内完成了页面抓取与展示。
"""
        q = evaluate_quantification(noise_only)
        self.assertEqual(q["quant_count"], 0)

        real_metrics = "* 主导缓存架构重构，将接口平均耗时从 180ms 降低至 35ms，QPS 提升至 12000。"
        q_real = evaluate_quantification(real_metrics)
        self.assertGreaterEqual(q_real["quant_count"], 1)
        self.assertGreaterEqual(q_real["star_count"], 1)

    def test_contact_sections_and_competitions(self):
        text = """姓名：王五 | 求职意向：算法工程师
手机：+86 138-1234-5678 | 邮箱：wangwu@edu.cn
【教育背景】XX大学 本科
【专业技能】Python, PyTorch
【项目经历】RAG 系统开发
【实习经历】2025.06 - 2025.09 某科技公司 实习生
【获奖情况】蓝桥杯省级三等奖
"""
        contact = evaluate_contact(text)
        self.assertEqual(contact["score"], 100)
        sections = evaluate_sections(text)
        self.assertEqual(sections["score"], 100)
        comps = evaluate_competitions(text)
        self.assertEqual(comps[0]["tier"], "T4")


if __name__ == "__main__":
    unittest.main()
