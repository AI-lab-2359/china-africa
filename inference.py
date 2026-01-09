"""
推理模块 - 职教供需匹配推理接口
Inference Module for Vocational Education Supply-Demand Matching
"""

import torch
import torch.nn.functional as F
from transformers import XLMRobertaTokenizer
from typing import Dict, List, Optional, Tuple
import numpy as np
from dataclasses import dataclass
import json

from models import DualTowerMatchingNetwork, MatchingResult
from data_processor import VectorDatabase, KnowledgeGraph, RAGRetriever


@dataclass
class GapAnalysisReport:
    """技能缺口分析报告"""
    overall_match_score: float
    skill_coverage: float
    missing_skills: List[str]
    skill_gaps: Dict[str, float]
    recommendations: List[str]
    matched_courses: List[Dict]


class MatchingEngine:
    """匹配引擎 - 提供完整的推理接口"""

    def __init__(
        self,
        model_path: str = None,
        model_name: str = "xlm-roberta-base",
        device: str = None,
        use_rag: bool = True
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.use_rag = use_rag

        # 加载tokenizer
        self.tokenizer = XLMRobertaTokenizer.from_pretrained(model_name)

        # 初始化模型
        self.model = DualTowerMatchingNetwork(
            model_name=model_name,
            hidden_size=768,
            output_size=256,
            num_skill_categories=50
        ).to(self.device)

        # 加载预训练权重
        if model_path:
            self.load_model(model_path)

        self.model.eval()

        # 初始化知识库
        self.vector_db = VectorDatabase(dimension=256)
        self.knowledge_graph = KnowledgeGraph()
        self.rag_retriever = RAGRetriever(
            self.vector_db,
            self.knowledge_graph,
            self.tokenizer
        )

        # 技能类别映射
        self.skill_categories = self._load_skill_categories()

    def _load_skill_categories(self) -> Dict[int, str]:
        """加载技能类别"""
        return {
            0: "通用技能",
            1: "信息技术",
            2: "机械工程",
            3: "农业技术",
            4: "商务管理",
            5: "医疗健康",
            6: "建筑工程",
            7: "电子电气",
            8: "化工材料",
            9: "交通运输",
            # ... 更多类别
        }

    def load_model(self, model_path: str):
        """加载模型权重"""
        checkpoint = torch.load(model_path, map_location=self.device)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)

    def encode_text(self, text: str, max_length: int = 256) -> Dict[str, torch.Tensor]:
        """编码文本"""
        encoding = self.tokenizer(
            text,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {k: v.to(self.device) for k, v in encoding.items()}

    @torch.no_grad()
    def encode_demand(self, demand_text: str) -> torch.Tensor:
        """编码需求文本，返回需求向量"""
        encoding = self.encode_text(demand_text)
        demand_vector = self.model.encode_demand(
            encoding["input_ids"],
            encoding["attention_mask"]
        )
        return demand_vector

    @torch.no_grad()
    def encode_supply(
        self,
        supply_text: str,
        skill_category_id: int = 0
    ) -> torch.Tensor:
        """编码供给文本，返回供给向量"""
        encoding = self.encode_text(supply_text)
        skill_ids = torch.tensor([skill_category_id], device=self.device)
        supply_vector = self.model.encode_supply(
            encoding["input_ids"],
            encoding["attention_mask"],
            skill_ids
        )
        return supply_vector

    @torch.no_grad()
    def match(
        self,
        demand_text: str,
        supply_text: str,
        skill_category_id: int = 0,
        return_details: bool = True
    ) -> Dict:
        """
        单次匹配
        Args:
            demand_text: 需求描述文本
            supply_text: 供给描述文本
            skill_category_id: 技能类别ID
            return_details: 是否返回详细信息
        Returns:
            匹配结果字典
        """
        # 编码
        demand_encoding = self.encode_text(demand_text)
        supply_encoding = self.encode_text(supply_text)
        skill_ids = torch.tensor([skill_category_id], device=self.device)

        # RAG上下文
        rag_context = None
        if self.use_rag:
            demand_vector = self.model.encode_demand(
                demand_encoding["input_ids"],
                demand_encoding["attention_mask"]
            )
            _, context_emb = self.rag_retriever.retrieve_context(demand_vector[0], top_k=3)
            if context_emb.dim() == 1:
                context_emb = context_emb.unsqueeze(0)
            # 扩展到正确维度
            if context_emb.size(-1) != 512:
                context_emb = F.pad(context_emb, (0, 512 - context_emb.size(-1)))
            rag_context = context_emb.to(self.device)

        # 前向传播
        outputs = self.model(
            demand_input_ids=demand_encoding["input_ids"],
            demand_attention_mask=demand_encoding["attention_mask"],
            supply_input_ids=supply_encoding["input_ids"],
            supply_attention_mask=supply_encoding["attention_mask"],
            skill_category_ids=skill_ids,
            rag_context=rag_context
        )

        result = {
            "match_score": outputs["score"].item(),
            "cosine_similarity": outputs["cosine_sim"].item()
        }

        if return_details:
            # 技能缺口分析
            gap_probs = F.softmax(outputs["gap_logits"], dim=-1)
            top_gaps = torch.topk(gap_probs[0], k=5)

            result["skill_gaps"] = {
                self.skill_categories.get(idx.item(), f"类别{idx.item()}"): prob.item()
                for idx, prob in zip(top_gaps.indices, top_gaps.values)
            }

            result["demand_vector"] = outputs["demand_vector"].cpu().numpy().tolist()
            result["supply_vector"] = outputs["supply_vector"].cpu().numpy().tolist()

        return result

    @torch.no_grad()
    def batch_match(
        self,
        demands: List[str],
        supplies: List[str],
        skill_category_ids: List[int] = None
    ) -> List[Dict]:
        """批量匹配"""
        if skill_category_ids is None:
            skill_category_ids = [0] * len(demands)

        results = []
        for demand, supply, skill_id in zip(demands, supplies, skill_category_ids):
            result = self.match(demand, supply, skill_id, return_details=False)
            results.append(result)

        return results

    @torch.no_grad()
    def find_best_matches(
        self,
        demand_text: str,
        supply_candidates: List[Dict],
        top_k: int = 5
    ) -> List[Dict]:
        """
        为需求找到最佳匹配的供给
        Args:
            demand_text: 需求描述
            supply_candidates: 供给候选列表，每项包含 {text, skill_category_id, metadata}
            top_k: 返回前k个结果
        Returns:
            排序后的匹配结果列表
        """
        demand_encoding = self.encode_text(demand_text)
        demand_vector = self.model.encode_demand(
            demand_encoding["input_ids"],
            demand_encoding["attention_mask"]
        )

        scores = []
        for candidate in supply_candidates:
            supply_encoding = self.encode_text(candidate["text"])
            skill_id = candidate.get("skill_category_id", 0)
            skill_ids = torch.tensor([skill_id], device=self.device)

            supply_vector = self.model.encode_supply(
                supply_encoding["input_ids"],
                supply_encoding["attention_mask"],
                skill_ids
            )

            # 计算相似度
            sim = F.cosine_similarity(demand_vector, supply_vector).item()
            scores.append({
                "candidate": candidate,
                "score": sim,
                "supply_vector": supply_vector.cpu().numpy().tolist()
            })

        # 排序
        scores.sort(key=lambda x: x["score"], reverse=True)

        return scores[:top_k]

    def analyze_gap(
        self,
        demand_text: str,
        demand_skills: List[str],
        supply_text: str,
        supply_skills: List[str]
    ) -> GapAnalysisReport:
        """
        详细技能缺口分析
        Args:
            demand_text: 需求描述
            demand_skills: 需求技能列表
            supply_text: 供给描述
            supply_skills: 供给技能列表
        Returns:
            技能缺口分析报告
        """
        # 获取匹配分数
        match_result = self.match(demand_text, supply_text, return_details=True)

        # 计算技能覆盖率
        demand_skills_set = set(s.lower() for s in demand_skills)
        supply_skills_set = set(s.lower() for s in supply_skills)

        covered = demand_skills_set & supply_skills_set
        missing = demand_skills_set - supply_skills_set

        skill_coverage = len(covered) / max(len(demand_skills_set), 1)

        # 生成建议
        recommendations = []
        if skill_coverage < 0.5:
            recommendations.append("建议补充基础技能培训课程")
        if missing:
            recommendations.append(f"建议增加以下技能培训: {', '.join(missing)}")
        if match_result["match_score"] < 0.6:
            recommendations.append("建议结合多个课程进行组合培训")

        # 匹配课程建议
        matched_courses = []
        if self.use_rag:
            demand_vector = self.encode_demand(demand_text)
            results = self.vector_db.search(demand_vector[0], top_k=3)
            for doc_id, score in results:
                meta = self.vector_db.metadata.get(doc_id, {})
                matched_courses.append({
                    "course_id": doc_id,
                    "score": score,
                    "name": meta.get("name", "未知课程")
                })

        return GapAnalysisReport(
            overall_match_score=match_result["match_score"],
            skill_coverage=skill_coverage,
            missing_skills=list(missing),
            skill_gaps=match_result.get("skill_gaps", {}),
            recommendations=recommendations,
            matched_courses=matched_courses
        )

    def index_supply(self, supply_id: str, supply_text: str, metadata: Dict = None):
        """将供给数据索引到向量数据库"""
        supply_vector = self.encode_supply(supply_text)
        self.vector_db.insert(supply_id, supply_vector[0], metadata)

    def build_knowledge_graph(self, job_skill_course_data: List[Dict]):
        """构建知识图谱"""
        for item in job_skill_course_data:
            job_id = item["job_id"]
            self.knowledge_graph.add_node(job_id, "Job", {"name": item.get("job_name")})

            for skill in item.get("skills", []):
                skill_id = f"skill_{skill}"
                self.knowledge_graph.add_node(skill_id, "Skill", {"name": skill})
                self.knowledge_graph.add_edge(job_id, "REQUIRES_SKILL", skill_id)

                for course in item.get("courses", {}).get(skill, []):
                    course_id = f"course_{course}"
                    self.knowledge_graph.add_node(course_id, "Course", {"name": course})
                    self.knowledge_graph.add_edge(skill_id, "TAUGHT_IN", course_id)


def demo():
    """演示推理功能"""
    print("=" * 60)
    print("双塔深度网络匹配系统 - 推理演示")
    print("=" * 60)

    # 初始化引擎（不加载预训练权重，仅演示）
    engine = MatchingEngine(model_path=None, use_rag=False)

    # 示例需求
    demand = """
    Software Developer position in Lagos, Nigeria.
    Requirements: Python programming, web development with Django/Flask,
    database management with PostgreSQL, REST API development,
    experience with cloud platforms (AWS/Azure).
    """

    # 示例供给
    supply = """
    Full Stack Web Development Training Program.
    This course covers Python programming fundamentals, web frameworks
    including Django and Flask, SQL and PostgreSQL database design,
    RESTful API development, and introduction to cloud computing.
    """

    print("\n需求描述:")
    print(demand.strip())
    print("\n供给描述:")
    print(supply.strip())

    # 执行匹配
    print("\n正在计算匹配...")
    result = engine.match(demand, supply, skill_category_id=1)

    print("\n" + "=" * 40)
    print("匹配结果:")
    print("=" * 40)
    print(f"匹配置信度: {result['match_score']:.4f}")
    print(f"余弦相似度: {result['cosine_similarity']:.4f}")

    if "skill_gaps" in result:
        print("\n技能缺口分析:")
        for skill, prob in result["skill_gaps"].items():
            print(f"  - {skill}: {prob:.4f}")

    # 缺口分析示例
    print("\n" + "=" * 40)
    print("详细缺口分析:")
    print("=" * 40)

    gap_report = engine.analyze_gap(
        demand_text=demand,
        demand_skills=["Python", "Django", "PostgreSQL", "AWS", "REST API"],
        supply_text=supply,
        supply_skills=["Python", "Django", "Flask", "PostgreSQL", "REST API"]
    )

    print(f"总体匹配分数: {gap_report.overall_match_score:.4f}")
    print(f"技能覆盖率: {gap_report.skill_coverage:.2%}")
    print(f"缺失技能: {', '.join(gap_report.missing_skills) if gap_report.missing_skills else '无'}")
    print("\n建议:")
    for rec in gap_report.recommendations:
        print(f"  - {rec}")


if __name__ == "__main__":
    demo()
