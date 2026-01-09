"""
数据处理模块 - 处理非洲招聘数据和中国职教标准
Data Processor for Africa Job Data and China Vocational Education Standards
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import XLMRobertaTokenizer
from typing import Dict, List, Tuple, Optional
import json
import pandas as pd
from dataclasses import dataclass


@dataclass
class DemandData:
    """非洲需求数据"""
    job_id: str
    job_title: str
    job_description: str
    required_skills: List[str]
    location: str
    industry: str
    language: str  # en, fr, pt, ar, sw 等


@dataclass
class SupplyData:
    """中国职教供给数据"""
    course_id: str
    course_name: str
    course_description: str
    skills_provided: List[str]
    skill_category_id: int
    level: str  # beginner, intermediate, advanced


class MatchingDataset(Dataset):
    """匹配数据集"""

    def __init__(
        self,
        demand_data: List[DemandData],
        supply_data: List[SupplyData],
        labels: List[int],
        tokenizer: XLMRobertaTokenizer,
        max_length: int = 256
    ):
        self.demand_data = demand_data
        self.supply_data = supply_data
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        demand = self.demand_data[idx]
        supply = self.supply_data[idx]
        label = self.labels[idx]

        # 构建需求文本
        demand_text = f"{demand.job_title}. {demand.job_description}. Skills: {', '.join(demand.required_skills)}"

        # 构建供给文本
        supply_text = f"{supply.course_name}. {supply.course_description}. Skills: {', '.join(supply.skills_provided)}"

        # Tokenize
        demand_encoding = self.tokenizer(
            demand_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        supply_encoding = self.tokenizer(
            supply_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "demand_input_ids": demand_encoding["input_ids"].squeeze(0),
            "demand_attention_mask": demand_encoding["attention_mask"].squeeze(0),
            "supply_input_ids": supply_encoding["input_ids"].squeeze(0),
            "supply_attention_mask": supply_encoding["attention_mask"].squeeze(0),
            "skill_category_id": torch.tensor(supply.skill_category_id, dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.float)
        }


class VectorDatabase:
    """向量数据库接口 - 模拟 Milvus/Pinecone"""

    def __init__(self, dimension: int = 256):
        self.dimension = dimension
        self.vectors: Dict[str, torch.Tensor] = {}
        self.metadata: Dict[str, Dict] = {}

    def insert(self, doc_id: str, vector: torch.Tensor, metadata: Dict = None):
        """插入向量"""
        self.vectors[doc_id] = vector.detach().cpu()
        if metadata:
            self.metadata[doc_id] = metadata

    def search(self, query_vector: torch.Tensor, top_k: int = 10) -> List[Tuple[str, float]]:
        """相似度搜索"""
        query = query_vector.detach().cpu()
        scores = []

        for doc_id, vec in self.vectors.items():
            sim = torch.cosine_similarity(query.unsqueeze(0), vec.unsqueeze(0)).item()
            scores.append((doc_id, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def get_vector(self, doc_id: str) -> Optional[torch.Tensor]:
        """获取向量"""
        return self.vectors.get(doc_id)

    def batch_insert(self, doc_ids: List[str], vectors: torch.Tensor, metadata_list: List[Dict] = None):
        """批量插入"""
        for i, doc_id in enumerate(doc_ids):
            meta = metadata_list[i] if metadata_list else None
            self.insert(doc_id, vectors[i], meta)


class KnowledgeGraph:
    """知识图谱接口 - 模拟 Neo4j"""

    def __init__(self):
        self.nodes: Dict[str, Dict] = {}  # node_id -> {type, properties}
        self.edges: List[Tuple[str, str, str, Dict]] = []  # (src, rel, dst, properties)

    def add_node(self, node_id: str, node_type: str, properties: Dict = None):
        """添加节点"""
        self.nodes[node_id] = {
            "type": node_type,
            "properties": properties or {}
        }

    def add_edge(self, src_id: str, relation: str, dst_id: str, properties: Dict = None):
        """添加边"""
        self.edges.append((src_id, relation, dst_id, properties or {}))

    def get_related_skills(self, job_id: str) -> List[str]:
        """获取职位相关技能"""
        skills = []
        for src, rel, dst, _ in self.edges:
            if src == job_id and rel == "REQUIRES_SKILL":
                skills.append(dst)
        return skills

    def get_skill_courses(self, skill_id: str) -> List[str]:
        """获取技能对应课程"""
        courses = []
        for src, rel, dst, _ in self.edges:
            if src == skill_id and rel == "TAUGHT_IN":
                courses.append(dst)
        return courses

    def find_path(self, start_id: str, end_id: str, max_depth: int = 3) -> List[List[str]]:
        """查找路径 (简化实现)"""
        paths = []
        # 简化的BFS实现
        queue = [([start_id], 0)]
        while queue:
            path, depth = queue.pop(0)
            if depth >= max_depth:
                continue
            current = path[-1]
            for src, rel, dst, _ in self.edges:
                if src == current and dst not in path:
                    new_path = path + [rel, dst]
                    if dst == end_id:
                        paths.append(new_path)
                    else:
                        queue.append((new_path, depth + 1))
        return paths


class RAGRetriever:
    """RAG检索器 - 从知识库检索上下文"""

    def __init__(
        self,
        vector_db: VectorDatabase,
        knowledge_graph: KnowledgeGraph,
        tokenizer: XLMRobertaTokenizer
    ):
        self.vector_db = vector_db
        self.kg = knowledge_graph
        self.tokenizer = tokenizer

    def retrieve_context(
        self,
        query_vector: torch.Tensor,
        top_k: int = 5
    ) -> Tuple[List[str], torch.Tensor]:
        """
        检索相关上下文
        Returns:
            texts: 检索到的文本列表
            context_embedding: 上下文嵌入
        """
        # 向量检索
        results = self.vector_db.search(query_vector, top_k)

        texts = []
        vectors = []

        for doc_id, score in results:
            vec = self.vector_db.get_vector(doc_id)
            if vec is not None:
                vectors.append(vec)
                meta = self.vector_db.metadata.get(doc_id, {})
                texts.append(meta.get("text", doc_id))

        if vectors:
            # 平均池化上下文向量
            context_embedding = torch.stack(vectors).mean(dim=0)
        else:
            context_embedding = torch.zeros(self.vector_db.dimension)

        return texts, context_embedding

    def retrieve_with_kg(
        self,
        query_vector: torch.Tensor,
        entity_id: str = None,
        top_k: int = 5
    ) -> Tuple[List[str], torch.Tensor, List[List[str]]]:
        """
        结合知识图谱的检索
        Returns:
            texts: 检索到的文本
            context_embedding: 上下文嵌入
            kg_paths: 知识图谱路径
        """
        texts, context_embedding = self.retrieve_context(query_vector, top_k)

        kg_paths = []
        if entity_id:
            # 获取相关技能
            skills = self.kg.get_related_skills(entity_id)
            for skill in skills:
                courses = self.kg.get_skill_courses(skill)
                for course in courses:
                    kg_paths.append([entity_id, "REQUIRES", skill, "TAUGHT_IN", course])

        return texts, context_embedding, kg_paths


class DataCollator:
    """数据整理器 - 用于 DataLoader"""

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        return {
            "demand_input_ids": torch.stack([item["demand_input_ids"] for item in batch]),
            "demand_attention_mask": torch.stack([item["demand_attention_mask"] for item in batch]),
            "supply_input_ids": torch.stack([item["supply_input_ids"] for item in batch]),
            "supply_attention_mask": torch.stack([item["supply_attention_mask"] for item in batch]),
            "skill_category_ids": torch.stack([item["skill_category_id"] for item in batch]),
            "labels": torch.stack([item["label"] for item in batch])
        }


def create_sample_data() -> Tuple[List[DemandData], List[SupplyData], List[int]]:
    """创建示例数据"""
    demands = [
        DemandData(
            job_id="job_001",
            job_title="Software Developer",
            job_description="Develop web applications using Python and JavaScript",
            required_skills=["Python", "JavaScript", "SQL", "REST API"],
            location="Nigeria",
            industry="Technology",
            language="en"
        ),
        DemandData(
            job_id="job_002",
            job_title="Mechanical Engineer",
            job_description="Design and maintain industrial machinery",
            required_skills=["CAD", "Manufacturing", "Quality Control"],
            location="Kenya",
            industry="Manufacturing",
            language="en"
        ),
        DemandData(
            job_id="job_003",
            job_title="Agricultural Technician",
            job_description="Modern farming techniques and equipment operation",
            required_skills=["Irrigation", "Crop Management", "Equipment Maintenance"],
            location="Ethiopia",
            industry="Agriculture",
            language="en"
        ),
    ]

    supplies = [
        SupplyData(
            course_id="course_001",
            course_name="Full Stack Web Development",
            course_description="Comprehensive training in Python, JavaScript, and modern web frameworks",
            skills_provided=["Python", "JavaScript", "HTML/CSS", "Database Management"],
            skill_category_id=1,
            level="intermediate"
        ),
        SupplyData(
            course_id="course_002",
            course_name="Industrial Engineering",
            course_description="Training in mechanical design, CAD software, and manufacturing processes",
            skills_provided=["CAD", "Manufacturing", "Quality Assurance", "Project Management"],
            skill_category_id=2,
            level="intermediate"
        ),
        SupplyData(
            course_id="course_003",
            course_name="Modern Agriculture Technology",
            course_description="Advanced agricultural techniques including smart farming and irrigation",
            skills_provided=["Smart Farming", "Irrigation Systems", "Crop Science"],
            skill_category_id=3,
            level="beginner"
        ),
    ]

    # 匹配标签: 1表示匹配, 0表示不匹配
    labels = [1, 1, 1]  # 示例中都是正样本

    return demands, supplies, labels


def load_data_from_json(filepath: str) -> Tuple[List[DemandData], List[SupplyData], List[int]]:
    """从JSON文件加载数据"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    demands = [DemandData(**d) for d in data.get("demands", [])]
    supplies = [SupplyData(**s) for s in data.get("supplies", [])]
    labels = data.get("labels", [])

    return demands, supplies, labels
