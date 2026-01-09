"""
基于双塔深度网络与RAG增强的中非职教供需精准匹配算法
Dual-Tower Deep Network with RAG Enhancement for China-Africa Vocational Education Matching
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import XLMRobertaModel, XLMRobertaTokenizer
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class MatchingResult:
    """匹配结果数据类"""
    score: float  # 匹配置信度 0.0-1.0
    demand_vector: torch.Tensor  # 需求向量
    supply_vector: torch.Tensor  # 供给向量
    skill_gaps: Dict[str, float]  # 技能缺口分析
    recommendations: List[str]  # 推荐建议


class FeaturePooling(nn.Module):
    """特征池化层 - 将序列特征聚合为固定维度向量"""

    def __init__(self, hidden_size: int, pooling_type: str = "attention"):
        super().__init__()
        self.pooling_type = pooling_type
        self.hidden_size = hidden_size

        if pooling_type == "attention":
            self.attention = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 4),
                nn.Tanh(),
                nn.Linear(hidden_size // 4, 1),
            )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch_size, seq_len, hidden_size)
            attention_mask: (batch_size, seq_len)
        Returns:
            pooled: (batch_size, hidden_size)
        """
        if self.pooling_type == "mean":
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            else:
                pooled = hidden_states.mean(dim=1)

        elif self.pooling_type == "max":
            if attention_mask is not None:
                hidden_states = hidden_states.masked_fill(~attention_mask.unsqueeze(-1).bool(), float('-inf'))
            pooled = hidden_states.max(dim=1)[0]

        elif self.pooling_type == "attention":
            scores = self.attention(hidden_states).squeeze(-1)  # (batch, seq_len)
            if attention_mask is not None:
                scores = scores.masked_fill(~attention_mask.bool(), float('-inf'))
            weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (batch, seq_len, 1)
            pooled = (hidden_states * weights).sum(dim=1)  # (batch, hidden_size)

        else:  # CLS pooling
            pooled = hidden_states[:, 0, :]

        return pooled


class DemandEncoder(nn.Module):
    """
    Tower A: 非洲需求编码器
    使用多语言BERT模型 (XLM-RoBERTa) 编码非洲职业需求
    """

    def __init__(
        self,
        model_name: str = "xlm-roberta-base",
        hidden_size: int = 768,
        output_size: int = 256,
        pooling_type: str = "attention",
        dropout: float = 0.1
    ):
        super().__init__()
        self.encoder = XLMRobertaModel.from_pretrained(model_name)
        self.pooling = FeaturePooling(hidden_size, pooling_type)

        self.projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size),
            nn.LayerNorm(output_size),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        编码非洲需求文本
        Returns:
            demand_vector: (batch_size, output_size) 需求向量 V_demand
        """
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, hidden)

        pooled = self.pooling(hidden_states, attention_mask)  # (batch, hidden)
        demand_vector = self.projection(pooled)  # (batch, output_size)

        return F.normalize(demand_vector, p=2, dim=-1)


class SupplyEncoder(nn.Module):
    """
    Tower B: 供给能力编码器
    语义增强编码器处理中国职教标准
    """

    def __init__(
        self,
        model_name: str = "xlm-roberta-base",
        hidden_size: int = 768,
        output_size: int = 256,
        pooling_type: str = "attention",
        dropout: float = 0.1,
        num_skill_categories: int = 50
    ):
        super().__init__()
        self.encoder = XLMRobertaModel.from_pretrained(model_name)
        self.pooling = FeaturePooling(hidden_size, pooling_type)

        # 技能类别嵌入增强
        self.skill_embedding = nn.Embedding(num_skill_categories, hidden_size // 4)

        self.projection = nn.Sequential(
            nn.Linear(hidden_size + hidden_size // 4, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size),
            nn.LayerNorm(output_size),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        skill_category_ids: torch.Tensor = None
    ) -> torch.Tensor:
        """
        编码中国职教供给能力
        Returns:
            supply_vector: (batch_size, output_size) 供给向量 V_supply
        """
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state

        pooled = self.pooling(hidden_states, attention_mask)  # (batch, hidden)

        # 融合技能类别信息
        if skill_category_ids is not None:
            skill_emb = self.skill_embedding(skill_category_ids)  # (batch, hidden//4)
            pooled = torch.cat([pooled, skill_emb], dim=-1)
        else:
            # 使用零向量填充
            batch_size = pooled.size(0)
            zero_emb = torch.zeros(batch_size, self.skill_embedding.embedding_dim, device=pooled.device)
            pooled = torch.cat([pooled, zero_emb], dim=-1)

        supply_vector = self.projection(pooled)

        return F.normalize(supply_vector, p=2, dim=-1)


class CrossAttentionLayer(nn.Module):
    """
    交叉注意力层 - 语义交互与知识增强
    计算需求和供给之间的细粒度匹配
    """

    def __init__(self, hidden_size: int = 256, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        demand_vector: torch.Tensor,
        supply_vector: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算交叉注意力
        Returns:
            attended_demand: 注意力增强的需求向量
            attention_weights: 注意力权重（用于可解释性）
        """
        batch_size = demand_vector.size(0)

        # 扩展为序列形式以计算注意力
        demand_seq = demand_vector.unsqueeze(1)  # (batch, 1, hidden)
        supply_seq = supply_vector.unsqueeze(1)  # (batch, 1, hidden)

        Q = self.q_proj(demand_seq)
        K = self.k_proj(supply_seq)
        V = self.v_proj(supply_seq)

        # 多头注意力
        Q = Q.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        attended = torch.matmul(attention_weights, V)
        attended = attended.transpose(1, 2).contiguous().view(batch_size, 1, -1)
        attended = self.out_proj(attended).squeeze(1)

        # 残差连接
        attended_demand = self.layer_norm(demand_vector + attended)

        return attended_demand, attention_weights.squeeze()


class RAGContext(nn.Module):
    """
    RAG Context 模块 - 检索增强生成上下文
    从知识库检索相关信息增强匹配
    """

    def __init__(self, hidden_size: int = 256, context_size: int = 512):
        super().__init__()
        self.context_encoder = nn.Sequential(
            nn.Linear(context_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
        )

    def forward(
        self,
        vector: torch.Tensor,
        context_embeddings: torch.Tensor = None
    ) -> torch.Tensor:
        """
        融合RAG检索到的上下文信息
        Args:
            vector: 原始向量 (batch, hidden_size)
            context_embeddings: 检索到的上下文嵌入 (batch, context_size)
        """
        if context_embeddings is None:
            return vector

        context_encoded = self.context_encoder(context_embeddings)
        fused = self.fusion(torch.cat([vector, context_encoded], dim=-1))

        return F.normalize(fused, p=2, dim=-1)


class LLMReasoningAgent(nn.Module):
    """
    LLM Reasoning Agent - 大模型推理智能体
    模拟LLM的推理能力进行深度匹配分析
    """

    def __init__(self, hidden_size: int = 256, num_layers: int = 2):
        super().__init__()

        self.reasoning_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=8,
                dim_feedforward=hidden_size * 4,
                dropout=0.1,
                activation='gelu',
                batch_first=True
            )
            for _ in range(num_layers)
        ])

        self.score_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()
        )

        self.gap_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size // 2),
        )

    def forward(
        self,
        demand_vector: torch.Tensor,
        supply_vector: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        推理匹配分数和技能缺口
        Returns:
            score: 匹配置信度 (batch, 1)
            gap_features: 缺口特征 (batch, hidden//2)
        """
        # 组合为序列进行推理
        combined = torch.stack([demand_vector, supply_vector], dim=1)  # (batch, 2, hidden)

        for layer in self.reasoning_layers:
            combined = layer(combined)

        # 使用差异向量计算分数
        diff_vector = combined[:, 0] - combined[:, 1]  # demand - supply
        score = self.score_head(diff_vector)

        # 计算缺口特征
        gap_input = torch.cat([demand_vector, supply_vector], dim=-1)
        gap_features = self.gap_head(gap_input)

        return score, gap_features


class DualTowerMatchingNetwork(nn.Module):
    """
    双塔深度网络匹配模型 - 完整架构
    Dual-Tower Deep Network for China-Africa Vocational Education Matching
    """

    def __init__(
        self,
        model_name: str = "xlm-roberta-base",
        hidden_size: int = 768,
        output_size: int = 256,
        num_skill_categories: int = 50,
        dropout: float = 0.1
    ):
        super().__init__()

        # Tower A: 非洲需求编码器
        self.demand_encoder = DemandEncoder(
            model_name=model_name,
            hidden_size=hidden_size,
            output_size=output_size,
            dropout=dropout
        )

        # Tower B: 供给能力编码器
        self.supply_encoder = SupplyEncoder(
            model_name=model_name,
            hidden_size=hidden_size,
            output_size=output_size,
            num_skill_categories=num_skill_categories,
            dropout=dropout
        )

        # 语义交互层
        self.cross_attention = CrossAttentionLayer(
            hidden_size=output_size,
            num_heads=8,
            dropout=dropout
        )

        # RAG上下文融合
        self.rag_context = RAGContext(
            hidden_size=output_size,
            context_size=output_size * 2
        )

        # LLM推理智能体
        self.reasoning_agent = LLMReasoningAgent(
            hidden_size=output_size,
            num_layers=2
        )

        # 技能缺口分析头
        self.gap_classifier = nn.Linear(output_size // 2, num_skill_categories)

    def encode_demand(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """编码需求端"""
        return self.demand_encoder(input_ids, attention_mask)

    def encode_supply(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        skill_category_ids: torch.Tensor = None
    ) -> torch.Tensor:
        """编码供给端"""
        return self.supply_encoder(input_ids, attention_mask, skill_category_ids)

    def compute_similarity(
        self,
        demand_vector: torch.Tensor,
        supply_vector: torch.Tensor
    ) -> torch.Tensor:
        """计算余弦相似度"""
        return F.cosine_similarity(demand_vector, supply_vector, dim=-1)

    def forward(
        self,
        demand_input_ids: torch.Tensor,
        demand_attention_mask: torch.Tensor,
        supply_input_ids: torch.Tensor,
        supply_attention_mask: torch.Tensor,
        skill_category_ids: torch.Tensor = None,
        rag_context: torch.Tensor = None
    ) -> Dict[str, torch.Tensor]:
        """
        完整前向传播
        Returns:
            Dict containing:
                - score: 匹配置信度 (batch,)
                - demand_vector: 需求向量
                - supply_vector: 供给向量
                - gap_logits: 技能缺口预测
                - cosine_sim: 余弦相似度
        """
        # Step 1: 双塔编码
        demand_vector = self.encode_demand(demand_input_ids, demand_attention_mask)
        supply_vector = self.encode_supply(supply_input_ids, supply_attention_mask, skill_category_ids)

        # Step 2: 交叉注意力增强
        attended_demand, attention_weights = self.cross_attention(demand_vector, supply_vector)

        # Step 3: RAG上下文融合
        if rag_context is not None:
            attended_demand = self.rag_context(attended_demand, rag_context)

        # Step 4: 余弦相似度
        cosine_sim = self.compute_similarity(attended_demand, supply_vector)

        # Step 5: LLM推理
        score, gap_features = self.reasoning_agent(attended_demand, supply_vector)

        # Step 6: 技能缺口分析
        gap_logits = self.gap_classifier(gap_features)

        return {
            "score": score.squeeze(-1),
            "demand_vector": demand_vector,
            "supply_vector": supply_vector,
            "gap_logits": gap_logits,
            "cosine_sim": cosine_sim,
            "attention_weights": attention_weights
        }


class MatchingLoss(nn.Module):
    """匹配损失函数 - 多任务学习"""

    def __init__(self, margin: float = 0.2, gap_weight: float = 0.3):
        super().__init__()
        self.margin = margin
        self.gap_weight = gap_weight
        self.bce_loss = nn.BCELoss()
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        gap_labels: torch.Tensor = None
    ) -> Dict[str, torch.Tensor]:
        """
        计算损失
        Args:
            outputs: 模型输出
            labels: 匹配标签 (0/1)
            gap_labels: 技能缺口标签
        """
        # 匹配损失
        matching_loss = self.bce_loss(outputs["score"], labels.float())

        # 对比损失 (InfoNCE style)
        cosine_sim = outputs["cosine_sim"]
        contrastive_loss = F.mse_loss(cosine_sim, labels.float())

        total_loss = matching_loss + contrastive_loss

        # 技能缺口损失
        if gap_labels is not None:
            gap_loss = self.ce_loss(outputs["gap_logits"], gap_labels)
            total_loss = total_loss + self.gap_weight * gap_loss
        else:
            gap_loss = torch.tensor(0.0)

        return {
            "total_loss": total_loss,
            "matching_loss": matching_loss,
            "contrastive_loss": contrastive_loss,
            "gap_loss": gap_loss
        }
