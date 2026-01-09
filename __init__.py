"""
中非职教供需精准匹配算法
Dual-Tower Deep Network with RAG Enhancement for China-Africa
Vocational Education Supply-Demand Matching
"""

from .models import (
    DualTowerMatchingNetwork,
    DemandEncoder,
    SupplyEncoder,
    CrossAttentionLayer,
    RAGContext,
    LLMReasoningAgent,
    MatchingLoss,
    MatchingResult
)

from .data_processor import (
    DemandData,
    SupplyData,
    MatchingDataset,
    VectorDatabase,
    KnowledgeGraph,
    RAGRetriever,
    DataCollator,
    create_sample_data,
    load_data_from_json
)

from .inference import (
    MatchingEngine,
    GapAnalysisReport
)

from .trainer import Trainer

__version__ = "1.0.0"
__all__ = [
    "DualTowerMatchingNetwork",
    "DemandEncoder",
    "SupplyEncoder",
    "CrossAttentionLayer",
    "RAGContext",
    "LLMReasoningAgent",
    "MatchingLoss",
    "MatchingResult",
    "DemandData",
    "SupplyData",
    "MatchingDataset",
    "VectorDatabase",
    "KnowledgeGraph",
    "RAGRetriever",
    "DataCollator",
    "MatchingEngine",
    "GapAnalysisReport",
    "Trainer",
    "create_sample_data",
    "load_data_from_json"
]
