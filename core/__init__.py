"""
core — 混合检索文献问答与溯源系统核心模块

模块结构:
  core.parser.pdf_processor      — PDF 解析与溯源切块（模块一）
  core.retrieval.hybrid_search   — BM25 + 向量检索 + Reranker 重排（模块二）
  core.generation.llm_engine     — 防幻觉大模型生成器（模块三）

便捷导入:
  from core import HybridRetriever, AcademicLLMGenerator
"""

from core.parser.pdf_processor import process_docs_folder, process_pdf
from core.retrieval.hybrid_search import HybridRetriever
from core.generation.llm_engine import AcademicLLMGenerator

__all__ = [
    "process_docs_folder",
    "process_pdf",
    "HybridRetriever",
    "AcademicLLMGenerator",
]
