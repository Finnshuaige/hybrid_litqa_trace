"""
全局配置中心
============
集中管理项目中所有路径常量和超参数，消除代码中的硬编码字符串。

使用方式:
    from config.settings import RAW_DIR, PROCESSED_DIR, CHUNK_SIZE
"""

import os
from pathlib import Path

# ============================================================
# 项目根目录（config/ 的父目录，即 hybrid_litqa_trace/）
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ============================================================
# 数据目录
# ============================================================
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"

CHUNKS_JSON_PATH = PROCESSED_DIR / "docs_chunks.json"

ENV_PATH = PROJECT_ROOT / ".env"

# ============================================================
# 文档切块参数（模块一）
# ============================================================
CHUNK_SIZE = 500          # 目标切块大小（字符数）
CHUNK_OVERLAP = 50        # 相邻块重叠字符数
SENTENCE_END_CHARS = frozenset({".", "。"})

# ============================================================
# 混合检索参数（模块二）
# ============================================================
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

RETRIEVAL_TOP_K = 3        # 默认最终重排返回数
BM25_TOP_K = 10            # BM25 路召回数量
VECTOR_TOP_K = 10          # 向量路召回数量
RERANK_BATCH_SIZE = 16     # Reranker 批处理大小
ENCODER_MAX_SEQ_LENGTH = 512

# ============================================================
# 本地 vLLM 推理参数（模块三 — 端云混合调度）
# ============================================================
LOCAL_MODEL_NAME = os.getenv("LOCAL_MODEL_NAME") or "Qwen/Qwen2.5-1.5B-Instruct"
VLLM_GPU_MEM_UTIL = float(os.getenv("VLLM_GPU_MEM_UTIL") or "0.65")
VLLM_MAX_MODEL_LEN = int(os.getenv("VLLM_MAX_MODEL_LEN") or "2048")
VLLM_DTYPE = os.getenv("VLLM_DTYPE") or "half"

# 复杂度路由阈值
COMPLEXITY_LENGTH_THRESHOLD = 80  # 查询超过此长度路由至云端

# ============================================================
# 大模型生成参数（模块三）
# ============================================================
DEFAULT_LLM_TEMPERATURE = 0.3
DEFAULT_LLM_MAX_TOKENS = 2048
DEFAULT_CONTEXT_MAX_CHARS = 8000

# ============================================================
# 环境变量 & API 配置
# ============================================================
API_KEY = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or ""
BASE_URL = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.deepseek.com/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "deepseek-chat"

# 国内用户可取消注释以使用 HF 镜像:
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ============================================================
# System Prompt（防幻觉核心）
# ============================================================
SYSTEM_PROMPT = (
    "你是一个严谨的学术科研助手。请你仅仅根据提供的【参考学术文献】内容，回答用户的问题。\n\n"
    "【回答要求】\n"
    "1. 绝对忠实于原文：必须且只能基于提供的文献内容进行回答，绝不能编造或引入外部知识（防幻觉）。"
    "如果文献内容不足以回答问题，请直接回复'根据提供的文献，无法全面解答该问题'。\n"
    "2. 强制溯源：在你回答的每一句话或每一个核心观点后，"
    "必须使用角标标明出处。格式严格为：[来源: 文件名_第X页]。\n"
    "3. 回答结构：请条理清晰地组织答案，可以使用项目符号。"
)

# ============================================================
# 导出列表
# ============================================================
__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "RAW_DIR",
    "PROCESSED_DIR",
    "INDEX_DIR",
    "CHUNKS_JSON_PATH",
    "ENV_PATH",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "EMBEDDING_MODEL_NAME",
    "RERANKER_MODEL_NAME",
    "RETRIEVAL_TOP_K",
    "BM25_TOP_K",
    "VECTOR_TOP_K",
    "RERANK_BATCH_SIZE",
    "LOCAL_MODEL_NAME",
    "VLLM_GPU_MEM_UTIL",
    "VLLM_MAX_MODEL_LEN",
    "VLLM_DTYPE",
    "COMPLEXITY_LENGTH_THRESHOLD",
    "DEFAULT_LLM_TEMPERATURE",
    "DEFAULT_LLM_MAX_TOKENS",
    "DEFAULT_CONTEXT_MAX_CHARS",
    "API_KEY",
    "BASE_URL",
    "MODEL_NAME",
    "SYSTEM_PROMPT",
]
