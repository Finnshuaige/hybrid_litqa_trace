
"""
模块二：混合检索与重排引擎
==========================
实现 BM25 稀疏检索 + BGE 稠密向量检索 + CrossEncoder 重排的混合检索引擎。

┌──────────────────────────────────────────────────────────────┐
│                双路混合检索 Pipeline 架构                      │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│   用户 Query                                                 │
│       │                                                      │
│       ├──────────────┬────────────────┐                      │
│       ▼              ▼                ▼                      │
│  ┌─────────┐   ┌──────────┐   ┌──────────────┐              │
│  │ jieba   │   │ BGE      │   │ BM25 索引    │              │
│  │ 分词    │   │ Small-zh │   │ (预构建)     │              │
│  │         │   │ 1.5 编码 │   │              │              │
│  └────┬────┘   └────┬─────┘   └──────┬───────┘              │
│       │              │               │                       │
│       ▼              ▼               ▼                       │
│  ┌─────────┐   ┌──────────┐   ┌──────────────┐              │
│  │ BM25    │   │ 向量检索 │   │  关键词匹配  │              │
│  │ 打分    │   │ cosine   │   │  (TF-IDF)    │              │
│  │         │   │ 相似度   │   │              │              │
│  └────┬────┘   └────┬─────┘   └──────┬───────┘              │
│       │              │               │                       │
│       └──────────────┴───────────────┘                       │
│                      │                                       │
│              ┌───────▼────────┐                              │
│              │ chunk_id 去重  │  候选池 (~20条)              │
│              │ BM25 优先排列  │                              │
│              └───────┬────────┘                              │
│                      │                                       │
│              ┌───────▼────────┐                              │
│              │ BGE-Reranker   │  CrossEncoder 精细打分        │
│              │ Base 重排      │  (Query, Chunk) 对           │
│              └───────┬────────┘                              │
│                      │                                       │
│              ┌───────▼────────┐                              │
│              │ Top-K 结果     │  rerank_score 降序            │
│              │ + 溯源元数据   │  source_file + page           │
│              └────────────────┘                              │
│                                                              │
│  核心技术:                                                   │
│    稀疏路 (BM25):   精确关键词匹配，召回率高                   │
│    稠密路 (BGE):    语义相似度，泛化能力强                     │
│    Reranker:        CrossEncoder 精排，融合双路优势            │
└──────────────────────────────────────────────────────────────┘

两路召回 → 合并去重 → Reranker 精排 → 输出 Top-K 溯源结果。
所有参数从 config.settings 集中读取。
"""

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jieba
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

# 确保从项目根目录运行时能找到 config 包
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.settings import (
    BM25_TOP_K,
    CHUNKS_JSON_PATH,
    EMBEDDING_MODEL_NAME,
    ENCODER_MAX_SEQ_LENGTH,
    RERANK_BATCH_SIZE,
    RERANKER_MODEL_NAME,
    RETRIEVAL_TOP_K,
    VECTOR_TOP_K,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _tokenize(text: str) -> List[str]:
    """
    中英文混合分词器（用于 BM25 索引构建和查询）。
    1. 先用 jieba 对全文进行粗切分。
    2. 对纯 ASCII 片段进一步按单词拆分并小写化。
    3. 过滤空 token 和单字符标点。
    """
    tokens: List[str] = []
    for seg in jieba.cut(text):
        seg = seg.strip()
        if not seg:
            continue
        if seg.isascii():
            subtokens = re.findall(r"[a-zA-Z0-9]+", seg)
            tokens.extend(t.lower() for t in subtokens if len(t) > 1)
        else:
            tokens.append(seg)
    return tokens


class HybridRetriever:
    """
    混合检索与重排引擎。

    检索流程:
      1. BM25 稀疏召回 Top-K
      2. BGE 稠密向量召回 Top-K
      3. 两路结果基于 chunk_id 去重合并 → 候选池
      4. CrossEncoder 重排候选池 → 输出最终 Top-K

    使用示例:
        retriever = HybridRetriever()
        results = retriever.search("什么是注意力机制？", top_k=3)
    """

    def __init__(
        self,
        chunks_json_path: Optional[str] = None,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        reranker_model_name: str = RERANKER_MODEL_NAME,
        device: Optional[str] = None,
    ):
        """
        初始化混合检索器：加载数据、构建索引、加载模型。
        """
        if chunks_json_path is None:
            chunks_json_path = str(CHUNKS_JSON_PATH)

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        logger.info("使用设备: %s", self.device)

        if self.device == "cuda":
            free_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            logger.info("GPU 总显存: %.1f GB，约束上限 3GB", free_mem)

        self.chunks: List[Dict[str, Any]] = self._load_chunks(chunks_json_path)
        self.chunk_texts: List[str] = [c["content"] for c in self.chunks]
        logger.info("已加载 %d 个 Chunk", len(self.chunks))

        self._build_bm25_index()
        self._build_embedding_index(embedding_model_name)
        self._load_reranker(reranker_model_name)

        logger.info("HybridRetriever 初始化完成 ✓")

    def _load_chunks(self, path: str) -> List[Dict[str, Any]]:
        """从 JSON 文件加载 chunk 列表，并进行基本校验。"""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(
                f"Chunk 文件不存在: {path}\n"
                f"请先运行 core/parser/pdf_processor.py 生成数据"
            )

        with open(file_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        if not isinstance(chunks, list) or len(chunks) == 0:
            raise ValueError("Chunk 文件为空或格式不正确")

        required_keys = {"chunk_id", "content", "metadata"}
        for i, chunk in enumerate(chunks):
            missing = required_keys - set(chunk.keys())
            if missing:
                raise ValueError(f"第 {i} 个 Chunk 缺少字段: {missing}")

        return chunks

    def _build_bm25_index(self):
        """在 CPU 上构建 BM25 索引。"""
        logger.info("正在构建 BM25 索引 (CPU)...")
        self.bm25_corpus: List[List[str]] = []
        for text in self.chunk_texts:
            tokens = _tokenize(text)
            self.bm25_corpus.append(tokens if tokens else ["<empty>"])
        self.bm25 = BM25Okapi(self.bm25_corpus)
        logger.info("BM25 索引构建完成，共 %d 篇文档", len(self.bm25_corpus))

    def _build_embedding_index(self, model_name: str):
        """加载 BGE Embedding 模型并将所有 chunk 编码为向量。"""
        logger.info("正在加载 Embedding 模型: %s", model_name)
        self.encoder = SentenceTransformer(model_name, device=self.device)
        self.encoder.max_seq_length = ENCODER_MAX_SEQ_LENGTH
        logger.info(
            "Embedding 模型加载完成，向量维度: %d",
            self.encoder.get_sentence_embedding_dimension(),
        )

        logger.info("正在编码 %d 个 Chunk（batch_size=64）...", len(self.chunk_texts))
        self.chunk_embeddings = self.encoder.encode(
            self.chunk_texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_tensor=True,
        )
        if self.device == "cuda" and self.chunk_embeddings.device.type != "cuda":
            self.chunk_embeddings = self.chunk_embeddings.to(self.device)

        logger.info(
            "向量编码完成，矩阵形状: %s，占用约 %.1f MB",
            self.chunk_embeddings.shape,
            self.chunk_embeddings.element_size()
            * self.chunk_embeddings.numel()
            / 1024**2,
        )

    def _load_reranker(self, model_name: str):
        """加载 BGE Reranker（CrossEncoder）模型到 GPU。"""
        logger.info("正在加载 Reranker 模型: %s", model_name)
        self.reranker = CrossEncoder(model_name, device=self.device, max_length=ENCODER_MAX_SEQ_LENGTH)
        logger.info("Reranker 模型加载完成 ✓")

    def _bm25_search(self, query: str, top_k: int = BM25_TOP_K) -> List[Tuple[int, float]]:
        """BM25 稀疏检索：返回 (chunk_index, bm25_score)。"""
        query_tokens = _tokenize(query)
        if not query_tokens:
            logger.warning("Query 分词后为空，BM25 召回跳过")
            return []

        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]

    def _vector_search(self, query: str, top_k: int = VECTOR_TOP_K) -> List[Tuple[int, float]]:
        """稠密向量检索：返回 Top-K (chunk_index, similarity_score)。"""
        query_embedding = self.encoder.encode(
            query, normalize_embeddings=True, convert_to_tensor=True,
        )
        if self.device == "cuda":
            query_embedding = query_embedding.to(self.device)

        similarities = (self.chunk_embeddings @ query_embedding.T).squeeze(-1)
        top_k_actual = min(top_k, len(similarities))
        top_values, top_indices = torch.topk(similarities, top_k_actual)
        return [(int(idx), float(val)) for idx, val in zip(top_indices, top_values)]

    def _deduplicate(
        self,
        bm25_results: List[Tuple[int, float]],
        vector_results: List[Tuple[int, float]],
    ) -> List[int]:
        """
        将 BM25 和向量检索两路结果基于 chunk 索引去重合并。
        BM25 结果排在前面，向量结果追加并跳过已出现的索引。
        """
        seen: set = set()
        merged: List[int] = []
        for idx, _ in bm25_results:
            if idx not in seen:
                seen.add(idx)
                merged.append(idx)
        for idx, _ in vector_results:
            if idx not in seen:
                seen.add(idx)
                merged.append(idx)
        logger.info(
            "合并去重: BM25 %d 条 + Vector %d 条 → 候选池 %d 条",
            len(bm25_results), len(vector_results), len(merged),
        )
        return merged

    def _rerank(
        self,
        query: str,
        candidate_indices: List[int],
        top_k: int = RETRIEVAL_TOP_K,
    ) -> List[Dict[str, Any]]:
        """使用 CrossEncoder 对候选池中的每个 chunk 与 query 进行相关性打分。"""
        if not candidate_indices:
            logger.warning("候选池为空，无法重排")
            return []

        pairs: List[Tuple[str, str]] = []
        for idx in candidate_indices:
            pairs.append((query, self.chunk_texts[idx]))

        logger.info("Reranker 正在对 %d 个候选打分...", len(pairs))
        scores = self.reranker.predict(
            pairs, batch_size=RERANK_BATCH_SIZE, show_progress_bar=False, convert_to_tensor=True,
        )
        if isinstance(scores, torch.Tensor):
            scores = scores.cpu().numpy()
        scores = np.array(scores).flatten()

        ranked_order = np.argsort(scores)[::-1]

        results: List[Dict[str, Any]] = []
        for rank, order_idx in enumerate(ranked_order[:top_k]):
            chunk_idx = candidate_indices[order_idx]
            chunk = self.chunks[chunk_idx]
            results.append(
                {
                    "rank": rank + 1,
                    "chunk_id": chunk["chunk_id"],
                    "content": chunk["content"],
                    "rerank_score": round(float(scores[order_idx]), 4),
                    "metadata": {
                        "source_file": chunk["metadata"]["source_file"],
                        "page": chunk["metadata"]["page"],
                        "char_count": chunk["metadata"]["char_count"],
                    },
                }
            )

        logger.info("重排完成，返回 Top-%d 结果", len(results))
        return results

    def search(
        self,
        query: str,
        top_k: int = RETRIEVAL_TOP_K,
        bm25_k: int = BM25_TOP_K,
        vector_k: int = VECTOR_TOP_K,
    ) -> List[Dict[str, Any]]:
        """
        执行完整的混合检索 + 重排流程。
        """
        if not query or not query.strip():
            logger.warning("查询为空")
            return []

        logger.info("=" * 50)
        logger.info("Query: %s", query)

        bm25_results = self._bm25_search(query, top_k=bm25_k)
        logger.info("BM25 召回: %d 条", len(bm25_results))

        vector_results = self._vector_search(query, top_k=vector_k)
        logger.info("Vector 召回: %d 条", len(vector_results))

        candidate_indices = self._deduplicate(bm25_results, vector_results)
        final_results = self._rerank(query, candidate_indices, top_k=top_k)

        for res in final_results:
            logger.info(
                "  Rank %d | Score %.4f | %s (第 %d 页)",
                res["rank"], res["rerank_score"],
                res["metadata"]["source_file"], res["metadata"]["page"],
            )

        logger.info("=" * 50)
        return final_results


# ============================================================
# 主程序入口：测试用例
# ============================================================
if __name__ == "__main__":
    CHUNKS_JSON = str(CHUNKS_JSON_PATH)

    if not os.path.exists(CHUNKS_JSON):
        logger.error(
            "找不到 %s\n请先运行 core/parser/pdf_processor.py 生成 chunk 数据",
            CHUNKS_JSON,
        )
        sys.exit(1)

    test_queries = [
        "什么是注意力机制？",
        "Transformer 模型的原理是什么？",
        "如何评估搜索推荐系统的稳定性？",
        "神经机器翻译中的编码器-解码器架构",
        "Prompt Engineering for Large Language Models",
    ]

    logger.info("正在初始化 HybridRetriever，首次运行会自动下载模型...")
    retriever = HybridRetriever(chunks_json_path=CHUNKS_JSON)

    for query in test_queries:
        print("\n" + "◀" * 30)
        print(f"【查询】{query}")
        print("◀" * 30)

        try:
            results = retriever.search(query, top_k=3)
        except Exception as e:
            logger.error("检索异常: %s", e)
            continue

        if not results:
            print("  (无结果)")
            continue

        for res in results:
            print(f"\n--- Rank {res['rank']} | Reranker Score: {res['rerank_score']:.4f} ---")
            print(f"来源: {res['metadata']['source_file']} 第 {res['metadata']['page']} 页")
            content_preview = res["content"][:200].replace("\n", " ")
            print(f"内容: {content_preview}...")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 50)
    print("所有测试查询执行完毕 ✓")
    print("=" * 50)
