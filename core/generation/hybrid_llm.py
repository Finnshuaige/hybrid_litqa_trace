"""
HybridLLMDispatcher — 端云混合智能调度器
=========================================

核心设计理念：在 8GB 显存设备上，小模型处理简单问题（低延迟、零网络
开销、隐私保护），云端大模型处理复杂推理问题（高精度、强泛化）。

调度策略（三层漏斗）:
  1. 本地不可用时 → 全量走云端（静默降级）
  2. 本地可用 + 简单问题 → 本地 vLLM 小模型
  3. 本地可用 + 复杂问题 → 云端大模型 API

问题复杂度判定:
  - 基于规则（快速）：查询长度、关键词匹配、是否含数学/逻辑推理
  - 可扩展为轻量分类器（未来方向）

使用示例:
    dispatcher = HybridLLMDispatcher()
    # 自动路由 — 调用方无需关心底层是本地还是云端
    for token in dispatcher.generate_stream(query, chunks):
        yield token
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Generator, List, Optional

logger = logging.getLogger(__name__)

# ── 复杂度判定规则 ──────────────────────────────────────────
# 包含这些模式的问题 → 判定为"复杂"，路由至云端
_COMPLEX_PATTERNS: List[str] = [
    # 多跳推理 / 比较分析
    r"(比较|对比|区别|异同|优缺点|vs\.?)",
    r"(为什么|原因|原理|机制|如何.*实现)",
    # 数学 / 公式
    r"(\$.*\$|\\begin\{|损失函数|梯度|概率|期望|方差)",
    # 方法论 / 深层分析
    r"(改进.*方法|创新点|贡献|局限性|未来.*方向|总结.*归纳)",
    r"(实验.*设计|评估.*指标|消融.*实验|基准.*测试)",
    # 综合 / 归纳
    r"(综合.*分析|归纳.*总结|系统.*综述|梳理.*脉络)",
]

# 查询长度阈值（字符数）— 超过此长度判定为复杂问题
_LENGTH_THRESHOLD: int = 80

# ── 路由枚举 ────────────────────────────────────────────────
from enum import Enum, auto


class Route(Enum):
    LOCAL = auto()   # 走本地 vLLM 小模型
    CLOUD = auto()   # 走云端大模型 API
    FALLBACK = auto()  # 本地不可用，降级为云端


# ============================================================
# HybridLLMDispatcher
# ============================================================
class HybridLLMDispatcher:
    """
    端云混合调度器：根据问题复杂度自动选择推理后端。

    架构示意:
      ┌──────────────┐
      │  用户 Query   │
      └──────┬───────┘
             │
      ┌──────▼───────┐
      │ 复杂度判定器  │
      │ (规则+启发式) │
      └──┬────────┬──┘
         │ 简单   │ 复杂
    ┌────▼───┐ ┌──▼──────┐
    │ vLLM   │ │ 云端 API │
    │ 本地   │ │ DeepSeek │
    │ 1.5B   │ │ / GPT    │
    └────┬───┘ └──┬──────┘
         │        │
    ┌────▼────────▼──┐
    │  统一流式输出   │
    └────────────────┘
    """

    def __init__(
        self,
        local_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        gpu_memory_utilization: float = 0.65,
        cloud_api_key: Optional[str] = None,
        cloud_base_url: Optional[str] = None,
        cloud_model_name: Optional[str] = None,
    ):
        """
        初始化混合调度器。

        Args:
            local_model_name: 本地 vLLM 模型名。
            gpu_memory_utilization: 本地模型显存利用率上限。
            cloud_api_key: 云端 API Key（可选，从环境变量读取）。
            cloud_base_url: 云端 API 地址。
            cloud_model_name: 云端模型名。
        """
        # ── 本地引擎（懒加载） ──
        self._local_engine = None
        self._local_model_name = local_model_name
        self._gpu_memory_utilization = gpu_memory_utilization

        # ── 云端生成器（懒加载） ──
        self._cloud_generator = None
        self._cloud_api_key = cloud_api_key
        self._cloud_base_url = cloud_base_url
        self._cloud_model_name = cloud_model_name

        # ── 统计计数器 ──
        self.stats = {"local": 0, "cloud": 0, "total": 0}

        logger.info("HybridLLMDispatcher 初始化完成（本地模型将在首次调用时加载）")

    # ── 懒加载属性 ──────────────────────────────────────────

    @property
    def local_engine(self):
        """懒加载本地 vLLM 引擎。"""
        if self._local_engine is None:
            try:
                from core.generation.vllm_engine import create_local_engine
                self._local_engine = create_local_engine(
                    model_name=self._local_model_name,
                    gpu_memory_utilization=self._gpu_memory_utilization,
                )
            except Exception as e:
                logger.warning("本地引擎加载失败: %s，将全部路由至云端", e)
                self._local_engine = None
        return self._local_engine

    @property
    def cloud_generator(self):
        """懒加载云端 LLM 生成器。"""
        if self._cloud_generator is None:
            try:
                from core.generation.llm_engine import AcademicLLMGenerator

                kwargs = {}
                if self._cloud_api_key:
                    kwargs["api_key"] = self._cloud_api_key
                if self._cloud_base_url:
                    kwargs["base_url"] = self._cloud_base_url
                if self._cloud_model_name:
                    kwargs["model_name"] = self._cloud_model_name

                self._cloud_generator = AcademicLLMGenerator(**kwargs)
            except Exception as e:
                logger.error("云端生成器加载失败: %s", e)
                raise RuntimeError(f"云端生成器不可用: {e}")
        return self._cloud_generator

    # ── 核心：复杂度判定 ────────────────────────────────────

    @staticmethod
    def _is_complex(query: str) -> bool:
        """
        基于规则的问题复杂度判定。

        判定为"复杂"的条件（满足任一即判定）:
          1. 查询长度超过阈值（>80 字符）
          2. 匹配任一复杂模式正则
          3. 包含多个问号（多问题）

        Returns:
            True  → 路由至云端
            False → 使用本地模型
        """
        # 规则 1: 长度阈值
        if len(query) > _LENGTH_THRESHOLD:
            return True

        # 规则 2: 正则模式匹配
        query_lower = query.lower()
        for pattern in _COMPLEX_PATTERNS:
            if re.search(pattern, query_lower):
                return True

        # 规则 3: 多问题（两个以上问号）
        if query.count("?") + query.count("？") >= 2:
            return True

        return False

    # ── 路由决策 ────────────────────────────────────────────

    def _decide_route(self, query: str) -> Route:
        """
        综合决定推理路由。

        决策树:
          if 本地引擎不可用:
              → FALLBACK (云端)
          elif 问题复杂:
              → CLOUD
          else:
              → LOCAL
        """
        engine = self.local_engine
        if engine is None or not engine.is_available:
            logger.info("路由决策: FALLBACK (本地引擎不可用)")
            return Route.FALLBACK

        if self._is_complex(query):
            logger.info("路由决策: CLOUD (复杂问题)")
            return Route.CLOUD

        logger.info("路由决策: LOCAL (简单问题)")
        return Route.LOCAL

    # ── 生成接口 ────────────────────────────────────────────

    def generate(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        system_prompt: str = "",
    ) -> str:
        """
        同步生成回答 — 自动路由到本地或云端。
        """
        route = self._decide_route(query)
        self.stats["total"] += 1

        if route == Route.LOCAL:
            self.stats["local"] += 1
            logger.info("→ 使用本地 vLLM 模型生成")

            ctx_text = "\n\n".join(
                f"【文献 {i}】(来源: {c['metadata']['source_file']}, "
                f"第 {c['metadata']['page']} 页)\n{c['content']}"
                for i, c in enumerate(retrieved_chunks, 1)
            )
            full_prompt = f"【参考学术文献】\n{ctx_text}\n\n【用户问题】\n{query}"

            return self.local_engine.generate(
                prompt=full_prompt,
                system_prompt=system_prompt,
            )

        else:
            self.stats["cloud"] += 1
            logger.info("→ 使用云端大模型 API 生成")
            return self.cloud_generator.generate(query, retrieved_chunks)

    def generate_stream(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        system_prompt: str = "",
    ) -> Generator[str, None, None]:
        """
        流式生成回答 — 自动路由 + 统一流式输出。
        """
        route = self._decide_route(query)
        self.stats["total"] += 1

        if route == Route.LOCAL:
            self.stats["local"] += 1
            logger.info("→ 流式生成 [本地 vLLM]")

            ctx_text = "\n\n".join(
                f"【文献 {i}】(来源: {c['metadata']['source_file']}, "
                f"第 {c['metadata']['page']} 页)\n{c['content']}"
                for i, c in enumerate(retrieved_chunks, 1)
            )
            full_prompt = f"【参考学术文献】\n{ctx_text}\n\n【用户问题】\n{query}"

            yield from self.local_engine.generate_stream(
                prompt=full_prompt,
                system_prompt=system_prompt,
            )

        else:
            self.stats["cloud"] += 1
            logger.info("→ 流式生成 [云端 API]")
            yield from self.cloud_generator.generate_stream(query, retrieved_chunks)

    def get_stats(self) -> Dict[str, int]:
        """获取调度统计信息。"""
        return dict(self.stats)


# ============================================================
# 便捷函数
# ============================================================
def create_hybrid_dispatcher(
    local_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    gpu_mem: float = 0.65,
) -> HybridLLMDispatcher:
    """
    工厂函数：创建端云混合调度器。

    使用示例:
        dispatcher = create_hybrid_dispatcher()
        answer = dispatcher.generate("什么是注意力机制？", chunks)
    """
    return HybridLLMDispatcher(
        local_model_name=local_model,
        gpu_memory_utilization=gpu_mem,
    )


# ============================================================
# 测试入口
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    # 复杂度判定测试（无需 GPU）
    test_queries = [
        ("什么是Transformer？", "简单"),
        ("为什么注意力机制比RNN更有效？请比较两者在长序列建模上的异同。", "复杂"),
        ("BERT和GPT的区别是什么？各自的优缺点有哪些？", "复杂"),
        ("请总结自然语言处理中注意力机制的研究进展", "复杂"),
        ("介绍一下深度学习", "简单"),
    ]

    print("\n" + "=" * 50)
    print("  复杂度判定测试")
    print("=" * 50)

    for query, expected in test_queries:
        is_complex = HybridLLMDispatcher._is_complex(query)
        label = "复杂→云端" if is_complex else "简单→本地"
        status = "✓" if (is_complex == (expected == "复杂")) else "✗"
        print(f"  {status} [{label}] {query[:50]}...")

    print("\n✅ 判定测试完成")
