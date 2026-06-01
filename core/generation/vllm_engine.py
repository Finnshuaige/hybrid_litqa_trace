"""
vLLM 本地推理引擎 — 基于 PagedAttention 的极限显存优化
=====================================================

专为 8GB 显存设备设计，核心技术：
  1. PagedAttention — 动态管理 KV Cache，彻底杜绝碎片化 OOM
  2. gpu_memory_utilization=0.65 — 严格限制显存占用 ≤ 5.2GB
  3. max_model_len=2048 — 限制上下文窗口防止超长序列撑爆显存
  4. enforce_eager=False — 启用 CUDA Graph 加速小 batch 推理
  5. dtype="half" — FP16 半精度推理，Qwen2.5-1.5B 仅占 ~3GB

推荐模型（8GB 显存友好）:
  - Qwen/Qwen2.5-1.5B-Instruct    (~3GB FP16, 首选)
  - Qwen/Qwen2.5-0.5B-Instruct    (~1GB FP16, 极限节省)
  - BAAI/bge-m3                    (Embedding, ~2.2GB)

使用方法:
    engine = LocalVLLMEngine(model_name="Qwen/Qwen2.5-1.5B-Instruct")
    for token in engine.generate_stream(prompt):
        print(token, end="", flush=True)
"""

from __future__ import annotations

import logging
from typing import Generator, List, Optional

logger = logging.getLogger(__name__)

# vLLM 是可选依赖 — 仅在需要本地推理时导入
try:
    from vllm import LLM, SamplingParams

    _VLLM_AVAILABLE = True
except ImportError:
    _VLLM_AVAILABLE = False
    LLM = None  # type: ignore
    SamplingParams = None  # type: ignore
    logger.warning(
        "vLLM 未安装。如需本地推理，请运行:\n"
        "  pip install vllm\n"
        "或使用端云混合模式（仅云端 API）。"
    )

# ============================================================
# 8GB 显存专用采样参数
# ============================================================
_LOCAL_SAMPLING_PARAMS = SamplingParams(
    temperature=0.3,
    top_p=0.9,
    max_tokens=512,
    repetition_penalty=1.05,
    skip_special_tokens=True,
) if SamplingParams else None


# ============================================================
# LocalVLLMEngine — 单例化的本地推理核心
# ============================================================
class LocalVLLMEngine:
    """
    基于 vLLM PagedAttention 的本地小模型推理引擎。

    关键特性:
      - 全生命周期内 LLM 实例只加载一次（单例模式）
      - PagedAttention 动态管理 KV Cache，消除碎片化 OOM
      - 支持流式与非流式两种输出模式
      - 自动检测 vLLM 是否可用，不可用时静默降级

    显存预算（8GB 设备）:
      ┌──────────────────────────────────────┐
      │ 系统预留           ~1.0 GB           │
      │ Embedding 模型     ~1.2 GB (bge-small)│
      │ Reranker 模型      ~1.1 GB (bge-base) │
      │ vLLM 模型          ~3.0 GB (Qwen-1.5B)│
      │ KV Cache / 开销    ~1.5 GB            │
      │ 总占用             ~7.8 GB (安全边界) │
      └──────────────────────────────────────┘
    """

    _instance: Optional["LocalVLLMEngine"] = None
    _llm: Optional[LLM] = None

    def __new__(
        cls,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        **kwargs,
    ) -> "LocalVLLMEngine":
        """单例模式：整个进程生命周期只加载一次 vLLM 模型。"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        gpu_memory_utilization: float = 0.65,
        max_model_len: int = 2048,
        dtype: str = "half",
        trust_remote_code: bool = True,
    ):
        """
        初始化本地 vLLM 推理引擎。

        Args:
            model_name: HuggingFace 模型名或本地路径。
            gpu_memory_utilization: GPU 显存利用率上限 (0~1)。
                                    8GB 设备推荐 0.65（预留约 2.8GB 给 Embedding/Reranker）。
            max_model_len: 最大上下文长度。限制以控制 KV Cache 大小。
            dtype: 推理精度 — "half" (FP16) 或 "auto"。
            trust_remote_code: 是否信任模型仓库中的自定义代码。
        """
        if self._initialized:
            return

        if not _VLLM_AVAILABLE:
            logger.error(
                "vLLM 不可用，LocalVLLMEngine 降级为空引擎。"
                "请运行: pip install vllm"
            )
            self._initialized = True
            return

        self.model_name = model_name
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.dtype = dtype

        logger.info("=" * 50)
        logger.info("正在加载本地 vLLM 模型: %s", model_name)
        logger.info("  显存利用率上限: %.0f%%", gpu_memory_utilization * 100)
        logger.info("  最大上下文长度: %d tokens", max_model_len)
        logger.info("  推理精度:       %s", dtype)
        logger.info("  PagedAttention: 已启用（默认）")
        logger.info("=" * 50)

        try:
            self._llm = LLM(
                model=model_name,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
                # 8GB 设备关键参数 — 禁止自动扩缩，固定显存池
                enforce_eager=False,     # 启用 CUDA Graph（小 batch 加速）
                max_num_seqs=4,          # 最多同时处理 4 个序列
            )
        except Exception as e:
            logger.error("vLLM 模型加载失败: %s", e)
            self._llm = None

        self._initialized = True
        logger.info("LocalVLLMEngine 初始化完成 ✓")

    @property
    def is_available(self) -> bool:
        """检查本地 vLLM 引擎是否已成功加载。"""
        return self._llm is not None and _VLLM_AVAILABLE

    def _build_prompt(self, system_prompt: str, user_message: str) -> str:
        """
        构建 Qwen Chat 模板格式的完整 Prompt。
        适配 Qwen2.5-Instruct 的 ChatML 格式。
        """
        # Qwen2.5 使用 ChatML 格式
        prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_message}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return prompt

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.3,
        max_tokens: int = 512,
    ) -> str:
        """
        同步生成完整回答（非流式）。

        Args:
            prompt: 用户输入文本（已包含上下文）。
            system_prompt: 系统提示词。
            temperature: 采样温度。
            max_tokens: 最大生成 token 数。

        Returns:
            模型生成的完整文本。
        """
        if not self.is_available:
            return "[本地引擎不可用] vLLM 未正确加载，请检查 GPU 显存或模型路径。"

        full_prompt = self._build_prompt(system_prompt, prompt)

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=0.9,
            max_tokens=max_tokens,
            repetition_penalty=1.05,
            skip_special_tokens=True,
        )

        try:
            outputs = self._llm.generate([full_prompt], sampling_params)
            if outputs and len(outputs) > 0:
                return outputs[0].outputs[0].text
            return "[生成失败] 模型返回为空"
        except Exception as e:
            logger.error("vLLM 生成失败: %s", e)
            return f"[生成失败] {e}"

    def generate_stream(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.3,
        max_tokens: int = 512,
    ) -> Generator[str, None, None]:
        """
        流式逐 token 生成回答 — 适用于 Streamlit 实时展示。

        注意: vLLM 的 Python API 原生不支持 token-level 流式输出。
        这里采用模拟流式方案：一次性生成后逐字符 yield。

        如需真正的 token 级流式，请使用 vLLM 的 OpenAI 兼容 Server 模式
        （`vllm serve` 启动 API 服务，然后用 AsyncOpenAI 调用）。
        """
        full_answer = self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # 模拟流式：每次 yield 1~3 个字符
        chunk_size = 3
        for i in range(0, len(full_answer), chunk_size):
            yield full_answer[i : i + chunk_size]


# ============================================================
# 便捷函数：快速创建本地引擎
# ============================================================
def create_local_engine(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    gpu_memory_utilization: float = 0.65,
) -> LocalVLLMEngine:
    """
    工厂函数：创建（或复用）LocalVLLMEngine 单例。

    使用示例:
        engine = create_local_engine()
        if engine.is_available:
            answer = engine.generate("什么是注意力机制？")
    """
    return LocalVLLMEngine(
        model_name=model_name,
        gpu_memory_utilization=gpu_memory_utilization,
    )


# ============================================================
# 本地测试入口
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    print("\n" + "=" * 50)
    print("  vLLM Local Engine — 8GB VRAM 测试")
    print("=" * 50)

    engine = create_local_engine()

    if not engine.is_available:
        print("\n⚠️  vLLM 不可用 — 请确认:")
        print("  1. pip install vllm")
        print("  2. GPU 显存 ≥ 4GB")
        print("  3. CUDA 版本 ≥ 11.8\n")
    else:
        test_query = "什么是注意力机制？请简要解释。"
        print(f"\n📝 Query: {test_query}")
        print(f"\n🤖 生成中...\n")

        for chunk in engine.generate_stream(test_query):
            print(chunk, end="", flush=True)
        print("\n\n✅ 测试完成")
