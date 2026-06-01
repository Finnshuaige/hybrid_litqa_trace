
"""
模块三：防幻觉大模型生成器
==========================
基于 OpenAI 兼容 API 的学术问答生成器，核心能力：

1. 严格防幻觉：仅基于提供的检索文献作答，绝不自编内容
2. 强制溯源：每句话后必须标注 [来源: 文件名_第X页]
3. 多模型兼容：无缝支持 DeepSeek / Kimi / Qwen / GLM 等类 OpenAI 接口
4. 支持流式输出：便于前端实时展示生成过程

所有参数从 config.settings 集中读取。
"""

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from openai import OpenAI
from dotenv import load_dotenv

# 确保从项目根目录运行时能找到 config 包
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.settings import (
    API_KEY,
    BASE_URL,
    DEFAULT_CONTEXT_MAX_CHARS,
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_TEMPERATURE,
    ENV_PATH,
    MODEL_NAME,
    PROJECT_ROOT,
    SYSTEM_PROMPT,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# 加载项目根目录的 .env 文件
if ENV_PATH.exists():
    load_dotenv(dotenv_path=str(ENV_PATH))
    logger.info("已加载环境配置文件: %s", ENV_PATH)
else:
    load_dotenv()


def _build_context(chunks: List[Dict[str, Any]], max_chars: int = DEFAULT_CONTEXT_MAX_CHARS) -> str:
    """
    将检索到的 chunk 列表拼接为格式化的参考文本，用于填入 User Message。

    每个 chunk 的格式:
      【文献片段 N】(来源: {filename}, 第 {page} 页)
      {content}
    """
    parts: List[str] = []
    total_len = 0

    for i, chunk in enumerate(chunks, start=1):
        source_file = chunk["metadata"]["source_file"]
        page = chunk["metadata"]["page"]
        content = chunk["content"].strip()

        header = f"【文献片段 {i}】(来源: {source_file}, 第 {page} 页)"
        block = f"{header}\n{content}"

        if total_len + len(block) > max_chars:
            remaining = max_chars - total_len - 100
            if remaining > 0:
                block = block[:remaining] + "\n...(内容过长，已截断)"
            else:
                break

        parts.append(block)
        total_len += len(block)

    return "\n\n".join(parts)


class AcademicLLMGenerator:
    """
    防幻觉学术问答生成器。

    使用 OpenAI 兼容接口调用 LLM，严格基于检索到的文献片段作答，
    每句话强制标注出处以防止模型幻觉。
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
    ):
        self.api_key = api_key or API_KEY
        if not self.api_key:
            raise ValueError(
                "未找到 API Key。请通过以下任一方式提供:\n"
                "  1. 参数: AcademicLLMGenerator(api_key='sk-xxx')\n"
                "  2. 环境变量: $env:API_KEY='sk-xxx'\n"
                "  3. .env 文件（项目根目录）: API_KEY=sk-xxx"
            )

        self.base_url = base_url or BASE_URL
        self.model_name = model_name or MODEL_NAME
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

        logger.info("LLM 生成器初始化完成")
        logger.info("  Base URL: %s", self.base_url)
        logger.info("  Model:    %s", self.model_name)
        logger.info("  Temp:     %.2f | Max Tokens: %d", self.temperature, self.max_tokens)

    def generate(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        max_context_chars: int = DEFAULT_CONTEXT_MAX_CHARS,
    ) -> str:
        """同步调用 LLM，根据检索到的文献片段生成学术回答。"""
        context = _build_context(retrieved_chunks, max_context_chars)

        user_message = (
            f"【参考学术文献】\n{context}\n\n"
            f"【用户问题】\n{query}\n\n"
            f"请根据以上文献内容回答。注意：每句话后必须标注 [来源: 文件名_第X页]。"
        )

        logger.info("发送请求到 LLM (context: %d chars, query: %d chars)...",
                     len(context), len(query))

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=False,
            )
        except Exception as e:
            logger.error("LLM API 调用失败: %s", e)
            return f"[生成失败] API 调用异常: {e}"

        answer = response.choices[0].message.content
        if answer is None:
            return "[生成失败] 模型返回为空"

        logger.info("生成完成，回答长度: %d 字符", len(answer))
        return answer

    def generate_stream(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        max_context_chars: int = DEFAULT_CONTEXT_MAX_CHARS,
    ) -> Generator[str, None, None]:
        """流式调用 LLM，逐 token 返回生成内容，适用于前端实时展示。"""
        context = _build_context(retrieved_chunks, max_context_chars)

        user_message = (
            f"【参考学术文献】\n{context}\n\n"
            f"【用户问题】\n{query}\n\n"
            f"请根据以上文献内容回答。注意：每句话后必须标注 [来源: 文件名_第X页]。"
        )

        logger.info("流式请求 LLM (context: %d chars)...", len(context))

        try:
            stream = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
            )
        except Exception as e:
            logger.error("LLM 流式调用失败: %s", e)
            yield f"\n[生成失败] API 调用异常: {e}"
            return

        total_chars = 0
        for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                total_chars += len(delta.content)
                yield delta.content

        logger.info("流式生成完成，共计 %d 字符", total_chars)


# ============================================================
# 端到端测试：提问 → 检索 → 生成
# ============================================================
if __name__ == "__main__":
    print("\n" + "█" * 60)
    print("  模块三 端到端测试：提问 → 检索 → 生成")
    print("█" * 60)

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    CHUNKS_JSON = str(
        PROJECT_ROOT / "data" / "processed" / "docs_chunks.json"
    )

    if not os.path.exists(CHUNKS_JSON):
        logger.error("找不到 %s，请先运行 core/parser/pdf_processor.py", CHUNKS_JSON)
        sys.exit(1)

    api_key = API_KEY
    if not api_key:
        print("\n⚠️  未检测到 API_KEY 环境变量")
        print("   请在 .env 文件中设置 API_KEY=sk-xxx\n")
    else:
        print(f"\n✓ API Key 已加载 ({api_key[:8]}...)")

    print("\n[1/3] 初始化混合检索器...")
    from core.retrieval.hybrid_search import HybridRetriever

    retriever = HybridRetriever(chunks_json_path=CHUNKS_JSON)
    print("✓ 检索器就绪")

    print("\n[2/3] 初始化 LLM 生成器...")
    try:
        generator = AcademicLLMGenerator()
        print("✓ 生成器就绪")
    except ValueError as e:
        logger.error("生成器初始化失败: %s", e)
        sys.exit(1)

    print("\n[3/3] 进入问答模式（输入 'quit' 退出）\n")
    print("-" * 60)

    test_questions = [
        "什么是注意力机制？",
        "Transformer 的核心架构是什么？",
        "搜索推荐系统如何保持稳定性？",
    ]

    for query in test_questions:
        print(f"\n{'─' * 60}")
        print(f"❓ 问题: {query}")
        print(f"{'─' * 60}")

        print("  [检索中...]")
        chunks = retriever.search(query, top_k=5)
        if not chunks:
            print("  ⚠️ 未检索到相关文献，跳过")
            continue

        print(f"  ✓ 检索完成，获得 {len(chunks)} 条参考片段:")
        for c in chunks:
            print(f"    - {c['metadata']['source_file']} 第{c['metadata']['page']}页 "
                  f"(Score: {c['rerank_score']:.3f})")

        print("\n  [生成中...]")
        answer = generator.generate(query, chunks)
        print(f"\n📝 回答:\n{answer}")

    print(f"\n{'─' * 60}")
    print("💬 现在可以自由提问（输入 'quit' 退出）\n")

    while True:
        try:
            user_query = input("❓ 请输入问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_query:
            continue
        if user_query.lower() in ("quit", "exit", "q"):
            print("再见！")
            break

        print("  [检索中...]")
        chunks = retriever.search(user_query, top_k=5)
        if not chunks:
            print("  ⚠️ 未检索到相关文献")
            continue

        print("\n📝 回答（流式）: ", end="", flush=True)
        for token in generator.generate_stream(user_query, chunks):
            print(token, end="", flush=True)
        print()

    print("\n" + "=" * 60)
    print("端到端测试完毕 ✓")
    print("=" * 60)
