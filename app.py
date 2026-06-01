
"""
模块四：Streamlit Web 可视化溯源界面
====================================
基于重构后的模块化架构，构建 ChatGPT 风格的学术文献问答与精准溯源界面。

核心设计:
  - @st.cache_resource 单例化检索器与生成器，防止 8GB 显存 OOM
  - st.write_stream 流式逐字输出 LLM 回答，打造实时对话体验
  - 侧边栏：系统状态 / 知识库统计 / Top-K 调试滑条 / 溯源面板
  - 每条 AI 回答下方可折叠的文献溯源卡片

启动命令:
  streamlit run app.py
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Generator

import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.settings import (
    API_KEY,
    CHUNKS_JSON_PATH,
    MODEL_NAME,
    RAW_DIR,
    RETRIEVAL_TOP_K,
    BM25_TOP_K,
    VECTOR_TOP_K,
)

# ============================================================
# 页面级配置（必须是第一个 st. 命令）
# ============================================================
st.set_page_config(
    page_title="🎓 NLP学术文献智能检索与溯源系统",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "混合检索大模型学术文献问答与溯源系统 | NLP 方向",
    },
)

# ============================================================
# 抑制子模块日志刷屏
# ============================================================
for _module in (
    "core.retrieval.hybrid_search",
    "core.generation.llm_engine",
    "core.parser.pdf_processor",
):
    logging.getLogger(_module).setLevel(logging.WARNING)

# ============================================================
# 缓存资源加载 — @st.cache_resource 保证 GPU 单例，永不 OOM
# ============================================================

@st.cache_resource(show_spinner="正在加载混合检索引擎（BM25 + BGE 向量索引 + Reranker）...")
def load_retriever() -> "HybridRetriever":
    """单例加载 HybridRetriever。整个 Streamlit 生命周期只加载一次。"""
    from core.retrieval.hybrid_search import HybridRetriever

    path = str(CHUNKS_JSON_PATH)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"数据文件不存在: {path}\n"
            f"请先运行: python core/parser/pdf_processor.py"
        )
    return HybridRetriever(chunks_json_path=path)


@st.cache_resource(show_spinner="正在加载大模型生成器...")
def load_generator():
    """单例加载 AcademicLLMGenerator。若未配置 API Key 则返回 None。"""
    if not API_KEY:
        return None
    from core.generation.llm_engine import AcademicLLMGenerator
    try:
        return AcademicLLMGenerator()
    except ValueError:
        return None


@st.cache_resource(show_spinner="正在加载端云混合调度器（本地 vLLM + 云端 API）...")
def load_hybrid_dispatcher():
    """
    单例加载 HybridLLMDispatcher。
    策略: 本地引擎可用时，简单问题走本地 vLLM，复杂问题走云端；
          本地不可用时全量降级云端。
    """
    from core.generation.hybrid_llm import HybridLLMDispatcher
    from config.settings import LOCAL_MODEL_NAME, VLLM_GPU_MEM_UTIL

    try:
        dispatcher = HybridLLMDispatcher(
            local_model_name=LOCAL_MODEL_NAME,
            gpu_memory_utilization=VLLM_GPU_MEM_UTIL,
        )
        return dispatcher
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=30)
def _count_chunks() -> int:
    """轻量缓存：每 30 秒更新一次 Chunk 数量，不重复读盘。"""
    if CHUNKS_JSON_PATH.exists():
        with open(CHUNKS_JSON_PATH, "r", encoding="utf-8") as f:
            return len(json.load(f))
    return 0

# ============================================================
# 自定义学术风格 CSS
# ============================================================

_CUSTOM_CSS = """
<style>
html, body, [class*="st-"] {
    font-family: "Segoe UI", "Microsoft YaHei", "Noto Sans SC", sans-serif;
}
.main-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: #1e3a5f;
    padding-bottom: 0.25rem;
    border-bottom: 2px solid #dde4ef;
    margin-bottom: 0.5rem;
}
.status-card {
    background: linear-gradient(135deg, #f7f9fc, #ecf0f5);
    border-radius: 10px;
    padding: 12px 16px;
    margin: 6px 0;
    border-left: 4px solid #2563eb;
}
.status-card.warn {
    border-left-color: #f59e0b;
    background: linear-gradient(135deg, #fffbeb, #fef3c7);
}
.status-card.error {
    border-left-color: #ef4444;
    background: linear-gradient(135deg, #fef2f2, #fee2e2);
}
div[data-testid="stExpander"] {
    border: 1px solid #e5e7eb;
    border-radius: 8px;
    margin-bottom: 5px;
}
.source-block {
    background: #f8fafc;
    border-left: 3px solid #93c5fd;
    padding: 10px 14px;
    border-radius: 5px;
    margin-bottom: 10px;
}
.source-block p { margin: 2px 0; }
</style>
"""

def _inject_css():
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================
# 侧边栏渲染
# ============================================================
def render_sidebar(retriever, generator, dispatcher, top_k_value: int):
    st.sidebar.markdown("## :bar_chart: 系统状态")

    # --- 检索器状态卡 ---
    if retriever is not None:
        st.sidebar.markdown(
            '<div class="status-card">'
            ':white_check_mark: **混合检索引擎**<br>'
            '<small>BM25 + BGE-small-zh-v1.5 + bge-reranker-base</small>'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.markdown(
            '<div class="status-card error">'
            ':x: **检索引擎未初始化**'
            '</div>',
            unsafe_allow_html=True,
        )

    # --- 生成器状态卡 ---
    if generator is not None:
        st.sidebar.markdown(
            f'<div class="status-card">'
            f':white_check_mark: **大模型生成器**<br>'
            f'<small>已连接: {MODEL_NAME}</small>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.markdown(
            '<div class="status-card warn">'
            ':warning: **大模型未配置**<br>'
            '<small>请编辑 `.env` 文件，设置 `API_KEY` 后重启应用</small>'
            '</div>',
            unsafe_allow_html=True,
        )

    # --- 端云混合调度器状态卡 ---
    if dispatcher is not None:
        local_ok = (
            dispatcher.local_engine is not None
            and dispatcher.local_engine.is_available
        )
        stats = dispatcher.get_stats()
        if local_ok:
            st.sidebar.markdown(
                '<div class="status-card">'
                ':zap: **端云混合调度器**<br>'
                f'<small>本地 vLLM 已就绪 | '
                f'统计: 本地 {stats["local"]} / 云端 {stats["cloud"]}</small>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.sidebar.markdown(
                '<div class="status-card warn">'
                ':cloud: **端云混合调度器（云模式）**<br>'
                '<small>本地 vLLM 未加载，全量路由至云端</small>'
                '</div>',
                unsafe_allow_html=True,
            )

    # --- 知识库统计 ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("## :books: 知识库概况")
    chunk_count = _count_chunks()
    pdf_files = list(RAW_DIR.glob("*.pdf")) if RAW_DIR.exists() else []
    pdf_count = len(pdf_files)

    c1, c2 = st.sidebar.columns(2)
    c1.metric("PDF 文献", str(pdf_count))
    c2.metric("文本 Chunk", str(chunk_count))

    # --- 调试控制台：Top-K 滑条 ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("## :control_knobs: 检索控制")
    new_top_k = st.sidebar.slider(
        "最终重排返回 Top-K",
        min_value=1,
        max_value=10,
        value=top_k_value,
        step=1,
        help="控制 Reranker 精排后返回给 LLM 和溯源展示的 Chunk 数量",
    )

    # --- 当前检索溯源信息 ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("## :mag: 当前溯源文献")

    sources = st.session_state.get("current_sources", [])
    if sources:
        for idx, src in enumerate(sources, 1):
            sf = src["metadata"]["source_file"]
            pg = src["metadata"]["page"]
            sc = src.get("rerank_score", 0.0)
            ct = src["content"]
            with st.sidebar.expander(
                f"[{idx}] {sf} · P{pg} · {sc:.3f}",
                expanded=(idx == 1),
            ):
                st.caption(f"**来源:** {sf}")
                st.caption(f"**页码:** 第 **{pg}** 页 | **相关性:** {sc:.4f}")
                st.text_area(
                    "原文片段",
                    value=ct,
                    height=160,
                    key=f"source_sidebar_{idx}",
                    label_visibility="collapsed",
                )
    else:
        st.sidebar.caption("提问后将在此展示检索到的文献原文")

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "混合检索大模型文献问答与溯源系统\n"
        "BM25 + Dense Retrieval + Reranker + LLM"
    )

    return new_top_k


# ============================================================
# 溯源来源卡片渲染
# ============================================================
def _render_source_expander(sources: List[Dict[str, Any]]):
    """
    在 AI 回答下方渲染可折叠的溯源原文卡片。
    包含: 原文内容、来源文件、页码、相关性得分、Chunk ID、字符数。
    每个卡片可独立展开查看原文。
    """
    with st.expander(":bookmark_tabs: 查看引用原文与溯源信息", expanded=False):
        # ── 溯源统计摘要 ──
        top_score = sources[0].get("rerank_score", 0.0) if sources else 0.0
        unique_files = len({s["metadata"]["source_file"] for s in sources})
        st.caption(
            f":bar_chart: 共 **{len(sources)}** 条溯源片段，"
            f"来自 **{unique_files}** 篇文献，"
            f"最高相关性得分 **{top_score:.4f}**"
        )
        st.divider()

        for i, src in enumerate(sources, 1):
            source_file = src["metadata"]["source_file"]
            page = src["metadata"]["page"]
            score = src.get("rerank_score", 0.0)
            chunk_id = src.get("chunk_id", "N/A")
            char_count = src["metadata"].get("char_count", len(src["content"]))
            content = src["content"]

            # ── 来源卡片头部 ──
            cols = st.columns([0.08, 0.92])
            with cols[0]:
                st.metric("Rank", f"#{i}", delta=None, label_visibility="collapsed")
            with cols[1]:
                st.markdown(
                    f'<div class="source-block">'
                    f'<p><strong>:pushpin: {source_file}</strong></p>'
                    f'<p style="color:#64748b;font-size:0.85rem;">'
                    f'第 <strong>{page}</strong> 页 · '
                    f'Reranker Score: <strong>{score:.4f}</strong> · '
                    f'Chunk ID: <code>{chunk_id}</code> · '
                    f'{char_count} 字符'
                    f'</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # ── 原文内容 ──
            with st.expander(
                f":scroll: 展开原文片段 #{i}",
                expanded=(i == 1),
            ):
                st.text_area(
                    f"原文_{chunk_id}",
                    value=content,
                    height=160,
                    key=f"source_main_{i}_{hash(chunk_id)}",
                    label_visibility="collapsed",
                )


def _render_history_sources(sources: List[Dict[str, Any]]):
    """在历史消息中渲染溯源面板。"""
    _render_source_expander(sources)


# ============================================================
# 主入口
# ============================================================
def main():
    _inject_css()

    # --- 标题 ---
    st.markdown(
        '<div class="main-title">:mortar_board: NLP学术文献智能检索与溯源系统</div>',
        unsafe_allow_html=True,
    )
    st.caption("双路混合检索 · 防幻觉大模型生成 · 全文精准溯源")

    # --- 初始化 Session State ---
    if "messages" not in st.session_state:
        st.session_state.messages: List[Dict[str, Any]] = []
    if "current_sources" not in st.session_state:
        st.session_state.current_sources: List[Dict[str, Any]] = []
    if "top_k" not in st.session_state:
        st.session_state.top_k = RETRIEVAL_TOP_K

    # --- 加载模型（单例化，只执行一次） ---
    with st.spinner(":hourglass_flowing_sand: 正在初始化系统组件，请稍候…"):
        retriever = load_retriever()
        generator = load_generator()
        hybrid_dispatcher = load_hybrid_dispatcher()

    # --- 侧边栏 ---
    new_top_k = render_sidebar(retriever, generator, hybrid_dispatcher, st.session_state.top_k)
    if new_top_k != st.session_state.top_k:
        st.session_state.top_k = new_top_k

    # ============================================================
    # 历史对话渲染
    # ============================================================
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                _render_history_sources(msg["sources"])

    # ============================================================
    # 用户输入
    # ============================================================
    if prompt := st.chat_input(":pencil2: 在此输入您想要检索的学术问题…"):
        # ---- ① 用户消息 ----
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # ---- ② 混合检索 ----
        with st.chat_message("assistant"):
            with st.spinner(":mag: 正在文献库中进行双路混合检索与重排…"):
                try:
                    chunks = retriever.search(
                        prompt,
                        top_k=st.session_state.top_k,
                        bm25_k=BM25_TOP_K,
                        vector_k=VECTOR_TOP_K,
                    )
                except Exception as exc:
                    st.error(f"检索失败: {exc}")
                    st.stop()

            st.session_state.current_sources = chunks

            if not chunks:
                st.warning(":warning: 未在文献库中检索到相关内容，请尝试换一种问法。")
                st.session_state.messages.append(
                    {"role": "assistant", "content": "未在文献库中检索到相关内容，请尝试换一种问法。"}
                )
                st.stop()

            st.caption(f":white_check_mark: 从 {len(chunks)} 条相关文献片段中综合生成答案")

            # ---- ③ LLM 流式生成 ----
            if generator is None and hybrid_dispatcher is None:
                st.warning(
                    ":warning: **大模型未配置**\n\n"
                    "请在项目根目录的 `.env` 文件中填入 `API_KEY`，然后重启 Streamlit。"
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": ":warning: 大模型未配置，无法生成回答。请检查 `.env` 文件。",
                        "sources": chunks,
                    }
                )
            else:
                # 优先使用端云混合调度器；降级到纯云端生成器
                if hybrid_dispatcher is not None:
                    from core.generation.hybrid_llm import HybridLLMDispatcher
                    # 预先判定路由，用于 UI 展示
                    route_target = (
                        "本地 vLLM"
                        if not HybridLLMDispatcher._is_complex(prompt)
                        else "云端大模型"
                    )
                    st.caption(
                        f":satellite: 推理路由: **{route_target}** "
                        f"(复杂度判定: {'复杂' if HybridLLMDispatcher._is_complex(prompt) else '简单'})"
                    )
                    with st.spinner(f":brain: {route_target}正在思考并生成防幻觉回答…"):
                        response_stream = hybrid_dispatcher.generate_stream(
                            prompt, chunks,
                            system_prompt=(
                                "你是一个严谨的学术科研助手。仅根据提供的文献内容回答。"
                                "每句话后必须标注 [来源: 文件名_第X页]。"
                            ),
                        )
                else:
                    with st.spinner(":brain: 云端大模型正在思考并生成防幻觉回答…"):
                        response_stream = generator.generate_stream(prompt, chunks)

                # st.write_stream 将生成器逐 token 输出到页面
                full_answer = st.write_stream(response_stream)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": full_answer,
                        "sources": chunks,
                    }
                )

            # ---- ④ 溯源面板 ----
            _render_source_expander(chunks)


if __name__ == "__main__":
    main()
