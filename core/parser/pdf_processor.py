
"""
模块一：文档深度解析与溯源切块
============================
使用 PyMuPDF (fitz) 对 PDF 文献进行逐页解析，并通过"固定大小滑动窗口法"
生成带元数据的溯源级文本切块（Chunk），最终输出为 JSON 文件。

所有操作仅在 CPU/内存中完成，不占用 GPU 显存。
"""

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF

# 确保从项目根目录运行时能找到 config 和 core 包
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.settings import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKS_JSON_PATH,
    RAW_DIR,
    SENTENCE_END_CHARS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

SENTENCE_LOOKAHEAD = min(CHUNK_SIZE // 2, 120)


def _sanitize_filename(filename: str) -> str:
    """将文件名转换为安全的标识符片段，用于 chunk_id。"""
    name = Path(filename).stem
    name = re.sub(r"[^\w\u4e00-\u9fff\-]", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_") or "unknown"


def _find_sentence_boundary(
    text: str,
    target_pos: int,
    lookahead: int = SENTENCE_LOOKAHEAD,
) -> int:
    """
    在 target_pos 附近寻找最近的完整句子边界（以 . 或 。结尾）。
    优先向后查找（防止句子被拦腰切断），若向后找不到则向前查找。
    """
    text_len = len(text)
    if target_pos >= text_len:
        return text_len

    if target_pos > 0 and text[target_pos - 1] in SENTENCE_END_CHARS:
        return target_pos

    look_forward = min(lookahead, text_len - target_pos)
    for i in range(target_pos, target_pos + look_forward):
        if text[i] in SENTENCE_END_CHARS:
            return i + 1

    look_back = min(lookahead, target_pos)
    for i in range(target_pos - 1, target_pos - look_back - 1, -1):
        if text[i] in SENTENCE_END_CHARS:
            return i + 1

    return target_pos


def _sliding_window_chunk(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """对单页文本执行固定大小滑动窗口切块，并尽量在句子边界处截断。"""
    chunks: List[str] = []
    cleaned = text.strip()
    if not cleaned:
        return chunks

    text_len = len(cleaned)
    if text_len <= chunk_size:
        chunks.append(cleaned)
        return chunks

    pos = 0
    while pos < text_len:
        ideal_end = min(pos + chunk_size, text_len)
        actual_end = _find_sentence_boundary(cleaned, ideal_end, SENTENCE_LOOKAHEAD)
        actual_end = min(actual_end, text_len)

        segment = cleaned[pos:actual_end].strip()
        if segment:
            chunks.append(segment)

        next_pos = actual_end - overlap
        if next_pos <= pos:
            pos = actual_end
        else:
            pos = next_pos

        if pos >= text_len:
            break

    return chunks


def _extract_page_text(page: fitz.Page) -> str:
    """从 PyMuPDF 的 Page 对象中提取纯文本。"""
    try:
        text = page.get_text("text")
        if text is None:
            return ""
        return text.strip()
    except Exception as e:
        logger.warning("    页面文本提取异常: %s", e)
        return ""


def _is_empty_or_scanned(text: str) -> bool:
    """判断文本是否为空或为扫描版 PDF（无可提取文本）。"""
    return len(text.strip()) < 10


def process_pdf(
    pdf_path: Path,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    处理单个 PDF 文件，返回所有 chunk 的字典列表。
    """
    file_name = pdf_path.name
    safe_name = _sanitize_filename(file_name)
    all_chunks: List[Dict[str, Any]] = []

    try:
        doc = fitz.open(str(pdf_path))
    except Exception as e:
        logger.warning("[跳过] 无法打开 PDF: %s — %s", file_name, e)
        return []

    if doc.is_closed or doc.page_count == 0:
        logger.warning("[跳过] 文件为空或无页面: %s", file_name)
        return []

    total_pages = doc.page_count
    file_chunk_counter = 0

    logger.info("  正在处理: %s (共 %d 页)", file_name, total_pages)

    for page_num in range(total_pages):
        try:
            page = doc.load_page(page_num)
        except Exception as e:
            logger.warning("    加载第 %d 页失败，跳过: %s", page_num + 1, e)
            continue

        text = _extract_page_text(page)

        if _is_empty_or_scanned(text):
            logger.debug("    第 %d 页: 无可提取文本（可能为扫描版），跳过", page_num + 1)
            continue

        text_chunks = _sliding_window_chunk(text, chunk_size, overlap)

        for chunk_idx, chunk_content in enumerate(text_chunks):
            chunk_id = f"{safe_name}_page_{page_num + 1}_chunk_{chunk_idx}"
            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "content": chunk_content,
                    "metadata": {
                        "source_file": file_name,
                        "page": page_num + 1,
                        "char_count": len(chunk_content),
                    },
                }
            )
            file_chunk_counter += 1

    doc.close()
    logger.info("  ✓ %s: 生成 %d 个 Chunk", file_name, file_chunk_counter)
    return all_chunks


def process_docs_folder(
    docs_dir: Optional[str] = None,
    output_path: Optional[str] = None,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    遍历 PDF 文件夹中的所有 PDF 文件，执行溯源切块，并将结果保存为 JSON。
    """
    if docs_dir is None:
        docs_dir = str(RAW_DIR)
    if output_path is None:
        output_path = str(CHUNKS_JSON_PATH)

    docs_path = Path(docs_dir)
    if not docs_path.is_dir():
        raise FileNotFoundError(f"输入文件夹不存在: {docs_dir}")

    pdf_files = sorted(docs_path.glob("*.pdf"))
    if not pdf_files:
        logger.warning("未在 %s 中找到任何 PDF 文件", docs_dir)
        return []

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("文档深度解析与溯源切块 - 开始")
    logger.info("输入目录: %s", docs_path.resolve())
    logger.info("PDF 文件数: %d", len(pdf_files))
    logger.info("Chunk 大小: %d 字 | 重叠: %d 字", chunk_size, overlap)
    logger.info("=" * 60)

    all_chunks: List[Dict[str, Any]] = []
    total_files = len(pdf_files)

    for file_idx, pdf_path in enumerate(pdf_files, start=1):
        logger.info("[%d/%d] %s", file_idx, total_files, pdf_path.name)
        try:
            file_chunks = process_pdf(pdf_path, chunk_size, overlap)
            all_chunks.extend(file_chunks)
        except Exception as e:
            logger.error("[错误] 处理文件 %s 时发生未预期异常: %s", pdf_path.name, e)
            continue

    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=2)
        logger.info("-" * 60)
        logger.info("输出文件: %s", os.path.abspath(output_path))
        logger.info("总计生成 %d 个 Chunk", len(all_chunks))
        logger.info("=" * 60)
    except Exception as e:
        logger.error("写入 JSON 文件失败: %s", e)
        raise

    return all_chunks


def main():
    """命令行入口。默认从 data/raw/ 读取 PDF，输出到 data/processed/。"""
    import argparse

    parser = argparse.ArgumentParser(
        description="文档深度解析与溯源切块 - 将 PDF 文献切分为带元数据的 Chunk",
    )
    parser.add_argument(
        "docs_dir",
        nargs="?",
        default=str(RAW_DIR),
        help="包含 PDF 文献的文件夹路径 (默认: data/raw/)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=str(CHUNKS_JSON_PATH),
        help="输出 JSON 文件路径 (默认: data/processed/docs_chunks.json)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE,
        help=f"Chunk 目标大小，字符数 (默认: {CHUNK_SIZE})",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=CHUNK_OVERLAP,
        help=f"相邻 Chunk 重叠字符数 (默认: {CHUNK_OVERLAP})",
    )

    args = parser.parse_args()

    try:
        process_docs_folder(
            docs_dir=args.docs_dir,
            output_path=args.output,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
        )
    except Exception as e:
        logger.error("执行失败: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
