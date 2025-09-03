#!/Users/joeg/Desktop/App/Document-Checker/.venv/bin/python
# 导入所需的库
import os
import numpy as np
from docx import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import ollama
import requests
import json
from typing import List, Dict  

def extract_text_from_docx(docx_path: str) -> dict:
    """从DOCX文件中提取纯文本及标题结构（含等级）"""
    print(f"正在提取文件: {os.path.basename(docx_path)}")
    doc = Document(docx_path)
    
    # 提取所有段落文本
    full_text = "\n".join(para.text for para in doc.paragraphs)
    
    # 提取标题及其等级
    headings = []
    for para in doc.paragraphs:
        if para.style.name.startswith('Heading'):
            try:
                # 解析标题等级（假设样式名为 "Heading 1", "Heading 2" 等）
                level = int(para.style.name.split()[1])
                headings.append({
                    "text": para.text,
                    "level": level,
                    "style": para.style.name  # 可选：保留样式名
                })
            except (IndexError, ValueError):
                # 处理非标准标题样式（如自定义标题）
                headings.append({
                    "text": para.text,
                    "level": -1,  # 未知等级标记
                    "style": para.style.name
                })
    
    return {
        "text": full_text,
        "headings": headings  # 返回标题列表（含等级）
    }

# ----------------------
# 第二步：文本分块处理
# ----------------------
def chunk_text(text: str, source: str, headings: list) -> list:
    """将长文本分割为语义块"""
    # 专为软件标书优化的分块配置
    splitter = RecursiveCharacterTextSplitter(
        # 核心参数
        chunk_size=800,# 略大于平均段落长度
        chunk_overlap=0, # 不需要重叠（段落天然独立）
        
        # 分割符优先级（严格按段落分割）
        separators=["\n\n"], # 优先用空行分割
        
        # 质量控制
        keep_separator=True,  # 保留换行符便于定位
        is_separator_regex=False, # 不使用正则（提高速度）
        
        # 元数据标记
        add_start_index=True  # 记录原始位置
    )
    # all_texts每块包含的内容：source_file原始文件；content该块文件内容；paragraph_id段落id；headings段落标题
    chunks = splitter.split_text(text)

    with open('chunks-v1.txt', 'a') as f:
        for chunk in chunks:
            f.write(f"\n\n=== 块ID:  ===\n")
            f.write(chunk)
    return [{
        "content": chunk,
        "source": source,
        "paragraph_id": f"{source}#para_{i}",
    } for i, chunk in enumerate(chunks)]


# ----------------------
# 主流程函数
# ----------------------
def main():
    # 配置参数
    DOCX_DIR = "./docs"  # 标书文档存放目录
    os.makedirs(DOCX_DIR, exist_ok=True)

    # === 第一步：提取文本 ===
    print("\n=== 文本提取阶段 ===")
    all_texts = []
    for filename in os.listdir(DOCX_DIR):
        if filename.endswith('.docx'):
            text = extract_text_from_docx(os.path.join(DOCX_DIR, filename))
            all_texts.append({
                "source_file": filename,
                "content": text['text'],
                "headings": text['headings']
            })
    
    # === 第二步：文本分块 ===
    print("\n=== 文本分块阶段 ===")
    all_chunks = []
    for item in all_texts:
        chunks = chunk_text(item['content'], item['source_file'], item['headings'])
        all_chunks.extend(chunks)

    

if __name__ == "__main__":
    main()