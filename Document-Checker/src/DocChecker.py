"""
纯文本标书检索系统 - 单文件完整实现
实现步骤：
1. 文档文本提取 → 2. 文本分块 → 3. 向量生成 → 4. 索引构建 → 5. 查询处理
"""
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
from typing import List, Dict  # 添加这行导入




# ----------------------
# 第一步：文档文本提取
# ----------------------
def extract_text_from_docx(docx_path: str) -> str:
    """从DOCX文件中提取纯文本"""
    print(f"正在提取文件: {os.path.basename(docx_path)}")
    # 提取段落文本和标题
    doc = Document(docx_path)
    # return "\n".join(para.text for para in doc.paragraphs if para.text.strip())
    return {
           'text': "\n".join(para.text for para in doc.paragraphs),
           'headings': [p.text for p in doc.paragraphs if p.style.name.startswith('Heading')]
       }

# ----------------------
# 第二步：文本分块处理
# ----------------------
def chunk_text(text: str, source: str) -> list:
    """将长文本分割为语义块"""
    # 专为软件标书优化的分块配置
    splitter = RecursiveCharacterTextSplitter(
        # 核心参数
        chunk_size=800,# 略大于平均段落长度
        chunk_overlap=0, # 不需要重叠（段落天然独立）
        
        # 分割符优先级（严格按段落分割）
        separators=["\n\n", "\n", ""], # 优先用空行分割
        
        # 质量控制
        keep_separator=True,  # 保留换行符便于定位
        is_separator_regex=False, # 不使用正则（提高速度）
        
        # 元数据标记
        add_start_index=True  # 记录原始位置
    )
    # all_texts每块包含的内容：source_file原始文件；content该块文件内容；paragraph_id段落id；headings段落标题
    chunks = splitter.split_text(text)
    return [{
        "content": chunk,
        "source": source,
        "paragraph_id": f"{source}#para_{i}",
    } for i, chunk in enumerate(chunks)]

# ----------------------
# 第三步：向量生成
# ----------------------
def generate_embeddings(chunks: list) -> np.ndarray:
    """为所有文本块生成嵌入向量（Ollama适配版）"""
    print("正在通过Ollama生成文本嵌入向量...")
    import requests
    import json
    
    texts = [c["content"] for c in chunks]
    embeddings = []
    
    # Ollama配置
    OLLAMA_HOST = "http://localhost:11434"
    MODEL_NAME = "nomic-embed-text"
    
    for text in texts:
        response = requests.post(
            f"{OLLAMA_HOST}/api/embeddings",
            json={
                "model": MODEL_NAME,
                "prompt": text,
                "options": {"embedding_only": True}
            }
        )
        if response.status_code == 200:
            emb = response.json()["embedding"]
            embeddings.append(emb)
        else:
            raise Exception(f"嵌入生成失败: {response.text}")
    
    # 关键调整：转换为numpy数组并手动标准化
    embeddings = np.array(embeddings, dtype='float32')
    # faiss.normalize_L2(embeddings)  # 必须添加的标准化步骤
    
    return embeddings

# ----------------------
# 第四步：索引构建
# ----------------------
def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """构建FAISS相似度搜索索引"""
    print("正在构建FAISS索引...")
    dim = embeddings.shape[1]  # 向量维度
    index = faiss.IndexFlatIP(dim)  # 使用内积计算相似度
    index.add(embeddings.astype('float32'))
    return index   
         
    
# ----------------------
# 第五步：查询处理
# ----------------------
def process_query(query: str, index: faiss.Index, chunks: List[Dict], top_k: int = 3) -> List[Dict]:
    """处理用户查询并返回结果"""
    try:
        response = requests.post(
            "http://localhost:11434/api/embeddings",
            json={
                "model": "nomic-embed-text",
                "prompt": query,
                "options": {"embedding_only": True}
            },
            timeout=30
        )
        
        query_embedding = np.array([response.json()["embedding"]], dtype='float32')
        faiss.normalize_L2(query_embedding)
        
        distances, indices = index.search(query_embedding, top_k)
        return [{
            "content": chunks[i]["content"],
            "source": chunks[i]["source"],
            "score": float(score)
        } for i, score in zip(indices[0], distances[0])]
    except Exception as e:
        print(f"查询处理失败: {e}")
        return []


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

    # === 第二步：分块处理 ===
    print("\n=== 文本分块阶段 ===")
    all_chunks = []
    for doc in all_texts:
        all_chunks.extend(chunk_text(doc["content"], doc["source_file"]))
    print(f"共生成 {len(all_chunks)} 个文本块")

    # === 第三步：向量生成 ===
    embeddings = generate_embeddings(all_chunks)

    # print(embeddings.shape) 
    # print(type(embeddings))

    # === 第四步：索引构建 ===
    index = build_faiss_index(embeddings)
    print(index)

    # === 第五步：交互查询 ===
    print("\n=== 检索系统就绪 ===")
    print("输入查询内容查找相关标书条款（输入q退出）")
    while True:
        query = input("\n查询内容: ").strip()
        if query.lower() == 'q':
            break
        
        results = process_query(query, index, all_chunks)
        
        print(f"\n找到 {len(results)} 条相关结果:")
        for i, res in enumerate(results, 1):
            print(f"{i}. 【相似度: {res['score']:.2f}】")
            print(f"   内容: {res['content'][:150]}...")
            print(f"   来源: {res['source']}\n")



if __name__ == "__main__":
    main()