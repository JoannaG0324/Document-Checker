import faiss
import numpy as np

# 创建一个简单的索引
dim = 64
index = faiss.IndexFlatL2(dim)  # 使用 L2 距离
vectors = np.random.rand(100, dim).astype('float32')
index.add(vectors)
print(f"索引中的向量数量: {index.ntotal}")  # 应输出 100