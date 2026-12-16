import os
import time

os.environ["EMBEDDINGS_FILE"] = "embeddings_merged.joblib"
os.environ["INDEX_FILE"] = "faiss_index_merged.bin"
os.environ["HF_HUB_OFFLINE"] = "1"

Q = "what is the difference between id and class"

t = time.time()
from hybrid_retrieval import hybrid_retrieve
import api
print(f"imports: {time.time() - t:.1f} s")

for i in (1, 2):
    t = time.time()
    df = hybrid_retrieve(Q, dense_k=20, sparse_k=20, fused_k=15, final_k=5)
    print(f"search run {i}: {time.time() - t:.1f} s")

for i in (1, 2):
    t = time.time()
    out = api.ask_llm(api.build_prompt(Q, df))
    print(f"language model run {i}: {time.time() - t:.1f} s")
print(out)