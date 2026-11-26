"""知识大脑最终版：仿生能力完全融合"""
import os
import sys
import time
import hashlib
from collections import OrderedDict

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

# 可配置路径：通过环境变量覆盖默认值
CORE_PATH = os.environ.get('BRAIN_CORE_PATH', os.path.join(os.path.dirname(__file__), '..', 'core'))
sys.path.insert(0, CORE_PATH)
from bionic_brain import (
    BionicBrain, spreading_activation, rrf_fuse,
    hebbian_update, LearningConfig, ActivationTrace, should_stop_spreading
)

# 配置
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
DB_PATH = os.environ.get('BRAIN_DB_PATH', os.path.join(CORE_PATH, 'knowledge_brain', 'chroma_db'))
COLLECTION = 'mem0_v1'

# 全局缓存
_model = None
_client = None
_collection = None
_bionic_brain = None
_embedding_cache = OrderedDict()
MAX_CACHE_SIZE = 1000

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer('shibing624/text2vec-base-chinese')
    return _model

def get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=DB_PATH)
        _collection = _client.get_or_create_collection(
            COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )
    return _collection

def get_bionic_brain():
    """获取仿生大脑（延迟初始化）"""
    global _bionic_brain
    if _bionic_brain is None:
        _bionic_brain = BionicBrain()
        # 从ChromaDB加载知识
        col = get_collection()
        results = col.get()
        for i, (doc, meta) in enumerate(zip(results['documents'], results['metadatas'])):
            node_id = results['ids'][i]
            category = meta.get('category', '知识') if meta else '知识'
            priority = meta.get('priority', 'P4') if meta else 'P4'
            _bionic_brain.add_knowledge(node_id, doc, category, priority)
        _bionic_brain.build_associations()
    return _bionic_brain

def get_cached_embedding(query):
    """语义缓存"""
    global _embedding_cache
    query_hash = hashlib.md5(query.encode()).hexdigest()
    if query_hash in _embedding_cache:
        return _embedding_cache[query_hash]
    model = get_model()
    embedding = model.encode(query).tolist()
    _embedding_cache[query_hash] = embedding
    if len(_embedding_cache) > MAX_CACHE_SIZE:
        _embedding_cache.popitem(last=False)
    return embedding

def search(query, top_k=5):
    """知识大脑搜索：仿生能力完全融合"""
    model = get_model()
    col = get_collection()
    brain = get_bionic_brain()
    
    # === 1. Embedding搜索（核心） ===
    query_embedding = get_cached_embedding(query)
    emb_results = col.query(
        query_embeddings=[query_embedding],
        n_results=top_k * 2
    )
    
    # === 2. 仿生大脑搜索（扩散激活 + 碰撞） ===
    bionic_results = brain.search(query, top_k=top_k * 2)
    bionic_map = {r['id']: r for r in bionic_results}
    
    # === 3. 融合两路结果 ===
    # 收集所有候选ID
    all_candidates = set()
    emb_scores = {}
    bio_scores = {}
    
    for i in range(len(emb_results['ids'][0])):
        nid = emb_results['ids'][0][i]
        dist = emb_results['distances'][0][i]
        emb_scores[nid] = 1.0 - dist / 2
        all_candidates.add(nid)
    
    for r in bionic_results:
        bio_scores[r['id']] = r['score']
        all_candidates.add(r['id'])
    
    # === 4. 综合评分 ===
    final_scores = {}
    for nid in all_candidates:
        emb_s = emb_scores.get(nid, 0)
        bio_s = bio_scores.get(nid, 0)
        # 加权融合：embedding 70% + 仿生 30%
        final_scores[nid] = emb_s * 0.7 + bio_s * 0.3 * 10  # 仿生分数放大10倍对齐
    
    # === 5. 排序返回 ===
    sorted_ids = sorted(final_scores.keys(), key=lambda x: -final_scores[x])[:top_k]
    
    output = []
    for nid in sorted_ids:
        meta = {}
        text = ''
        try:
            doc_result = col.get(ids=[nid])
            if doc_result and doc_result['documents']:
                text = doc_result['documents'][0]
                meta = doc_result['metadatas'][0] if doc_result['metadatas'] else {}
        except:
            pass
        
        # 从仿生大脑补充
        if nid in bionic_map:
            bio_r = bionic_map[nid]
            if not text:
                text = bio_r.get('content', '')
            if not meta:
                meta = {'category': bio_r.get('category', ''), 'priority': bio_r.get('priority', '')}
        
        output.append({
            'id': nid,
            'score': final_scores[nid],
            'text': text[:300] if text else '',
            'category': meta.get('category', ''),
            'priority': meta.get('priority', ''),
            'source': meta.get('source', ''),
            'related_to': meta.get('related_to', []),
        })
    
    # === 6. Hebbian强化（搜索后更新关联） ===
    for nid in sorted_ids[:3]:
        brain.reinforce(nid, query)
    
    return output

def add_knowledge(text, metadata=None):
    """添加知识"""
    col = get_collection()
    brain = get_bionic_brain()
    embedding = get_cached_embedding(text)
    import uuid
    doc_id = str(uuid.uuid4())
    meta = metadata or {}
    meta['user_id'] = 'xuening'
    col.add(ids=[doc_id], documents=[text], embeddings=[embedding], metadatas=[meta])
    category = meta.get('category', '知识')
    priority = meta.get('priority', 'P4')
    brain.add_knowledge(doc_id, text, category, priority)
    return doc_id

def auto_search(query, top_k=5):
    """自动搜索接口"""
    results = search(query, top_k=top_k)
    relevant = [r for r in results if r['score'] > 0.4]
    context_parts = []
    for r in relevant[:3]:
        context_parts.append(f"[{r['priority']}] {r['text'][:150]}")
    return {
        'query': query,
        'results': results,
        'relevant': relevant,
        'context': '\n'.join(context_parts),
        'has_relevant': len(relevant) > 0
    }
