"""梦境整合与预测记忆模块"""
import math
import hashlib
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple, Optional

import numpy as np

# ============================================================
# 1. 梦境整合 (Mnemosyne)
# ============================================================

@dataclass
class DreamConfig:
    """梦境整合配置"""
    similarity_threshold: float = 0.85  # 相似性阈值
    contradiction_keywords: List[str] = field(default_factory=lambda: [
        ('失败', '成功'), ('错误', '正确'), ('无效', '有效'),
        ('拒绝', '接受'), ('禁止', '允许'), ('危险', '安全'),
    ])
    concept_min_cluster: int = 3  # 概念涌现最小聚类
    concept_min_types: int = 2    # 概念涌现最小类型数
    skill_min_nodes: int = 3      # 技能涌现最小节点数
    skill_min_weight: float = 0.85  # 技能涌现最小权重

class DreamConsolidation:
    """梦境整合：发现隐藏关联、衰减记忆、巩固重要知识"""
    
    def __init__(self, config: DreamConfig = None):
        self.config = config or DreamConfig()
        self.dream_log = []  # 梦境日志
        self._model = None  # 延迟加载embedding模型
    
    def _get_model(self):
        """延迟加载embedding模型"""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer('shibing624/text2vec-base-chinese')
        return self._model
    
    def run_dream(self, graph) -> Dict:
        """执行梦境整合"""
        results = {
            'similar_edges': 0,
            'contradiction_edges': 0,
            'concepts_created': 0,
            'skills_created': 0,
        }
        
        # 1. 相似性检测 (SimilarToPhase)
        results['similar_edges'] = self._detect_similarities(graph)
        
        # 2. 矛盾检测 (ContradictsPhase)
        results['contradiction_edges'] = self._detect_contradictions(graph)
        
        # 3. 概念涌现 (ConceptPhase)
        results['concepts_created'] = self._emerge_concepts(graph)
        
        # 4. 技能涌现 (SkillEmbryoPhase)
        results['skills_created'] = self._emerge_skills(graph)
        
        # 5. 衰减弱关联
        self._decay_weak_edges(graph)
        
        # 记录梦境
        self.dream_log.append({
            'timestamp': time.time(),
            'results': results
        })
        
        return results
    
    def _detect_similarities(self, graph) -> int:
        """相似性检测：发现相似知识"""
        new_edges = 0
        node_ids = list(graph.nodes.keys())
        
        for i in range(len(node_ids)):
            for j in range(i + 1, len(node_ids)):
                id_i, id_j = node_ids[i], node_ids[j]
                
                # 检查是否已有边
                has_edge = any(to_id == id_j for to_id, _, _ in graph.edges.get(id_i, []))
                if has_edge:
                    continue
                
                # 计算相似度（基于内容）
                content_i = graph.nodes[id_i]['content']
                content_j = graph.nodes[id_j]['content']
                sim = self._compute_similarity(content_i, content_j)
                
                if sim > self.config.similarity_threshold:
                    graph.add_edge(id_i, id_j, 'similar_to', sim)
                    new_edges += 1
        
        return new_edges
    
    def _detect_contradictions(self, graph) -> int:
        """矛盾检测：发现矛盾知识"""
        new_edges = 0
        node_ids = list(graph.nodes.keys())
        
        for i in range(len(node_ids)):
            for j in range(i + 1, len(node_ids)):
                id_i, id_j = node_ids[i], node_ids[j]
                
                content_i = graph.nodes[id_i]['content']
                content_j = graph.nodes[id_j]['content']
                
                # 关键词快速匹配
                for neg, pos in self.config.contradiction_keywords:
                    if neg in content_i and pos in content_j:
                        graph.add_edge(id_i, id_j, 'contradicts', 0.8)
                        new_edges += 1
                        break
                    elif pos in content_i and neg in content_j:
                        graph.add_edge(id_i, id_j, 'contradicts', 0.8)
                        new_edges += 1
                        break
        
        return new_edges
    
    def _emerge_concepts(self, graph) -> int:
        """概念涌现：聚类发现新概念"""
        # 简化版：基于关键词聚类
        keyword_groups = defaultdict(list)
        for node_id, node in graph.nodes.items():
            for kw in graph.keyword_index:
                if kw in node['content']:
                    keyword_groups[kw].append(node_id)
        
        concepts_created = 0
        for kw, nodes in keyword_groups.items():
            if len(nodes) >= self.config.concept_min_cluster:
                # 创建概念节点
                concept_id = f'concept_{kw}'
                if concept_id not in graph.nodes:
                    graph.add_node(concept_id, f'概念: {kw}', '知识', 'P3')
                    for node_id in nodes:
                        graph.add_edge(concept_id, node_id, 'is_a', 0.7)
                    concepts_created += 1
        
        return concepts_created
    
    def _emerge_skills(self, graph) -> int:
        """技能涌现：从经验集群中提取技能"""
        # 简化版：找到高度关联的节点组
        skill_candidates = []
        
        for node_id in graph.nodes:
            # 获取强关联节点
            strong_neighbors = []
            for to_id, relation, strength in graph.edges.get(node_id, []):
                if strength > self.config.skill_min_weight:
                    strong_neighbors.append(to_id)
            
            if len(strong_neighbors) >= self.config.skill_min_nodes:
                skill_candidates.append((node_id, strong_neighbors))
        
        # 创建技能节点
        skills_created = 0
        for node_id, neighbors in skill_candidates[:5]:  # 限制数量
            skill_id = f'skill_{node_id}'
            if skill_id not in graph.nodes:
                skill_content = f'技能: 从{node_id}及相关知识涌现'
                graph.add_node(skill_id, skill_content, '知识', 'P2')
                graph.add_edge(skill_id, node_id, 'emerged_from', 0.9)
                skills_created += 1
        
        return skills_created
    
    def _decay_weak_edges(self, graph):
        """衰减弱关联"""
        decay_threshold = 0.2
        
        for from_id in list(graph.edges.keys()):
            edges = graph.edges[from_id]
            new_edges = []
            for to_id, relation, strength in edges:
                if strength > decay_threshold:
                    # 衰减
                    new_strength = strength * 0.95
                    if new_strength > decay_threshold:
                        new_edges.append((to_id, relation, new_strength))
            graph.edges[from_id] = new_edges
    
    def _compute_similarity(self, content1: str, content2: str) -> float:
        """计算内容相似度（使用embedding）"""
        model = self._get_model()
        emb1 = model.encode(content1[:200])
        emb2 = model.encode(content2[:200])
        similarity = float(emb1 @ emb2 / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))
        return max(0.0, similarity)

# ============================================================
# 2. 预测记忆 (Neural-Memory)
# ============================================================

@dataclass
class PredictionConfig:
    """预测记忆配置"""
    cache_size: int = 1000
    decay_rate: float = 0.7
    surprise_threshold: float = 2.0
    confidence_prior: float = 0.5

class PredictiveMemory:
    """预测记忆：预测用户可能的问题和答案"""
    
    def __init__(self, config: PredictionConfig = None):
        self.config = config or PredictionConfig()
        self.activation_cache = {}  # {query_hash: {result_id: level}}
        self.query_history = []  # 查询历史
        self.prediction_log = []  # 预测日志
    
    def record_query(self, query: str, results: List[Dict]):
        """记录查询结果"""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        
        # 更新激活缓存
        cache_entry = {}
        for r in results:
            cache_entry[r['id']] = r.get('score', 0.5)
        self.activation_cache[query_hash] = {
            'results': cache_entry,
            'timestamp': time.time(),
            'query': query
        }
        
        # 限制缓存大小
        if len(self.activation_cache) > self.config.cache_size:
            oldest = min(self.activation_cache.keys(), 
                        key=lambda k: self.activation_cache[k]['timestamp'])
            del self.activation_cache[oldest]
        
        # 记录查询历史（记录上一个查询的后续查询）
        if self.query_history:
            last = self.query_history[-1]
            if 'next_queries' not in last:
                last['next_queries'] = []
            last['next_queries'].append(query_hash)
        
        self.query_history.append({
            'query': query,
            'query_hash': query_hash,
            'results': [r['id'] for r in results[:3]],
            'timestamp': time.time()
        })
    
    def predict_next_query(self, current_query: str) -> List[str]:
        """预测下一个可能的查询"""
        # 基于查询历史预测
        predictions = []
        
        # 找到类似的查询
        for entry in self.query_history[-20:]:  # 最近20条
            similarity = self._compute_query_similarity(current_query, entry['query'])
            if similarity > 0.5:
                # 这个查询之后用户问了什么
                next_hashes = entry.get('next_queries', [])
                for h in next_hashes:
                    # 从activation_cache找回原始query
                    if h in self.activation_cache:
                        predictions.append(self.activation_cache[h]['query'])
        
        # 去重并返回
        return list(set(predictions))[:5]
    
    def predict_results(self, query: str) -> List[Dict]:
        """预测查询可能的结果"""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        
        # 检查缓存
        if query_hash in self.activation_cache:
            cache = self.activation_cache[query_hash]
            # 应用时间衰减
            age = time.time() - cache['timestamp']
            decay = math.pow(self.config.decay_rate, age / 3600)  # 每小时衰减
            
            predictions = []
            for result_id, level in cache['results'].items():
                predictions.append({
                    'id': result_id,
                    'predicted_score': level * decay,
                    'confidence': min(1.0, level * decay + 0.3)
                })
            
            return sorted(predictions, key=lambda x: -x['predicted_score'])[:5]
        
        return []
    
    def update_prediction(self, query: str, actual_results: List[Dict]):
        """更新预测（Hebbian强化）"""
        predictions = self.predict_results(query)
        
        # 比较预测和实际
        for pred in predictions:
            pred_id = pred['id']
            actual_scores = [r['score'] for r in actual_results if r['id'] == pred_id]
            
            if actual_scores:
                # 预测正确，强化
                actual_score = actual_scores[0]
                error = abs(pred['predicted_score'] - actual_score)
                
                if error < 0.2:
                    # 预测准确，强化缓存
                    query_hash = hashlib.md5(query.encode()).hexdigest()
                    if query_hash in self.activation_cache:
                        self.activation_cache[query_hash]['results'][pred_id] = min(
                            1.0,
                            self.activation_cache[query_hash]['results'].get(pred_id, 0.5) + 0.1
                        )
    
    def _compute_query_similarity(self, q1: str, q2: str) -> float:
        """计算查询相似度"""
        words1 = set(q1)
        words2 = set(q2)
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        return intersection / union if union > 0 else 0.0
