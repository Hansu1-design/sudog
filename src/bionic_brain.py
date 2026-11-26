"""仿生大脑模块：融合Mnemosyne+Neural-Memory设计"""
import math
import time
import heapq
import os
import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Set
import numpy as np

# 可配置路径：通过环境变量覆盖默认值
CORE_PATH = os.environ.get('BRAIN_CORE_PATH', os.path.join(os.path.dirname(__file__), '..', 'core'))
sys.path.insert(0, CORE_PATH)

from dream_predictive import DreamConsolidation, PredictiveMemory

# ============================================================
# 1. 扩散激活算法 (Neural-Memory)
# ============================================================

@dataclass
class ActivationTrace:
    """激活追踪：用于递减回报检测"""
    new_items_per_hop: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    activation_gain_per_hop: dict[int, float] = field(default_factory=lambda: defaultdict(float))
    max_hop_used: int = 0
    stopped_early: bool = False
    stop_reason: str = ""

def should_stop_spreading(
    trace: ActivationTrace,
    current_hop: int,
    threshold: float = 0.15,
    min_new_items: int = 2,
    grace_hops: int = 1,
) -> Tuple[bool, str]:
    """递减回报门控：当激活增益低于阈值时停止"""
    if current_hop <= grace_hops:
        return False, ""
    
    prev_hop = current_hop - 1
    if prev_hop not in trace.activation_gain_per_hop:
        return False, ""
    
    prev_gain = trace.activation_gain_per_hop[prev_hop]
    curr_gain = trace.activation_gain_per_hop.get(current_hop, 0)
    
    if prev_gain <= 0:
        return True, "previous hop had zero gain"
    
    gain_ratio = curr_gain / prev_gain
    
    if trace.new_items_per_hop.get(current_hop, 0) < min_new_items:
        return True, f"hop added only {trace.new_items_per_hop.get(current_hop, 0)} items (min: {min_new_items})"
    
    if gain_ratio < threshold:
        return True, f"gain ratio {gain_ratio:.3f} < threshold {threshold}"
    
    return False, ""

def spreading_activation(
    graph: Dict[str, Set[str]],
    seeds: List[str],
    activation_levels: Dict[str, float],
    max_hops: int = 3,
    decay_factor: float = 0.5,
    min_activation: float = 0.1,
) -> Dict[str, float]:
    """扩散激活：从种子节点激活相关知识
    
    Args:
        graph: 邻接表 {node: {neighbors}}
        seeds: 初始激活节点
        activation_levels: 初始激活水平 {node: level}
        max_hops: 最大跳数
        decay_factor: 每跳衰减系数
        min_activation: 最小激活阈值
    
    Returns:
        激活水平 {node: level}
    """
    activated = dict(activation_levels)
    queue = [(-level, node) for node, level in activation_levels.items()]
    heapq.heapify(queue)
    
    trace = ActivationTrace()
    hop = 0
    
    while queue and hop < max_hops:
        hop += 1
        hop_items = []
        
        # 处理当前队列
        while queue:
            neg_level, node = heapq.heappop(queue)
            level = -neg_level
            
            if level < min_activation:
                continue
            
            # 激活邻居
            for neighbor in graph.get(node, set()):
                if neighbor not in activated:
                    new_level = level * decay_factor
                    if new_level >= min_activation:
                        activated[neighbor] = new_level
                        heapq.heappush(queue, (-new_level, neighbor))
                        hop_items.append(neighbor)
                        trace.new_items_per_hop[hop] = trace.new_items_per_hop.get(hop, 0) + 1
                        trace.activation_gain_per_hop[hop] = trace.activation_gain_per_hop.get(hop, 0) + new_level
        
        # 递减回报检测
        should_stop, reason = should_stop_spreading(trace, hop)
        if should_stop:
            trace.stopped_early = True
            trace.stop_reason = reason
            break
    
    return activated

# ============================================================
# 2. RRF融合算法 (Neural-Memory)
# ============================================================

DEFAULT_RRF_K = 60
DEFAULT_WEIGHTS = {
    "embedding": 1.0,
    "keyword": 0.7,
    "graph": 0.5,
    "category": 0.8,
}

def rrf_fuse(
    ranked_lists: List[List[Tuple[str, float]]],
    k: int = DEFAULT_RRF_K,
    weights: Dict[str, float] = None,
) -> Dict[str, float]:
    """RRF融合：多路检索结果融合
    
    Args:
        ranked_lists: [(item_id, score), ...] 的排序列表
        k: RRF常数（标准值60）
        weights: 每种检索方式的权重
    
    Returns:
        融合分数 {item_id: score}
    """
    if not ranked_lists:
        return {}
    
    w = weights or DEFAULT_WEIGHTS
    fused = {}
    
    for i, ranked_list in enumerate(ranked_lists):
        retriever = ["embedding", "keyword", "graph", "category"][i] if i < 4 else "other"
        weight = w.get(retriever, 1.0)
        
        for rank, (item_id, _) in enumerate(ranked_list, 1):
            contribution = weight / (k + rank)
            fused[item_id] = fused.get(item_id, 0.0) + contribution
    
    return fused

# ============================================================
# 3. Hebbian学习规则 (Neural-Memory)
# ============================================================

@dataclass
class LearningConfig:
    """Hebbian学习配置"""
    learning_rate: float = 0.05
    weight_max: float = 1.0
    novelty_boost_max: float = 3.0
    novelty_decay_rate: float = 0.06

def hebbian_update(
    current_weight: float,
    pre_activation: float,
    post_activation: float,
    reinforced_count: int,
    config: LearningConfig = None,
) -> Tuple[float, float, bool]:
    """Hebbian学习：关联强度动态调整
    
    公式: Δw = η_eff * pre * post * (w_max - w)
    η_eff = η * (1 + novelty_boost * e^(-novelty_decay * freq))
    
    Returns:
        (new_weight, delta, saturated)
    """
    if config is None:
        config = LearningConfig()
    
    if pre_activation <= 0 or post_activation <= 0:
        return current_weight, 0.0, False
    
    # 新奇加速
    novelty_factor = 1.0 + config.novelty_boost_max * math.exp(-config.novelty_decay_rate * reinforced_count)
    effective_rate = config.learning_rate * novelty_factor
    
    # 饱和项
    headroom = config.weight_max - current_weight
    saturated = headroom < 0.05
    
    # Hebbian增量
    delta = effective_rate * pre_activation * post_activation * headroom
    new_weight = max(0.0, min(config.weight_max, current_weight + delta))
    
    return new_weight, delta, saturated

# ============================================================
# 4. 知识图谱 (Mnemosyne)
# ============================================================

class KnowledgeGraph:
    """知识图谱：节点+边+关联"""
    
    def __init__(self):
        self.nodes = {}  # {id: {content, category, priority, activation}}
        self.edges = defaultdict(list)  # {node_id: [(neighbor_id, relation, strength)]}
        self.keyword_index = defaultdict(set)  # {keyword: {node_ids}}
    
    def add_node(self, node_id: str, content: str, category: str, priority: str):
        """添加节点"""
        self.nodes[node_id] = {
            'content': content,
            'category': category,
            'priority': priority,
            'activation': 0.0,
        }
        
        # 索引关键词
        keywords = self._extract_keywords(content)
        for kw in keywords:
            self.keyword_index[kw].add(node_id)
    
    def add_edge(self, from_id: str, to_id: str, relation: str, strength: float = 1.0):
        """添加边"""
        self.edges[from_id].append((to_id, relation, strength))
        self.edges[to_id].append((from_id, relation, strength))
    
    def _extract_keywords(self, content: str) -> Set[str]:
        """提取关键词"""
        keywords = set()
        important_words = [
            '投资', '策略', '选股', '回测', '止盈', '止损', '量化',
            'FPGA', 'TDC', '电路', '硬件', 'Python', '代码',
            '段永平', '巴菲特', '芒格', '西蒙斯',
        ]
        for word in important_words:
            if word in content:
                keywords.add(word)
        return keywords
    
    def get_neighbors(self, node_id: str, max_hops: int = 2) -> List[Tuple[str, float]]:
        """获取邻居节点（考虑跳数衰减）"""
        visited = set()
        result = []
        queue = [(node_id, 1.0, 0)]
        
        while queue:
            current, strength, hop = queue.pop(0)
            if current in visited or hop > max_hops:
                continue
            visited.add(current)
            
            if current != node_id:
                result.append((current, strength))
            
            for neighbor, _, edge_strength in self.edges.get(current, []):
                if neighbor not in visited:
                    new_strength = strength * edge_strength * 0.5  # 衰减
                    if new_strength > 0.1:
                        queue.append((neighbor, new_strength, hop + 1))
        
        return sorted(result, key=lambda x: -x[1])
    
    def infer_transitive(self, node_a: str, node_c: str) -> float:
        """D3: 间接推理 - A→B→C的传递性关系推断"""
        # 查找A的邻居
        neighbors_a = self.get_neighbors(node_a, max_hops=2)
        
        # 检查A→B→C的路径
        for node_b, strength_ab in neighbors_a:
            if node_b == node_c:
                return strength_ab  # 直接关联
            
            # 检查B→C
            neighbors_b = self.get_neighbors(node_b, max_hops=1)
            for node_c2, strength_bc in neighbors_b:
                if node_c2 == node_c:
                    # 传递性：A→B→C = strength_ab * strength_bc
                    return strength_ab * strength_bc * 0.5  # 衰减
        
        return 0.0

# ============================================================
# 5. 仿生大脑主类
# ============================================================

class BionicBrain:
    """仿生大脑：融合Mnemosyne+Neural-Memory"""
    
    def __init__(self):
        self.graph = KnowledgeGraph()
        self.search_history = []
        self.edge_timestamps = {}
        self.dream_consolidation = DreamConsolidation()  # 梦境整合
        self.predictive_memory = PredictiveMemory()  # 预测记忆
        self._embedding_cache = {}  # {content_hash: embedding}
        self._model = None  # 延迟加载
    
    def _get_model(self):
        """延迟加载embedding模型"""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer('shibing624/text2vec-base-chinese')
        return self._model
    
    def _get_embedding(self, text: str):
        """获取embedding（带缓存）"""
        # ponytail: simple dict cache, LRU if memory matters
        text_hash = hashlib.md5(text[:200].encode()).hexdigest()
        if text_hash not in self._embedding_cache:
            model = self._get_model()
            self._embedding_cache[text_hash] = model.encode(text[:200])
        return self._embedding_cache[text_hash]
    
    def add_knowledge(self, node_id: str, content: str, category: str, priority: str):
        """添加知识到大脑"""
        self.graph.add_node(node_id, content, category, priority)
    
    def build_associations(self):
        """构建关联网络"""
        # 基于关键词构建边
        for kw, node_ids in self.graph.keyword_index.items():
            node_list = list(node_ids)
            for i in range(len(node_list)):
                for j in range(i + 1, min(i + 5, len(node_list))):  # 限制关联数量
                    self.graph.add_edge(node_list[i], node_list[j], "co_occurs", 0.5)
        
        # 基于分类构建边
        category_groups = defaultdict(list)
        for node_id, node in self.graph.nodes.items():
            category_groups[node['category']].append(node_id)
        
        for cat, nodes in category_groups.items():
            for i in range(len(nodes)):
                for j in range(i + 1, min(i + 10, len(nodes))):  # 同分类最多10个关联
                    self.graph.add_edge(nodes[i], nodes[j], "same_category", 0.3)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """仿生搜索：扩散激活 + RRF融合 + 动态关联 + 碰撞"""
        # 延迟加载模型
        model = self._get_model()
        
        # 1. 关键词匹配
        keyword_results = []
        for kw in self.graph.keyword_index:
            if kw in query:
                for node_id in self.graph.keyword_index[kw]:
                    keyword_results.append((node_id, 1.0))
        
        # 2. Embedding相似度（使用缓存避免重复编码）
        query_emb = model.encode(query)
        embedding_results = []
        for node_id, node in self.graph.nodes.items():
            content_emb = self._get_embedding(node['content'])
            similarity = float(query_emb @ content_emb / (np.linalg.norm(query_emb) * np.linalg.norm(content_emb)))
            if similarity > 0.3:
                embedding_results.append((node_id, similarity))
        
        # 3. 图扩展（扩散激活）
        seeds = [nid for nid, _ in keyword_results[:3]]
        if seeds:
            activation = spreading_activation(
                self.graph.edges,
                seeds,
                {nid: 1.0 for nid in seeds},
                max_hops=2,
                decay_factor=0.5,
            )
            graph_results = [(nid, level) for nid, level in activation.items()]
        else:
            graph_results = []
        
        # 4. RRF融合
        fused = rrf_fuse([
            sorted(keyword_results, key=lambda x: -x[1]),
            sorted(embedding_results, key=lambda x: -x[1]),
            sorted(graph_results, key=lambda x: -x[1]),
        ])
        
        # 5. 排序获取top结果
        sorted_results = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
        
        # 6. D1: 动态关联生成
        top_ids = [nid for nid, _ in sorted_results]
        for i in range(len(top_ids)):
            for j in range(i + 1, len(top_ids)):
                id_i, id_j = top_ids[i], top_ids[j]
                # 检查是否已有边
                has_edge = any(to_id == id_j for to_id, _, _ in self.graph.edges.get(id_i, []))
                if not has_edge:
                    # 计算相似度（使用缓存）
                    emb_i = self._get_embedding(self.graph.nodes[id_i]['content'])
                    emb_j = self._get_embedding(self.graph.nodes[id_j]['content'])
                    sim = float(emb_i @ emb_j / (np.linalg.norm(emb_i) * np.linalg.norm(emb_j)))
                    
                    # 相似度>0.6则创建动态边
                    if sim > 0.6:
                        self.graph.add_edge(id_i, id_j, 'dynamic', sim * 0.5)
                        self.edge_timestamps[(id_i, id_j)] = time.time()
        
        # 7. D2: 语义碰撞引擎
        for i in range(len(top_ids)):
            for j in range(i + 1, len(top_ids)):
                id_i, id_j = top_ids[i], top_ids[j]
                emb_i = self._get_embedding(self.graph.nodes[id_i]['content'])
                emb_j = self._get_embedding(self.graph.nodes[id_j]['content'])
                sim = float(emb_i @ emb_j / (np.linalg.norm(emb_i) * np.linalg.norm(emb_j)))
                
                # 碰撞：相似度>0.5且无直接边
                has_edge = any(to_id == id_j for to_id, _, _ in self.graph.edges.get(id_i, []))
                if sim > 0.5 and not has_edge:
                    self.graph.add_edge(id_i, id_j, 'collision', sim * 0.3)
                    self.edge_timestamps[(id_i, id_j)] = time.time()
        
        # 8. Hebbian强化
        for nid, _ in sorted_results:
            self.reinforce(nid, query)
        
        # 9. 返回结果
        output = []
        for nid, score in sorted_results:
            if nid in self.graph.nodes:
                node = self.graph.nodes[nid]
                output.append({
                    'id': nid,
                    'score': score,
                    'content': node['content'][:200],
                    'category': node['category'],
                    'priority': node['priority'],
                    'activation': node.get('activation', 0),
                })
        
        return output
    
    def _compute_similarity(self, query: str, content: str) -> float:
        """计算相似度（使用embedding模型）"""
        # 延迟加载模型
        model = self._get_model()
        
        # 计算embedding相似度（使用缓存）
        query_emb = model.encode(query)
        content_emb = self._get_embedding(content)
        
        # 余弦相似度
        similarity = float(query_emb @ content_emb / (np.linalg.norm(query_emb) * np.linalg.norm(content_emb)))
        return max(0.0, similarity)
    
    def reinforce(self, node_id: str, query: str):
        """Hebbian强化：搜索后强化关联"""
        if node_id in self.graph.nodes:
            self.graph.nodes[node_id]['activation'] = min(
                1.0,
                self.graph.nodes[node_id]['activation'] + 0.1
            )
            # 预测记忆：记录查询
            self.predictive_memory.record_query(query, [{'id': node_id, 'score': 0.5}])
    
    def run_dream(self) -> Dict:
        """梦境整合：发现隐藏关联、衰减记忆"""
        return self.dream_consolidation.run_dream(self.graph)
    
    def predict_next(self, query: str) -> List[str]:
        """预测下一个可能的查询"""
        return self.predictive_memory.predict_next_query(query)
    
    def predict_results(self, query: str) -> List[Dict]:
        """预测查询可能的结果"""
        return self.predictive_memory.predict_results(query)
    
    def apply_time_decay(self, decay_rate: float = 0.01):
        """D5: 时间衰减机制 - 遗忘曲线"""
        import time
        now = time.time()
        
        # 衰减节点激活水平
        for node_id, node in self.graph.nodes.items():
            last_used = node.get('last_used', now)
            days_since = (now - last_used) / 86400
            decay = math.exp(-decay_rate * days_since)
            node['activation'] *= decay
        
        # 衰减边权重
        for from_id in list(self.graph.edges.keys()):
            edges = self.graph.edges[from_id]
            new_edges = []
            for to_id, relation, strength in edges:
                edge_key = (from_id, to_id)
                if edge_key in self.edge_timestamps:
                    days_since = (now - self.edge_timestamps[edge_key]) / 86400
                    decay = math.exp(-decay_rate * days_since)
                    new_strength = strength * decay
                    if new_strength > 0.1:  # 保留阈值
                        new_edges.append((to_id, relation, new_strength))
                else:
                    new_edges.append((to_id, relation, strength))
            self.graph.edges[from_id] = new_edges
    
    def reinforce_edge(self, from_id: str, to_id: str, strength_delta: float = 0.1):
        """D4: 边缘权重学习 - Hebbian强化"""
        import time
        
        # 查找并强化边
        if from_id in self.graph.edges:
            for i, (to_id_old, relation, strength) in enumerate(self.graph.edges[from_id]):
                if to_id_old == to_id:
                    # Hebbian更新
                    new_weight, _, _ = hebbian_update(
                        strength, 1.0, 1.0, 0,
                        LearningConfig(learning_rate=strength_delta)
                    )
                    self.graph.edges[from_id][i] = (to_id, relation, new_weight)
                    self.edge_timestamps[(from_id, to_id)] = time.time()
                    break
