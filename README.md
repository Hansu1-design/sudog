# Bionic-Brain-Hermes

🧠 Hermes Agent的仿生知识大脑插件 — 让AI拥有类人记忆和推理能力

## ✨ 核心特性

| 特性 | 说明 |
|------|------|
| 🧠 仿生架构 | 扩散激活 + Hebbian学习 + RRF融合 |
| 💤 梦境整合 | 自动发现隐藏关联、衰减旧记忆 |
| 🔮 预测记忆 | 预测用户可能的问题 |
| 🔗 动态关联 | 运行时创建知识边 |
| 💥 碰撞发现 | 自动发现不相关知识的新联系 |
| ⏰ 时间衰减 | 遗忘曲线，旧知识权重自然下降 |
| 🔄 自动进化 | 每周从知识库提取+更新 |
| 🌐 多语言 | 支持中文/英文/日文 |

## 🚀 快速开始

### 安装

```bash
# 克隆仓库
git clone https://github.com/your-username/Bionic-Brain-Hermes.git
cd Bionic-Brain-Hermes

# 安装依赖
pip install -r requirements.txt
```

### 配置

所有路径通过环境变量配置，无需修改代码：

```bash
# 可选：自定义路径（默认值适用于标准安装）
export BRAIN_CORE_PATH=/path/to/core    # 核心模块路径
export BRAIN_DB_PATH=/path/to/chroma_db # ChromaDB存储路径
export BRAIN_KB_PATH=/path/to/kb        # 知识库路径
export BRAIN_SYNC_STATE=/path/to/state  # 同步状态文件路径
```

1. 在 `config.yaml` 中添加 `knowledge-brain` 到 preload 列表
2. 重启 Hermes

### 使用

```python
from knowledge_brain import search, auto_search

# 搜索知识
results = search("段永平投资", top_k=5)

# 自动搜索（推荐）
result = auto_search("用户的问题")
```

## 📁 项目结构

```
Bionic-Brain-Hermes/
├── src/
│   ├── knowledge_brain.py      # 主搜索接口
│   ├── bionic_brain.py         # 仿生组件库
│   ├── dream_predictive.py     # 梦境整合+预测记忆
│   └── knowledge_pipeline.py   # 知识流水线
├── docs/
│   └── ARCHITECTURE.md         # 架构文档
├── README.md
└── requirements.txt
```

## 🧬 仿生架构

```
用户提问
    ↓
知识大脑（BionicBrain）
    ├── 知识图谱（2350节点/78996边）
    ├── Embedding搜索（768维）
    ├── 扩散激活（相关知识扩展）
    ├── Hebbian学习（关联强化）
    ├── 梦境整合（发现隐藏关联）
    ├── 预测记忆（预测下一个问题）
    └── 自动调用（对话中自动触发）
```

## 📊 性能指标

| 指标 | 数值 |
|------|------|
| 知识量 | 2350条 |
| 仿生节点 | 2350个 |
| 仿生边 | 78996条 |
| 搜索质量 | 90%+ |
| 响应时间 | <100ms |

## 🔧 高级功能

### 梦境整合
```python
brain = get_bionic_brain()
dream_results = brain.run_dream()
# 自动发现相似知识、矛盾知识、概念涌现
```

### 预测记忆
```python
# 预测下一个查询
predictions = brain.predict_next("段永平")

# 预测可能的结果
pred_results = brain.predict_results("段永平投资")
```

### 知识流水线
```python
from knowledge_pipeline import weekly_sync, save_to_knowledge_base

# 手动归结
save_to_knowledge_base(content, "标题", "分类")

# 每周自动同步（已设置cron）
weekly_sync()
```

## 📝 更新日志

### v1.1.0 (2026-09-09)
- 🔧 移除硬编码路径，改用环境变量配置
- ⚡ 搜索增加embedding缓存，避免重复编码
- 🧠 梦境整合改用embedding计算相似度（替代字符重叠）
- 🔮 修复预测记忆死代码（现在正确记录查询链）
- 🐛 修复knowledge_pipeline缺少json导入

### v1.0.0 (2026-09-09)
- ✅ 仿生架构（扩散激活+Hebbian+RRF）
- ✅ 梦境整合（Mnemosyne设计）
- ✅ 预测记忆（Neural-Memory设计）
- ✅ 知识流水线（每周自动同步）
- ✅ 多语言支持

## 📄 License

MIT License

## 🙏 致谢

- [Mnemosyne-AI-Memory](https://github.com/nianpangzhi233/Mnemosyne-AI-Memory) - 梦境整合设计
- [Neural-Memory](https://github.com/nhadaututtheky/neural-memory) - 预测记忆设计
- [Hermes Agent](https://github.com/NousResearch/hermes-agent) - AI代理框架
