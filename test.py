"""Bionic-Brain-Hermes 测试脚本"""
import sys
import os

# 添加src到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

def test_search():
    """测试搜索功能"""
    from knowledge_brain import search
    
    results = search("段永平投资", top_k=3)
    print(f"搜索测试: {len(results)}条结果")
    for r in results:
        print(f"  [{r['score']:.3f}] {r['text'][:50]}")
    return len(results) > 0

def test_bionic():
    """测试仿生功能"""
    from bionic_brain import BionicBrain
    
    brain = BionicBrain()
    brain.add_knowledge('test1', '测试知识1', '知识', 'P3')
    brain.add_knowledge('test2', '测试知识2', '知识', 'P3')
    brain.build_associations()
    
    print(f"仿生测试: {len(brain.graph.nodes)}节点, {sum(len(v) for v in brain.graph.edges.values())}边")
    return len(brain.graph.nodes) > 0

def test_dream():
    """测试梦境整合"""
    from bionic_brain import BionicBrain
    
    brain = BionicBrain()
    brain.add_knowledge('test1', '段永平投资原则', '投资', 'P0')
    brain.add_knowledge('test2', '止损策略', '投资', 'P1')
    brain.build_associations()
    
    results = brain.run_dream()
    print(f"梦境测试: {results['similar_edges']}条新边")
    return True

def test_predictive():
    """测试预测记忆"""
    from bionic_brain import BionicBrain
    
    brain = BionicBrain()
    brain.predictive_memory.record_query("段永平", [{'id': 'k1', 'score': 0.8}])
    
    predictions = brain.predict_next("段永平")
    print(f"预测测试: {predictions}")
    return True

if __name__ == '__main__':
    print("="*60)
    print("Bionic-Brain-Hermes 测试")
    print("="*60)
    
    tests = [
        ("搜索功能", test_search),
        ("仿生功能", test_bionic),
        ("梦境整合", test_dream),
        ("预测记忆", test_predictive),
    ]
    
    passed = 0
    for name, test_func in tests:
        try:
            if test_func():
                print(f"✅ {name}")
                passed += 1
            else:
                print(f"❌ {name}")
        except Exception as e:
            print(f"❌ {name}: {e}")
    
    print(f"\n{'='*60}")
    print(f"测试完成: {passed}/{len(tests)}通过")
    print("="*60)
