"""知识流水线：每周自动从知识库提取知识点到知识大脑"""
import os
import sys
import json
import hashlib
from pathlib import Path
from datetime import datetime

# 可配置路径：通过环境变量覆盖默认值
CORE_PATH = os.environ.get('BRAIN_CORE_PATH', os.path.join(os.path.dirname(__file__), '..', 'core'))
sys.path.insert(0, CORE_PATH)
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from knowledge_brain import add_knowledge, get_bionic_brain

# 配置
KB_PATH = Path(os.environ.get('BRAIN_KB_PATH', 'G:/Claudek/知识库/supervisor_kb'))
SYNC_STATE_FILE = os.environ.get('BRAIN_SYNC_STATE', os.path.join(CORE_PATH, 'knowledge_brain', 'weekly_sync_state.json'))

def load_sync_state():
    """加载同步状态"""
    if os.path.exists(SYNC_STATE_FILE):
        with open(SYNC_STATE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {'last_sync': None, 'processed_files': []}

def save_sync_state(state):
    """保存同步状态"""
    with open(SYNC_STATE_FILE, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

def extract_knowledge_from_file(filepath):
    """从文件中提取知识"""
    try:
        content = filepath.read_text(encoding='utf-8')
    except:
        return None
    
    # 跳过太短的
    if len(content) < 200:
        return None
    
    # 跳过frontmatter
    if content.startswith('---'):
        parts = content.split('---', 2)
        if len(parts) >= 3:
            content = parts[2].strip()
    
    # 跳过测试/临时文件
    skip_keywords = ['test_', 'debug', '临时', 'tmp']
    if any(k in filepath.name.lower() for k in skip_keywords):
        return None
    
    return content

def get_priority(content):
    """推断优先级"""
    if '先生' in content[:500] or '先生确认' in content:
        return 'P0'
    elif any(k in content for k in ['v32', 'F3', 'CAGR', '止盈', '止损', 'LLM因果']):
        return 'P1'
    elif any(k in content for k in ['知识大脑', '回测引擎', '新闻数据', '宏观数据']):
        return 'P2'
    elif any(k in content for k in ['段永平', '冯柳', '巴菲特', '但斌', '游资']):
        return 'P3'
    else:
        return 'P4'

def get_category(content):
    """推断分类"""
    if any(k in content for k in ['投资', '策略', '选股', '仓位', '回测']):
        return '投资'
    elif any(k in content for k in ['FPGA', 'TDC', '硬件', '电路']):
        return '硬件'
    elif any(k in content for k in ['Python', '代码', '脚本']):
        return 'code'
    else:
        return '知识'

def weekly_sync():
    """每周同步：从知识库提取知识点到知识大脑"""
    print('='*60)
    print(f'知识流水线周同步 - {datetime.now().strftime("%Y-%m-%d %H:%M")}')
    print('='*60)
    
    state = load_sync_state()
    last_sync = state.get('last_sync')
    processed_files = set(state.get('processed_files', []))
    
    # 扫描知识库
    all_files = list(KB_PATH.rglob('*.md')) + list(KB_PATH.rglob('*.py'))
    print(f'\\n知识库文件: {len(all_files)}个')
    
    # 筛选新文件
    new_files = []
    for f in all_files:
        if str(f) not in processed_files:
            new_files.append(f)
    
    print(f'新文件: {len(new_files)}个')
    
    # 提取知识
    added = 0
    for f in new_files:
        content = extract_knowledge_from_file(f)
        if content:
            priority = get_priority(content)
            category = get_category(content)
            
            metadata = {
                'category': category,
                'priority': priority,
                'source': str(f),
                'related_to': ['知识库'],
                'added_by': 'weekly_sync',
                'added_date': datetime.now().isoformat()
            }
            
            try:
                add_knowledge(content, metadata)
                added += 1
                processed_files.add(str(f))
            except Exception as e:
                print(f'  添加失败: {f.name} - {e}')
    
    print(f'\\n新增知识: {added}条')
    
    # 更新仿生大脑关联
    if added > 0:
        print('\\n更新仿生大脑关联...')
        brain = get_bionic_brain()
        brain.build_associations()
        print(f'  关联数: {sum(len(v) for v in brain.graph.edges.values())}')
    
    # 保存同步状态
    state['last_sync'] = datetime.now().isoformat()
    state['processed_files'] = list(processed_files)
    save_sync_state(state)
    
    print(f'\\n✅ 周同步完成!')
    return added

# 手动触发归结
def save_to_knowledge_base(content, title, category='知识'):
    """手动归结：将重要内容保存到知识库"""
    # 生成文件名
    safe_title = title.replace('/', '-').replace('\\', '-')[:50]
    filename = f'{datetime.now().strftime("%Y-%m-%d")}_{safe_title}.md'
    
    # 保存到知识库
    output_path = KB_PATH / '重要产出' / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f'# {title}\n\n')
        f.write(f'> 归结时间: {datetime.now().strftime("%Y-%m-%d %H:%M")}\n\n')
        f.write(content)
    
    print(f'已保存: {output_path}')
    return output_path

if __name__ == '__main__':
    weekly_sync()
