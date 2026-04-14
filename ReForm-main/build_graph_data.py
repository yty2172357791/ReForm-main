import json
import torch
import os

DATA_FILE = 'sft_data_with_uid.jsonl'
OUTPUT_FILE = 'graph_data.pt'

print("🚀 正在扫描数据集，准备构建 User-Item 二分图...")

user2id = {}
item2id = {}
edges = []

# 1. 动态从训练集中提取所有的目标商品作为节点
with open(DATA_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        target = data.get('target_item', data.get('intent', ''))
        if target and target not in item2id:
            item2id[target] = len(item2id)
            
print(f"📦 成功从数据集中动态提取商品/类目数: {len(item2id)}")

# 2. 遍历数据，提取图结构边 (Edges)
with open(DATA_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        user = data['user_id']
        
        # 为新用户分配独立的整数 ID
        if user not in user2id:
            user2id[user] = len(user2id)
        u_id = user2id[user]
        
        # 构建边：User <-> Target Item
        target = data.get('target_item', data.get('intent', ''))
        if target in item2id:
            edges.append([u_id, item2id[target]])
        
        # 构建边：User <-> History Items (子串匹配提取历史行为)
        history_text = data.get('history', '')
        for item_name, i_id in item2id.items():
            if item_name in history_text:
                edges.append([u_id, i_id])

if len(edges) == 0:
    raise ValueError("❌ 未能提取到任何边，请检查 JSONL 文件的 history 和 target_item 字段是否为空！")

# 3. 转换为 PyTorch 标准图结构格式 (edge_index)
edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

# 4. 去重 (同一个用户点同一个商品多次，只算一条边)
edge_index = torch.unique(edge_index, dim=1)

# 5. 保存数据
torch.save({
    'edge_index': edge_index,
    'num_users': len(user2id),
    'num_items': len(item2id),
    'user2id': user2id,
    'item2id': item2id
}, OUTPUT_FILE)

print("="*40)
print(f"✅ 图数据构建大功告成！")
print(f"👥 独立用户节点数 (Num Users): {len(user2id)}")
print(f"🛍️ 独立物品节点数 (Num Items): {len(item2id)}")
print(f"🔗 有效交互边数量 (Num Edges): {edge_index.size(1)}")
print(f"💾 图特征已打包保存至: {OUTPUT_FILE}")
print("="*40)