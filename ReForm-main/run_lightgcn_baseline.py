import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from tqdm import tqdm

# 1. 纯传统 LightGCN 模型定义
class PureLightGCN(nn.Module):
    def __init__(self, num_users, num_items, edge_index, embedding_dim=64, n_layers=3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.n_layers = n_layers
        
        self.user_emb = nn.Embedding(num_users, embedding_dim)
        self.item_emb = nn.Embedding(num_items, embedding_dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        
        self.norm_adj = self._build_norm_adj(edge_index)

    def _build_norm_adj(self, edge_index):
        u_nodes = edge_index[0]
        i_nodes = edge_index[1] + self.num_users
        row = torch.cat([u_nodes, i_nodes])
        col = torch.cat([i_nodes, u_nodes])
        num_nodes = self.num_users + self.num_items
        
        deg = torch.zeros(num_nodes, device=edge_index.device)
        deg.scatter_add_(0, row, torch.ones_like(row, dtype=torch.float))
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        
        val = deg_inv_sqrt[row] * 1.0 * deg_inv_sqrt[col]
        indices = torch.stack([row, col])
        norm_adj = torch.sparse_coo_tensor(indices, val, size=(num_nodes, num_nodes))
        return norm_adj.coalesce()

    def forward(self):
        ego_emb = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        all_embs = [ego_emb]
        norm_adj = self.norm_adj.to(ego_emb.device)
        for _ in range(self.n_layers):
            ego_emb = torch.sparse.mm(norm_adj, ego_emb)
            all_embs.append(ego_emb)
        all_embs = torch.stack(all_embs, dim=1)
        light_out = torch.mean(all_embs, dim=1)
        users_emb, items_emb = torch.split(light_out, [self.num_users, self.num_items])
        return users_emb, items_emb

# 2. BPR 训练与评测逻辑
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 加载数据中... 使用设备: {device}")
    
    graph_data = torch.load('graph_data.pt')
    edge_index = graph_data['edge_index'].to(device)
    num_users = graph_data['num_users']
    num_items = graph_data['num_items']
    
    model = PureLightGCN(num_users, num_items, edge_index).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    
    # 构造简单的正负样本对进行训练 (BPR Loss)
    edges = edge_index.t().tolist()
    
    print("⏳ 开始训练纯 LightGCN 基线模型 (无大模型参与)...")
    for epoch in range(50):
        model.train()
        user_emb, item_emb = model()
        
        # 随机采样一批数据算 Loss
        batch_edges = random.sample(edges, min(1024, len(edges)))
        u_idx = torch.tensor([e[0] for e in batch_edges]).to(device)
        pos_i_idx = torch.tensor([e[1] for e in batch_edges]).to(device)
        neg_i_idx = torch.randint(0, num_items, (len(batch_edges),)).to(device)
        
        u_v = user_emb[u_idx]
        pos_i_v = item_emb[pos_i_idx]
        neg_i_v = item_emb[neg_i_idx]
        
        pos_scores = torch.sum(u_v * pos_i_v, dim=1)
        neg_scores = torch.sum(u_v * neg_i_v, dim=1)
        
        # BPR Loss = -log(sigmoid(pos_score - neg_score))
        loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 10 == 0:
            print(f"Epoch [{epoch+1}/50], BPR Loss: {loss.item():.4f}")

    print("\n📊 正在评测传统 LightGCN (计算 HR@10 和 NDCG@10)...")
    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model()
        # 计算所有用户对所有物品的内积打分
        all_scores = torch.matmul(user_emb, item_emb.t()) 
        
        # 取 Top-10 推荐
        _, top10_indices = torch.topk(all_scores, 10, dim=1)
        top10_indices = top10_indices.cpu().numpy()
        
        hits = 0
        ndcg = 0.0
        # 简单抽取验证：假设用户的真实历史最后一条作为目标
        test_users = random.sample(range(num_users), min(1000, num_users))
        for u in test_users:
            u_edges = [e[1] for e in edges if e[0] == u]
            if not u_edges: continue
            target = u_edges[-1] # 取最后一次交互作为 target
            
            if target in top10_indices[u]:
                hits += 1
                rank = np.where(top10_indices[u] == target)[0][0]
                ndcg += 1.0 / np.log2(rank + 2)
                
        hr10 = hits / len(test_users)
        ndcg10 = ndcg / len(test_users)
        
        print("=============================================")
        print("📉 传统方法基线 (Pure LightGCN) 评测结果")
        print("=============================================")
        print(f"🎯 HR@10:  {hr10:.4f}")
        print(f"🥇 NDCG@10: {ndcg10:.4f}")
        print("=============================================")

if __name__ == '__main__':
    main()