import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

# ================= 1. 数据集定义 =================
class ReflectiveRecDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=128):
        self.data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.data.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = f"User's recent click history: {item['history']}. Guess the exact specific item category they will buy next:"
        target = item['intent'] 
        full_text = prompt + " " + target + self.tokenizer.eos_token
        
        encoded = self.tokenizer(full_text, truncation=True, max_length=self.max_length, padding="max_length", return_tensors="pt")
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        
        prompt_len = len(self.tokenizer(prompt)["input_ids"])
        labels = input_ids.clone()
        labels[:prompt_len] = -100 
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "user_ids": torch.tensor(item['user_id'], dtype=torch.long)
        }
# ================= 1.5 核心升级：图卷积编码器 =================
class LightGCNEncoder(nn.Module):
    def __init__(self, num_users, num_items, edge_index, embedding_dim=128, n_layers=3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.n_layers = n_layers
        
        # 基础的低维 CF 嵌入
        self.user_emb = nn.Embedding(num_users, embedding_dim)
        self.item_emb = nn.Embedding(num_items, embedding_dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        
        # 构建拉普拉斯归一化稀疏邻接矩阵
        self.norm_adj = self._build_norm_adj(edge_index)

    def _build_norm_adj(self, edge_index):
        # 构建二分图: User 节点在左，Item 节点在右 (索引加上 num_users)
        u_nodes = edge_index[0]
        i_nodes = edge_index[1] + self.num_users
        
        row = torch.cat([u_nodes, i_nodes])
        col = torch.cat([i_nodes, u_nodes])
        num_nodes = self.num_users + self.num_items
        
        # 计算节点度数 (Degree)
        deg = torch.zeros(num_nodes, device=edge_index.device)
        deg.scatter_add_(0, row, torch.ones_like(row, dtype=torch.float))
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        
        # D^{-1/2} A D^{-1/2}
        val = deg_inv_sqrt[row] * 1.0 * deg_inv_sqrt[col]
        indices = torch.stack([row, col])
        norm_adj = torch.sparse_coo_tensor(indices, val, size=(num_nodes, num_nodes))
        return norm_adj.coalesce()

    def forward(self):
        # 🚀 终极修复：强制关闭这一局部的混合精度转换，建立纯 float32 保护罩
        with torch.autocast(device_type='cuda', enabled=False):
            # 1. 强制使用 float32
            ego_emb = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0).float()
            norm_adj = self.norm_adj.to(ego_emb.device).float()
            
            all_embs = [ego_emb]
            
            # 2. 在纯 float32 下进行图稀疏矩阵乘法
            for _ in range(self.n_layers):
                ego_emb = torch.sparse.mm(norm_adj, ego_emb)
                all_embs.append(ego_emb)
                
            all_embs = torch.stack(all_embs, dim=1)
            light_out = torch.mean(all_embs, dim=1)
            
            users_emb, items_emb = torch.split(light_out, [self.num_users, self.num_items])
            
        return users_emb, items_emb
# ================= 2. 核心模型定义 =================
# ================= 2. 模型定义 (全面升级为 Graph-Prompted 架构) =================
class ParameterizedReflectiveModel(nn.Module):
    def __init__(self, model_path, user_embed_dim=3584, beta=0.1):
        super().__init__()
        # 加载底座大模型与 LoRA (保留您原本的逻辑)
        self.llm = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
        peft_config = LoraConfig(
            task_type="CAUSAL_LM", inference_mode=False, r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"]
        )
        self.llm = get_peft_model(self.llm, peft_config)
        self.llm.print_trainable_parameters()

        # 🚀【核心修改区】废弃单纯的 nn.Embedding，加载图数据
        print("正在加载图谱特征 (graph_data.pt)...")
        graph_data = torch.load('graph_data.pt')
        
        # 1. 初始化图编码器
        self.lightgcn = LightGCNEncoder(
            num_users=graph_data['num_users'], 
            num_items=graph_data['num_items'], 
            edge_index=graph_data['edge_index'], 
            embedding_dim=128
        )
        
        # 2. 跨模态特征投影 MLP (将图特征 128 维投射到大模型 3584 维)
        self.projection = nn.Sequential(
            nn.Linear(128, 512),
            nn.GELU(),
            nn.Linear(512, user_embed_dim)
        )
        self.beta = beta

    def forward(self, input_ids, attention_mask, user_ids, labels=None):
        # 1. 文本变向量
        inputs_embeds = self.llm.get_base_model().get_input_embeddings()(input_ids)
        
        # 🚀【核心修改区】获取图增强的 Soft Prompt
        all_user_embs, _ = self.lightgcn()          # GCN 消息传递
        batch_user_embs = all_user_embs[user_ids]   # 提取当前 Batch 的图节点特征
        user_vecs = self.projection(batch_user_embs).unsqueeze(1).to(inputs_embeds.dtype) # 升维
        
        # 2. 物理拼接
        inputs_embeds = torch.cat([user_vecs, inputs_embeds], dim=1)
        ext_mask = torch.cat([torch.ones((attention_mask.size(0), 1), device=attention_mask.device), attention_mask], dim=1)
        
        if labels is not None:
            ext_labels = torch.cat([torch.full((labels.size(0), 1), -100, device=labels.device), labels], dim=1)
            outputs = self.llm(inputs_embeds=inputs_embeds, attention_mask=ext_mask, output_hidden_states=True)
            logits = outputs.logits
            
            # --- 以下保留您原本的 SFT + Diversity Loss 计算逻辑 ---
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = ext_labels[..., 1:].contiguous()
            loss_sft = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
            
            hidden_states = outputs.hidden_states[-1]
            sentence_reps = hidden_states[:, -1, :]
            sim_matrix = F.cosine_similarity(sentence_reps.unsqueeze(1), sentence_reps.unsqueeze(0), dim=2)
            triu_indices = torch.triu_indices(row=sim_matrix.size(0), col=sim_matrix.size(1), offset=1)
            loss_div = sim_matrix[triu_indices[0], triu_indices[1]].mean()
            
            loss_total = loss_sft + self.beta * loss_div
            # ... 上面保留您原有的计算 loss_sft 和 loss_div 的逻辑 ...
            loss_total = loss_sft + self.beta * loss_div
            
            # 🚀 核心修复 1：不动态挂载属性了，直接给 Trainer 它最喜欢的标准原生字典！
            return {"loss": loss_total, "logits": logits}
            
        return self.llm(inputs_embeds=inputs_embeds, attention_mask=ext_mask)
            
        

# ================= 3. 劫持 Trainer 计算 =================

class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        
        # 🚀 核心修复 2：暴力且安全地提取纯 Tensor
        if isinstance(outputs, dict) and "loss" in outputs:
            loss = outputs["loss"]
        else:
            loss = outputs.loss
            
        return (loss, outputs) if return_outputs else loss

# ================= 4. 执行入口 =================
if __name__ == "__main__":
    MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct" # ⚠️ 替换为你本地的 Qwen 模型路径
    NUM_USERS = 3445 # ⚠️ 替换为第二步输出的 current_uid!
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    train_dataset = ReflectiveRecDataset("sft_data_with_uid.jsonl", tokenizer)
    # 修复后的新代码：
    model = ParameterizedReflectiveModel(MODEL_PATH, user_embed_dim=3584)
    
    training_args = TrainingArguments(
        output_dir="./output_reflective_sft",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        save_strategy="epoch",
        logging_steps=5,
        remove_unused_columns=False, # 🚨 极其关键！保留 user_ids
        bf16=True, # 启用 bf16 加速并省显存
    )
    
    trainer = CustomTrainer(model=model, args=training_args, train_dataset=train_dataset)
    print("🚀 开始多目标参数化 SFT 微调...")
    trainer.train()
