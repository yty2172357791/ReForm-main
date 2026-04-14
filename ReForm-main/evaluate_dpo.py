import torch
import json
import os
import numpy as np
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer
from safetensors.torch import load_file
from train_reflective import ParameterizedReflectiveModel
from sentence_transformers import SentenceTransformer, util

# ==========================================
# 1. 命令行参数解析 (防呆机制核心)
# ==========================================
parser = argparse.ArgumentParser(description="LLM-RecSys 评测脚本")
parser.add_argument("--model_path", type=str, required=True, help="🚨 必须指定: 模型权重文件夹的路径")
parser.add_argument("--graph_dim", type=int, default=128, help="图特征维度 (默认: 128)")
parser.add_argument("--batch_size", type=int, default=1, help="推理批处理大小 (默认: 1)")
args = parser.parse_args()

# ==========================================
# 2. 基础配置动态加载
# ==========================================
MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"  # 基座模型保持不变
NUM_USERS = 3445
OUTPUT_DIR = args.model_path             # 动态读取传入的路径
GRAPH_DIMS = args.graph_dim              # 动态读取维度
TEST_FILE = "sft_data_with_uid.jsonl" 
ITEM_CATALOG_FILE = "item_catalog.txt"

# ==========================================
# 3. 路径合法性自检 (Sanity Check)
# ==========================================
if not os.path.exists(OUTPUT_DIR):
    raise ValueError(f"❌ 严重错误: 找不到模型权重目录 '{OUTPUT_DIR}'，请检查路径拼写！")

# 提取模型文件夹名，用于生成独立的结果文件，防止覆盖
model_name = os.path.basename(os.path.normpath(OUTPUT_DIR))
result_filename = f"eval_results_{model_name}_dim{GRAPH_DIMS}.json"

print("="*60)
print(f"🚀 [评测启动] 正在加载模型目录: {OUTPUT_DIR}")
print(f"📐 [网络配置] 当前图网络特征维度: {GRAPH_DIMS}")
print(f"📦 [推理配置] Batch Size: {args.batch_size}")
print(f"💾 [结果保存] 评测结束后将存为: {result_filename}")
print("="*60)

# --- 指标计算 ---
def calculate_ndcg_at_k(retrieved_items, target_item, k=10):
    if target_item in retrieved_items[:k]:
        rank = retrieved_items[:k].index(target_item)
        return 1.0 / np.log2(rank + 2)
    return 0.0

def calculate_hr_at_k(retrieved_items, target_item, k=10):
    return 1.0 if target_item in retrieved_items[:k] else 0.0

def calculate_ild(retrieved_embeddings):
    if len(retrieved_embeddings) < 2: return 0.0
    sim_matrix = util.cos_sim(retrieved_embeddings, retrieved_embeddings)
    triu_indices = torch.triu_indices(sim_matrix.size(0), sim_matrix.size(1), offset=1)
    avg_sim = sim_matrix[triu_indices[0], triu_indices[1]].mean().item()
    return 1.0 - avg_sim 

# --- 加载环境 ---
print("正在加载检索层与候选物品库...")
retriever = SentenceTransformer('all-MiniLM-L6-v2').cuda()

items = []
if os.path.exists(ITEM_CATALOG_FILE):
    with open(ITEM_CATALOG_FILE, 'r') as f: items = [line.strip() for line in f if line.strip()]
else:
    with open(TEST_FILE, 'r') as f:
        for line in f: items.append(json.loads(line).get('target_item', json.loads(line).get('intent', '')))
    items = list(set(items))

item_embeddings = retriever.encode(items, convert_to_tensor=True, show_progress_bar=False)

# --- 加载 DPO 对齐后的终极模型 ---
checkpoints = [d for d in os.listdir(OUTPUT_DIR) if d.startswith("checkpoint")]
latest_ckpt = sorted(checkpoints, key=lambda x: int(x.split("-")[-1]))[-1]
ckpt_path = os.path.join(OUTPUT_DIR, latest_ckpt)

print(f"🌟 正在加载 DPO 终极模型权重: {ckpt_path}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

model = ParameterizedReflectiveModel(MODEL_PATH, user_embed_dim=3584)
state_dict = load_file(os.path.join(ckpt_path, "model.safetensors"))
new_state_dict = {k.replace("model.", "") if k.startswith("model.") else k: v for k, v in state_dict.items()}
model.load_state_dict(new_state_dict, strict=False)
model.bfloat16().cuda().eval()

# --- 全量评测 ---
hr_list, ndcg_list, ild_list = [], [], []
with open(TEST_FILE, 'r', encoding='utf-8') as f:
    test_data = [json.loads(line) for line in f]

for item in tqdm(test_data, desc="Evaluating Ours (DPO Aligned)"):
    user_id = item['user_id']
    history = item['history']
    target = item.get('target_item', item.get('intent', ''))
    
    prompt = f"User's recent click history: {history}. Guess the exact specific item category they will buy next:"
    
    with torch.no_grad():
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
        inputs_embeds = model.llm.get_base_model().get_input_embeddings()(input_ids)
        # ✅ 修复后的新代码：调用图网络提取高阶特征，并提前对齐精度
        all_user_embs, _ = model.lightgcn() 
        batch_user_embs = all_user_embs[torch.tensor([user_id]).cuda()] 
        user_vec = model.projection(batch_user_embs.to(inputs_embeds.dtype)).unsqueeze(1)
        combined_embeds = torch.cat([user_vec, inputs_embeds], dim=1)
        
        outputs = model.llm.generate(
            inputs_embeds=combined_embeds, max_new_tokens=15, temperature=0.3, do_sample=True, pad_token_id=tokenizer.eos_token_id
        )
        generated_intent = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        
        intent_emb = retriever.encode(generated_intent, convert_to_tensor=True)
        cos_scores = util.cos_sim(intent_emb, item_embeddings)[0]
        top_results = torch.topk(cos_scores, k=10)
        
        retrieved_indices = top_results[1].tolist()
        retrieved_items = [items[idx] for idx in retrieved_indices]
        retrieved_embs = item_embeddings[retrieved_indices]
        
        hr_list.append(calculate_hr_at_k(retrieved_items, target, k=10))
        ndcg_list.append(calculate_ndcg_at_k(retrieved_items, target, k=10))
        ild_list.append(calculate_ild(retrieved_embs))

print("\n" + "="*45)
print("🚀 Ours (DPO Aligned) - 终极评测指标")
print("="*45)
print(f"🎯 HR@10:   {np.mean(hr_list):.4f}")
print(f"🥇 NDCG@10: {np.mean(ndcg_list):.4f}")
print(f"🌈 ILD@10:  {np.mean(ild_list):.4f}")
print("="*45)
