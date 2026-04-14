import torch
import json
import os
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer
from safetensors.torch import load_file
from train_ablation_wo_div import ParameterizedReflectiveModel
from sentence_transformers import SentenceTransformer, util

# --- 基础配置 ---
MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"
NUM_USERS = 3445
OUTPUT_DIR = "./output_ablation_wo_div" # 🚨 指向消融实验的权重
TEST_FILE = "sft_data_with_uid.jsonl" 
ITEM_CATALOG_FILE = "item_catalog.txt" 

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

checkpoints = [d for d in os.listdir(OUTPUT_DIR) if d.startswith("checkpoint")]
latest_ckpt = sorted(checkpoints, key=lambda x: int(x.split("-")[-1]))[-1]
ckpt_path = os.path.join(OUTPUT_DIR, latest_ckpt)

print(f"正在加载消融模型权重 (w/o Diversity): {ckpt_path}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

# 🚨 实例化消融模型 (注意 beta=0.0)
model = ParameterizedReflectiveModel(MODEL_PATH, num_users=NUM_USERS, user_embed_dim=3584, beta=0.0)
state_dict = load_file(os.path.join(ckpt_path, "model.safetensors"))
new_state_dict = {k.replace("model.", "") if k.startswith("model.") else k: v for k, v in state_dict.items()}
model.load_state_dict(new_state_dict, strict=False)
model.bfloat16().cuda().eval()

# --- 全量评测 ---
hr_list, ndcg_list, ild_list = [], [], []
with open(TEST_FILE, 'r', encoding='utf-8') as f:
    test_data = [json.loads(line) for line in f]

for item in tqdm(test_data, desc="Evaluating Ablation (w/o Div)"):
    user_id = item['user_id']
    history = item['history']
    target = item.get('target_item', item.get('intent', ''))
    
    prompt = f"User's recent click history: {history}. Guess the exact specific item category they will buy next:"
    
    with torch.no_grad():
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
        inputs_embeds = model.llm.get_base_model().get_input_embeddings()(input_ids)
        user_vec = model.user_embedding(torch.tensor([user_id]).cuda()).unsqueeze(1).to(inputs_embeds.dtype)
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

print("\n" + "="*40)
print("Ablation (w/o Diversity) - 最终评测指标")
print("="*40)
print(f"HR@10:   {np.mean(hr_list):.4f}")
print(f"NDCG@10: {np.mean(ndcg_list):.4f}")
print(f"ILD@10:  {np.mean(ild_list):.4f}")
print("="*40)
