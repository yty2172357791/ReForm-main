import torch
import json
import os
import random
from collections import Counter
from tqdm import tqdm
from transformers import AutoTokenizer
from safetensors.torch import load_file
from train_reflective import ParameterizedReflectiveModel
from sentence_transformers import SentenceTransformer, util

# --- 配置 ---
MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"
NUM_USERS = 3445
SFT_CKPT = "./output_reflective_sft/checkpoint-321" # 指向你跑得最好的SFT权重
TRAIN_FILE = "sft_data_with_uid.jsonl" 
ITEM_CATALOG_FILE = "item_catalog.txt"

# --- 加载检索器和商品库 ---
retriever = SentenceTransformer('all-MiniLM-L6-v2').cuda()
items = []
with open(TRAIN_FILE, 'r') as f:
    for line in f: items.append(json.loads(line).get('target_item', json.loads(line).get('intent', '')))
items = list(set(items))
item_embeddings = retriever.encode(items, convert_to_tensor=True, show_progress_bar=False)

# --- 加载 SFT 模型 ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = ParameterizedReflectiveModel(MODEL_PATH , user_embed_dim=3584)
state_dict = load_file(os.path.join(SFT_CKPT, "model.safetensors"))
new_state_dict = {k.replace("model.", "") if k.startswith("model.") else k: v for k, v in state_dict.items()}
model.load_state_dict(new_state_dict, strict=False)
model.bfloat16().cuda().eval()

# ==========================================
# 🚨 新增：构建全局热门池与用户画像
# ==========================================
print("📊 正在统计全局商品热门度与用户历史画像 (构建困难负样本池)...")
with open(TRAIN_FILE, 'r') as f:
    raw_data = [json.loads(line) for line in f]

user_history_map = {}
item_counter = Counter()

for row in raw_data:
    uid = row.get('user_id')
    target_itm = row.get('target_item', row.get('intent', ''))
    
    if uid not in user_history_map:
        user_history_map[uid] = set()
    
    if target_itm:
        user_history_map[uid].add(target_itm)
        item_counter[target_itm] += 1

# 提取全局最热门的 Top 20% 商品作为“诱饵池”
top_k = max(10, int(len(item_counter) * 0.2))
popular_pool = [itm for itm, count in item_counter.most_common(top_k)]
print(f"✅ 构建完成！全局热门商品池大小: {len(popular_pool)}")
# ==========================================

dpo_data = []

print("🚀 开始挖掘困难偏好轨迹（每条数据采样4次）...")
# 建议先用所有数据挖掘，或者稍微增加一些样本量，这里保留你的 1000 用于快速测试
for item in tqdm(raw_data[:1000]): 
    user_id = item['user_id']
    history = item['history']
    target = item.get('target_item', item.get('intent', ''))
    prompt = f"User's recent click history: {history}. Guess the exact specific item category they will buy next:"
    
    with torch.no_grad():
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
        inputs_embeds = model.llm.get_base_model().get_input_embeddings()(input_ids)
        
        # 提取图增强特征
        all_user_embs, _ = model.lightgcn() 
        batch_user_embs = all_user_embs[torch.tensor([user_id]).cuda()] 
        user_vec = model.projection(batch_user_embs.to(inputs_embeds.dtype)).unsqueeze(1)
        combined_embeds = torch.cat([user_vec, inputs_embeds], dim=1)
        
        # 采样 4 次不同的意图
        outputs = model.llm.generate(
            inputs_embeds=combined_embeds, max_new_tokens=15, temperature=0.9, 
            do_sample=True, num_return_sequences=4, pad_token_id=tokenizer.eos_token_id
        )
        
        candidates = [tokenizer.decode(out, skip_special_tokens=True).strip() for out in outputs]
        
        # ==========================================
        # 🚨 修改：评估结果与困难负样本挖掘
        # ==========================================
        chosen, rejected = None, None
        
        # 1. 寻找高质量的正样本 (Chosen)
        for cand in candidates:
            cand_emb = retriever.encode(cand, convert_to_tensor=True)
            cos_scores = util.cos_sim(cand_emb, item_embeddings)[0]
            top_items = [items[idx] for idx in torch.topk(cos_scores, k=10)[1].tolist()]
            
            if target in top_items:
                chosen = cand
                break # 找到了就停止寻找
        
        # 2. 挖掘困难负样本 (Rejected)
        if chosen:
            user_interacted = user_history_map.get(user_id, set())
            
            # 尝试 50 次，从热门池里抽一个该用户绝对没交互过，且不是 target 的诱饵
            for _ in range(50):
                hard_neg_candidate = random.choice(popular_pool)
                if hard_neg_candidate not in user_interacted and hard_neg_candidate != target:
                    rejected = hard_neg_candidate
                    break
            
            # 兜底逻辑：极小概率下没抽到合适的热门商品，则降级使用原来生成的错误 candidates 凑数
            if not rejected:
                bad_cands = [c for c in candidates if c != chosen]
                if bad_cands:
                    rejected = bad_cands[0]
        
        # 只有同时存在好意图和坏意图时，才加入 DPO 数据集
        if chosen and rejected:
            dpo_data.append({
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "user_id": user_id
            })

# 存入新的文件名，避免覆盖之前的旧数据，方便对比
output_filename = "dpo_hard_negative_train_data.jsonl"
with open(output_filename, "w") as f:
    for d in dpo_data: f.write(json.dumps(d) + "\n")

print(f"✅ DPO 困难样本数据构建完成！共收集 {len(dpo_data)} 组高质量偏好对。")
print(f"📁 数据已保存至: {output_filename}")
