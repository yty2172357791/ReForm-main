import torch
import json
import os
from transformers import AutoTokenizer
from train_reflective import ParameterizedReflectiveModel
from safetensors.torch import load_file

# 1. 找到最新保存的 checkpoint
output_dir = "./output_reflective_sft"
checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint")]
latest_checkpoint = sorted(checkpoints, key=lambda x: int(x.split("-")[-1]))[-1]
ckpt_path = os.path.join(output_dir, latest_checkpoint)
print(f"📂 正在加载最新权重: {ckpt_path}")

# 2. 初始化环境与基础模型
MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct" # 保持与训练时一致
NUM_USERS = 3445 # 保持与训练时一致

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

# 3. 实例化模型
model = ParameterizedReflectiveModel(MODEL_PATH, num_users=NUM_USERS, user_embed_dim=3584)

# 4. 【修复点】安全地兼容加载 safetensors 或 bin 格式
safe_path = os.path.join(ckpt_path, "model.safetensors")
bin_path = os.path.join(ckpt_path, "pytorch_model.bin")

if os.path.exists(safe_path):
    print("📦 检测到 safetensors 格式，正在快速加载...")
    state_dict = load_file(safe_path)
elif os.path.exists(bin_path):
    print("📦 检测到 bin 格式，正在加载...")
    state_dict = torch.load(bin_path, map_location="cpu")
else:
    raise FileNotFoundError(f"找不到权重文件！请检查 {ckpt_path} 目录。")

# 处理 state_dict 键名适配
new_state_dict = {}
for k, v in state_dict.items():
    new_key = k.replace("model.", "") if k.startswith("model.") else k
    new_state_dict[new_key] = v

model.load_state_dict(new_state_dict, strict=False)
model.bfloat16().cuda()
model.eval()

# ==========================================
# 🌟 见证奇迹的时刻 1：提取训练好的 User Vector
# ==========================================
test_user_id = 10 # 随机抽查 10 号用户
with torch.no_grad():
    user_vector = model.user_embedding(torch.tensor([test_user_id]).cuda())
    print(f"\n✅ 成功提取 User ID {test_user_id} 的个性化偏好特征！")
    print(f"📊 特征维度: {user_vector.shape}")
    print(f"🔢 向量前 5 个维度预览: {user_vector[0][:5].tolist()}")

# ==========================================
# 🌟 见证奇迹的时刻 2：个性化意图生成
# ==========================================
test_history = "['Maybelline New York Fit Me Concealer', 'L'Oreal Paris Makeup Lash Paradise Mascara']"
prompt = f"User's recent click history: {test_history}. Guess the exact specific item category they will buy next:"
print(f"\n👤 测试输入 History: {test_history}")

with torch.no_grad():
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
    
    # 获取纯文本 embedding
    inputs_embeds = model.llm.get_base_model().get_input_embeddings()(input_ids)
    
    # 拼接软提示 (User Vector)
    user_vec_unsqueeze = user_vector.unsqueeze(1).to(inputs_embeds.dtype)
    combined_embeds = torch.cat([user_vec_unsqueeze, inputs_embeds], dim=1)
    
    # 使用 input_embeds 进行生成
    outputs = model.llm.generate(
        inputs_embeds=combined_embeds,
        max_new_tokens=15,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"✨ 融合了个性化参数后的生成意图: {generated_text.strip()}")
