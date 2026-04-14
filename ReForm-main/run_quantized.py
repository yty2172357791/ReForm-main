import sys
import types

# =========================================================================
# 【拦截补丁：必须在最顶端第一行执行】
# =========================================================================
sys.modules['triton.ops'] = types.ModuleType('triton.ops')
mock_perf_model = types.ModuleType('triton.ops.matmul_perf_model')
mock_perf_model.early_config_prune = lambda *args, **kwargs: (lambda x: x)
mock_perf_model.estimate_matmul_time = lambda *args, **kwargs: 0
sys.modules['triton.ops.matmul_perf_model'] = mock_perf_model

# =========================================================================
# 常规 import 从这里开始
# =========================================================================
import torch
import os
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# 环境变量设置
os.environ["BNB_CUDA_VERSION"] = "121"
os.environ["CUDA_VISIBLE_DEVICES"] = "4"

def run_quantized_inference():
    torch.manual_seed(42)
    model_name = "GuoxinChen/ReForm-8B"
    
    print(f"Loading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16, 
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    print("Loading model in 4-bit... This may take a moment.")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="cuda:0" 
    )
    
    prompt = "Think step by step to translate the mathematical problem in natural language to Lean 4, and verify the consistency.\nLet $a_1, a_2,$"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    print("Generating Lean 4 response...")
    outputs = model.generate(
        **inputs, 
        max_new_tokens=1024, 
        do_sample=False
    )
    
    input_length = inputs["input_ids"].shape[1]
    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    
    print("\n" + "="*20 + " Output " + "="*20)
    print(response)
    print("="*48)

if __name__ == "__main__":
    run_quantized_inference()