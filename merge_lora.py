import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, AutoPeftModelForCausalLM

# ======================
# 路径配置
# ======================
BASE_MODEL_PATH = "D:/jupyter/maoniang/qwen3-4b"
LORA_MODEL_PATH = "D:/jupyter/maoniang/qwen3-4b-lora"
MERGED_MODEL_PATH = "D:/jupyter/maoniang/qwen3-4b-maoniang-merged"  # 输出路径

# ======================
# 加载基础模型（注意：不要用 4-bit 加载！）
# ======================
print("正在加载基础模型（float16）...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    torch_dtype=torch.float16,
    trust_remote_code=True,
    device_map="auto",  # 可以用 auto，但确保有足够显存；若显存不足，可设为 {"": "cpu"}
)

# ======================
# 加载 LoRA 并合并
# ======================
print("正在加载并合并 LoRA 权重...")
model = PeftModel.from_pretrained(base_model, LORA_MODEL_PATH)
model = model.merge_and_unload()  # 关键：合并 LoRA 权重到基础模型，并卸载适配器

# ======================
# 加载 tokenizer（通常和 base 一样）
# ======================
tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL_PATH,
    trust_remote_code=True,
    use_fast=True,
)

# ======================
# 保存合并后的模型
# ======================
print(f"正在保存合并后的模型到: {MERGED_MODEL_PATH}")
model.save_pretrained(MERGED_MODEL_PATH, safe_serialization=True)
tokenizer.save_pretrained(MERGED_MODEL_PATH)

print("✅ 合并完成！现在你可以直接加载这个新模型，无需 PEFT。")