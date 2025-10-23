# 猫娘 (Maoniang) 项目

## 项目概述

这是一个基于 Qwen3-4B 模型的 LoRA 微调项目，专门针对萌系角色对话进行了优化。项目包含了完整的模型训练、LoRA 适配和模型合并流程。

## 项目结构

### 核心文件
- `maoniang.ipynb` - 主要的训练脚本，包含完整的数据处理、模型训练和评估流程
- `merge_lora.py` - 用于将训练好的 LoRA 权重与基础模型合并的脚本

### 目录说明
- `qwen3-4b/` - 基础模型目录，包含 Qwen3-4B-Base 模型文件
- `qwen3-4b-lora/` - 训练好的 LoRA 适配器权重
- `qwen3-4b-maoniang-merged/` - 合并后的完整模型
- `data/` - 训练数据集，基于沐雪训练集改写
- `converted_qwen3_dataset/` - 转换后的数据集格式
- `checkpoint-last3-lora/` - 训练过程中的检查点文件
- `swanlog/` - 训练日志和监控数据

## 技术栈

- **基础模型**: Qwen/Qwen3-4B-Base
- **微调方法**: LoRA (Low-Rank Adaptation)
- **数据集**: himzhzx/muice-dataset-train.catgirl (萌系角色对话数据)
- **框架**: PyTorch, Transformers, PEFT

## 使用方法

### 环境要求
- win10+4060ti
- Python 3.12
- PyTorch
- Transformers
- PEFT
- ModelScope

### 模型训练
1. 准备数据集并转换为适合的格式
2. 配置训练参数（参考 maoniang.ipynb）
3. 运行训练脚本

### 模型合并
```bash
python merge_lora.py
```

### 模型配置
- LoRA 参数: r=16, alpha=32, dropout=0.3
- 目标模块: down_proj, k_proj, o_proj, q_proj, v_proj, gate_proj, up_proj
- 数据类型: float16

## 数据集信息

数据集基于沐雪训练集改写，支持 llamafactory 格式，专门针对萌系角色对话场景优化。数据集采用 CC-BY-NC-4.0 许可证。

## 训练日志

训练过程使用 SwanLab 进行监控，日志保存在 `swanlog/` 目录中，包含多个训练运行记录。