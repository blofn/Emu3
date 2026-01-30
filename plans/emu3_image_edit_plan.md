# Emu3 图文生图（图像编辑）改造方案

## 目标与兼容策略
- 新增独立任务模式 `mode='E'`，保持现有图生文与文生图默认行为不变。
- 训练数据格式：`source_image + edit_text + target_image`，以图像编辑为监督目标。
- 兼容现有训练脚本与推理代码：新增数据准备与数据集类，不破坏现有 `mode='G'` 与 `mode='U'`。

## 现状盘点与可复用点
- 训练侧采用 `emu3/train/datasets.py` 的 `Emu3FeatureDataset` 读取 tokenized 数据，并把 `text + image` 拼接成输入序列，loss 默认只在视觉 token 上计算。
  - 参考 [`Emu3FeatureDataset.__getitem__()`](emu3/train/datasets.py:30)
- 数据准备侧 `emu3/train/prepare_data.py` 仅对单图 `image + text` 进行视觉 token 化与保存。
  - 参考 [`main()`](emu3/train/prepare_data.py:36)
- 推理与处理器侧 `emu3/mllm/processing_emu3.py` 当前支持 `mode='G'` 与 `mode='U'`，生成模式只接收文本，理解模式接收图+文。
  - 参考 [`Emu3Processor.__call__()`](emu3/mllm/processing_emu3.py:84)

## 一、数据格式与采样策略（编辑任务）
### 1.1 推荐 JSON 数据清单格式
```json
[
  {
    "name": "sample_0001",
    "source_image": "path/to/src.png",
    "edit_text": "把天空变成日落色，保持山体不变",
    "target_image": "path/to/tgt.png"
  }
]
```

### 1.2 tokenized 特征保存结构（建议）
为保持一致的训练读取方式，保存为 `.pth`：
```python
{
  "name": name,
  "source_images": src_token_ids,   # 2D array
  "target_images": tgt_token_ids,   # 2D array
  "texts": edit_text
}
```

### 1.3 采样策略
- 编辑任务批次与原任务混合训练（可选）：
  - 例如 70% 编辑 + 15% 文生图 + 15% 图生文。
- `null_prompt_prob` 仍可用于 CFG 负向条件构造。

## 二、条件编码与融合方式（mode='E'）
### 2.1 输入序列模板
建议在 `mode='E'` 使用「源图像 token + 指令文本 + 目标图像 token」形式的自回归序列：

```
<bos>
<boi>{Hsrc}*{Wsrc}<img>{SRC_TOKENS}<eol><eof><eoi>
{edit_text}
<boi>{Htgt}*{Wtgt}<img>
```

说明：
- 源图像 token 提供编辑条件；模型自回归生成目标图像 token。
- 目标图像 token 部分由模型预测，loss 仅在目标图像 token 上计算（与现有 `apply_loss_on_only_vision` 保持一致，但需限定为“目标图像区域”）。

### 2.2 视觉 token 约束
沿用 `Emu3PrefixConstrainedLogitsHelper` 的 token 约束，确保输出图像 token 结构正确。
  - 参考 [`Emu3PrefixConstrainedLogitsHelper.__call__()`](emu3/mllm/utils_emu3.py:45)

## 三、训练与推理流程差异
### 3.1 训练流程（新增）
1. 数据准备：对 `source_image` 与 `target_image` 均做视觉 token 化。
2. 构建训练序列：按 2.1 模板拼接输入。
3. Loss：仅在目标图像 token 区域计算（对源图像与文本不计 loss）。
4. 训练脚本沿用 `emu3/train/train.py` 框架，新增数据集与数据路径参数。

### 3.2 推理流程（新增）
1. 输入：`source_image + edit_text`。
2. 处理器在 `mode='E'` 下生成条件序列，使用约束解码生成目标图像 token。
3. CFG：与现有图生图一致，负向输入可为 `NEGATIVE_PROMPT` 或空指令。

## 四、API 与配置更新
### 4.1 处理器扩展
在 [`Emu3Processor.__call__()`](emu3/mllm/processing_emu3.py:84) 中新增 `mode='E'`：
- 输入支持 `image`（源图像） + `text`（编辑指令）
- 生成 `image_prompt` 的方式变为：源图像 token + 文本 + 目标图像起始 token

### 4.2 数据准备脚本新增
新增 `prepare_data_edit.py`（或扩展现有 `prepare_data.py`）以读取三元组数据并生成 tokenized 数据。

### 4.3 训练数据集新增
新增 `Emu3EditFeatureDataset`，负责：
- 读取 `source_images` / `target_images`
- 拼接序列并构造 `labels` 只对目标图像 token 生效

### 4.4 保持兼容
- 原 `mode='G'` 与 `mode='U'` 不变。
- 新增参数使用默认值，避免破坏现有训练脚本与推理脚本。

## 五、关键模块伪代码/最小片段
### 5.1 数据准备（最小脚本伪代码）
```python
def encode_image(image_path, image_processor, image_tokenizer, image_area):
    image = Image.open(image_path).convert("RGB")
    image = smart_resize(image, image_area)
    image = image_processor(image, return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        image = image.cuda()
        token_ids = image_tokenizer.encode(image)
    return token_ids.squeeze(0).cpu().numpy()

for inp in input_data:
    src_ids = encode_image(inp["source_image"], ...)
    tgt_ids = encode_image(inp["target_image"], ...)
    data = {"name": name, "source_images": src_ids, "target_images": tgt_ids, "texts": edit_text}
    torch.save(data, f"{output}/feature/{name}.pth")
```

### 5.2 训练数据集（最小伪代码）
```python
class Emu3EditFeatureDataset(Dataset):
    def __getitem__(self, index):
        data = torch.load(path)
        src_tokens = data["source_images"]
        tgt_tokens = data["target_images"]
        edit_text = data["texts"]

        # 构建输入序列：源图像 token + edit_text + 目标图像起始 token
        src_prompt = format_image_prompt(src_tokens)
        tgt_prefix = format_image_prefix(tgt_tokens.shape)
        input = bos + src_prompt + edit_text + tgt_prefix

        sample = tokenizer(input, padding="max_length", return_tensors="pt")

        # labels 只在目标图像 token 区域计算
        labels = mask_non_target_vision_tokens(sample["input_ids"], tgt_token_range)
        sample["labels"] = labels
        return squeeze(sample)
```

### 5.3 推理入口（最小伪代码）
```python
inputs = processor(text=edit_text, image=source_image, mode="E", return_tensors="pt")
constrained_fn = processor.build_prefix_constrained_fn(h, w)
outputs = model.generate(inputs.input_ids, logits_processor=..., attention_mask=...)
edited_image = processor.decode(outputs[0])
```

## 六、配置与依赖更新
- 依赖无需新增；复用现有 `requirements.txt` 中的 `transformers/torch` 等。
- 训练脚本新增参数：`--edit_data_path` / `--edit_mode` 或新增独立脚本。

## 七、实施步骤（执行清单）
1. 新增编辑数据准备脚本与 JSON 规范说明。
2. 新增 `Emu3EditFeatureDataset` 并在训练脚本中可切换。
3. 扩展处理器 `mode='E'` 的 prompt 规则与约束解码支持。
4. 补充最小训练与推理示例片段。
5. 更新文档说明与兼容性说明。

---

请确认是否按该方案实施，或需要调整任一环节。
