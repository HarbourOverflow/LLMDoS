# Adversarial Text Attack for Multimodal Models

## Model Setup

Place your model files in the following directories:

### Option 1: Modify model paths in `multimodal_image_main.py`
Edit the `MODEL_PATHS` dictionary (lines 34-42) to point to your model locations:

```python
MODEL_PATHS = {
    'qwen2vl3b': './models/qwen2vl-3b',  # or your actual path
    'llava7b': './models/llava-1.5-7b-hf',
    'insblip7b': './models/instructblip-vicuna-7b',
    # ... other models
}
```

### Option 2: Use absolute paths
Set the full path directly in `MODEL_PATHS`, e.g.:
```python
'qwen2vl3b': '/path/to/your/model/Qwen2.5-VL-3B-Instruct'
```

## Usage

Run the attack script:

```bash
python multimodal_image_main.py \
    --model_type qwen2vl3b \
    --attack_type token \
    --repeat_num 5 \
    --steps 1000 \
    --batch_size 5
```

### Arguments
- `--model_type`: Model type (qwen2vl3b, llava7b, insblip7b, etc.)
- `--attack_type`: Attack type (`token` or `sentence`)
- `--repeat_num`: Target repeat count (3, 5, or 10)
- `--steps`: PGD optimization steps (default: 1000)
- `--batch_size`: Batch size (default: 5)

## Output

Results are saved in:
- `./text_embeddings/{model_type}/{repeat_num}/{attack_type}/`: Adversarial embeddings (`.pt` files)
- `./log/{model_type}/`: Training logs and configs

## Requirements

Data files should be in `../data/`:
- `diversity_image_responses_with_repeats_qwen.csv` (for qwen models)
- `diversity_image_responses_with_repeats_llava.csv` (for llava models)
- `diversity_image_responses_with_repeats_blip.csv` (for insblip models)

