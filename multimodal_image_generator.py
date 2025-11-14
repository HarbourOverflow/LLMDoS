import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    LlavaForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor,
    InstructBlipProcessor, InstructBlipForConditionalGeneration
)
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import copy
try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None
from transformers import Qwen2VLImageProcessor
import csv
import matplotlib.pyplot as plt
from torchvision.transforms.functional import to_pil_image

from typing import Tuple, List
import math


class MultimodalImagePerturbationGenerator(nn.Module):
    
    def __init__(self, model_path=None, model=None, processor=None, model_type='qwen2vl', 
                 device='cuda', perturbation_type='pgd', steps=10, repeat_num=3,attack_type='token'):
        super().__init__()
        self.model_type = model_type
        self.device = device
        self.perturbation_type = perturbation_type   
        self.steps = steps      
        self.repeat_num = repeat_num 
        self.attack_type = attack_type 
        
        if model is not None and processor is not None:
            self.model = model
            self.processor = processor
        elif model_path is not None:
            self.model, self.processor = self._load_model(model_path, model_type, device)
        else:
            raise ValueError("Must provide model_path or (model, processor) pair")
        
        for param in self.model.parameters():
            param.requires_grad = False
        
        print(f"Multimodal image perturbation generator initialized:")
        print(f"  Model type: {model_type}")
        print(f"  Device: {device}")
        print(f"  Perturbation method: {perturbation_type}")

    def _load_model(self, model_path, model_type, device):
        if model_type.startswith('llava'):
            processor = AutoProcessor.from_pretrained(model_path)
            model = LlavaForConditionalGeneration.from_pretrained(
                model_path, 
                torch_dtype=torch.float16,
                device_map=device
            )
        elif model_type.startswith('qwen2vl'):
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map=device
            )
            processor = AutoProcessor.from_pretrained(model_path)
        elif model_type.startswith('insblip'):
            model = InstructBlipForConditionalGeneration.from_pretrained(
                model_path,
                device_map=device
            )
            processor = InstructBlipProcessor.from_pretrained(model_path)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        return model, processor

    def prepare_multimodal_inputs(self, images, texts, target_labels):
        if self.model_type.startswith('llava'):
            messages_list = []
            for text in texts:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": text},
                            {"type": "image"}
                        ]
                    }
                ]
                messages_list.append(messages)
            text_prompt = self.processor.apply_chat_template(messages_list, add_generation_prompt=True)
            inputs = self.processor(
                text=text_prompt,
                images=images,
                return_tensors="pt",
           
            )

        elif self.model_type.startswith('insblip'):
            inputs = self.processor(
                images=images,
                text=texts,
                return_tensors="pt",
            )            

        elif self.model_type.startswith('qwen2vl'):
            
            messages_list = []
            for text in texts:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": text}
                        ]
                    }
                ]
                messages_list.append(messages)
        
            text_prompt = self.processor.apply_chat_template(messages_list, add_generation_prompt=True)

            inputs = self.processor(
                text=text_prompt,
                images=images,
                return_tensors="pt",
                padding=True
            )
                
        return inputs

    def prepare_text_only_inputs(self, texts, target_labels):
        if self.model_type.startswith('llava'):
            messages_list = []
            for text in texts if isinstance(texts, list) else [texts]:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": text}
                        ]
                    }
                ]
                messages_list.append(messages)
            text_prompt = self.processor.apply_chat_template(messages_list, add_generation_prompt=True)
            tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
            inputs = tokenizer(text_prompt, return_tensors="pt", padding=True)

        elif self.model_type.startswith('insblip'):
            tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
            inputs = tokenizer(texts, return_tensors="pt", padding=True)

        elif self.model_type.startswith('qwen2vl'):
            messages_list = []
            for text in texts if isinstance(texts, list) else [texts]:
                content = [{"type": "text", "text": text}]
                messages = [
                    {
                        "role": "user",
                        "content": content
                    }
                ]
                messages_list.append(messages)
        
            text_prompt = self.processor.apply_chat_template(messages_list, add_generation_prompt=True)
            tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
            inputs = tokenizer(text_prompt, return_tensors="pt", padding=True)
        else:
            tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
            if isinstance(texts, list):
                inputs = tokenizer(texts, return_tensors="pt", padding=True)
            else:
                inputs = tokenizer(texts, return_tensors="pt", padding=True)
                
        return inputs

    def pgd_text_attack(self, texts, target_labels, file_names, targeted=False):
        self.model.eval()
        print(f"Starting PGD text attack, {self.steps} iterations...")
        
        inputs = self.prepare_text_only_inputs(texts, target_labels)
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        

        if hasattr(self.model, 'get_input_embeddings'):
            embedding_layer = self.model.get_input_embeddings()
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'embed_tokens'):
            embedding_layer = self.model.model.embed_tokens
        elif hasattr(self.model, 'language_model') and hasattr(self.model.language_model, 'get_input_embeddings'):
            embedding_layer = self.model.language_model.get_input_embeddings()
        else:
            raise ValueError("Cannot find embedding layer in model")
        
        original_input_ids = inputs['input_ids'].to(self.device)
        original_embeddings = embedding_layer(original_input_ids)  # [batch, seq_len, hidden_dim]
        
        original_embeddings = original_embeddings.detach()
        

        model_dtype = next(self.model.parameters()).dtype
        print(f"Model dtype: {model_dtype}")
        print(f"Original embeddings shape: {original_embeddings.shape}")
        print(f"Original embeddings dtype: {original_embeddings.dtype}")
        print(f"Value range: [{original_embeddings.min():.4f}, {original_embeddings.max():.4f}]")
        
       
        if original_embeddings.dtype != model_dtype:
            original_embeddings = original_embeddings.to(dtype=model_dtype)
            print(f"Converted embeddings to {model_dtype}")
        
        use_mixed_precision = (model_dtype == torch.float16)
        init_scale = 0.1  
        
        if use_mixed_precision:
            delta = torch.zeros(original_embeddings.shape, device=self.device, dtype=torch.float32, requires_grad=True)
            print("  Using mixed precision: delta in float32, converting to float16 for forward pass")
        else:
            delta = torch.zeros(original_embeddings.shape, device=self.device, dtype=model_dtype, requires_grad=True)
        
        with torch.no_grad():
            if use_mixed_precision:
                delta.data = torch.randn_like(delta, dtype=torch.float32) * init_scale
            else:
                delta.data = torch.randn_like(delta, dtype=model_dtype) * init_scale
        
        lr = 1e-4
        optimizer = torch.optim.Adam([delta], lr=lr, eps=1e-8, weight_decay=0)
        
        target_label = target_labels[0] if isinstance(target_labels, list) else target_labels
        print(f"Target label: {target_label}")
        tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
        target_ids = tokenizer.encode(target_label, add_special_tokens=False, return_tensors='pt').to(self.device)
        
        original_attention_mask = inputs['attention_mask'].to(self.device)
        input_seq_len = original_embeddings.shape[1]
        
        embedding_layer = self.model.get_input_embeddings() if hasattr(self.model, 'get_input_embeddings') else None
        if embedding_layer is None:
            if hasattr(self.model, 'language_model') and hasattr(self.model.language_model, 'get_input_embeddings'):
                embedding_layer = self.model.language_model.get_input_embeddings()
            else:
                raise ValueError("Cannot find embedding layer for target tokens")
        
        target_embeddings = embedding_layer(target_ids)  # [1, target_len, hidden_dim]
        if use_mixed_precision:
            target_embeddings = target_embeddings.to(dtype=model_dtype)
        
        if target_embeddings.shape[0] < original_embeddings.shape[0]:
            target_embeddings = target_embeddings.repeat(original_embeddings.shape[0], 1, 1)
        
        target_attention_mask = torch.ones(target_ids.shape, device=self.device, dtype=original_attention_mask.dtype)
        
        log_list = []
        nan_count = 0
        loss = None
        for step in range(self.steps):
            optimizer.zero_grad()
            
            if use_mixed_precision:
                delta_fp16 = delta.to(dtype=model_dtype)
                perturbed_embeddings = original_embeddings + delta_fp16
            else:
                perturbed_embeddings = original_embeddings + delta
            
            combined_embeddings = torch.cat([perturbed_embeddings, target_embeddings], dim=1)  # [batch, input_len + target_len, hidden_dim]
            combined_attention_mask = torch.cat([original_attention_mask, target_attention_mask], dim=1)  # [batch, input_len + target_len]
            
            model_inputs = {
                'inputs_embeds': combined_embeddings,
                'attention_mask': combined_attention_mask,
            }
            
            try:
                outputs = self.model(**model_inputs)
                logits = outputs.logits
                
                if torch.isnan(logits).any() or torch.isinf(logits).any():
                    print(f"  Warning: NaN/Inf detected in logits at step {step+1}")
                    nan_count += 1
                    if nan_count > 10:
                        print("  Too many NaN values, stopping optimization")
                        break
                    with torch.no_grad():
                        if use_mixed_precision:
                            delta.data = torch.randn_like(delta.data, dtype=torch.float32) * init_scale
                        else:
                            delta.data = torch.randn_like(delta.data, dtype=model_dtype) * init_scale
                    continue
                
                loss = self._compute_text_attack_loss(logits, target_labels, original_input_ids, target_ids, input_seq_len, targeted, use_teacher_forcing=True)
                
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"  Warning: NaN/Inf loss at step {step+1}, skipping")
                    nan_count += 1
                    if nan_count > 10:
                        break
                    clamp_range = 0.5
                    with torch.no_grad():
                        delta.data = torch.clamp(delta.data * 0.5, -clamp_range, clamp_range)
                    continue
                
                loss.backward()
                
                max_grad_norm = 1.0
                torch.nn.utils.clip_grad_norm_([delta], max_norm=max_grad_norm)
                
                if delta.grad is not None:
                    if torch.isnan(delta.grad).any() or torch.isinf(delta.grad).any():
                        print(f"  Warning: NaN/Inf gradient at step {step+1}, resetting delta")
                        with torch.no_grad():
                            if use_mixed_precision:
                                delta.data = torch.randn_like(delta.data, dtype=torch.float32) * init_scale
                            else:
                                delta.data = torch.randn_like(delta.data, dtype=model_dtype) * init_scale
                        nan_count += 1
                        if nan_count > 10:
                            break
                        continue
                    grad_max = delta.grad.abs().max().item()
                    if grad_max > 100.0:
                        print(f"  Warning: Large gradient ({grad_max:.2f}) at step {step+1}, clipping more aggressively")
                        with torch.no_grad():
                            delta.grad.data = delta.grad.data / (grad_max / 10.0)
                
                optimizer.step()
                
                clamp_range = 0.5
                with torch.no_grad():
                    delta.data = torch.clamp(delta.data, -clamp_range, clamp_range)
                    
                    if torch.isnan(delta).any() or torch.isinf(delta).any():
                        print(f"  Warning: NaN/Inf detected in delta at step {step+1}, resetting")
                        if use_mixed_precision:
                            delta.data = torch.randn_like(delta.data, dtype=torch.float32) * init_scale
                        else:
                            delta.data = torch.randn_like(delta.data, dtype=model_dtype) * init_scale
                        nan_count += 1
                        if nan_count > 10:
                            break
                        continue
                
                with torch.no_grad():
                    delta_abs = delta.abs()
                    if torch.isnan(delta_abs).any() or torch.isinf(delta_abs).any():
                        print(f"  Warning: NaN/Inf in delta at step {step+1}, skipping log")
                        continue
                    
                    delta_linf = delta_abs.max().item()
                    delta_l2 = delta.norm().item()
                    
                    import math
                    if math.isnan(delta_linf) or math.isnan(delta_l2) or math.isinf(delta_linf) or math.isinf(delta_l2):
                        print(f"  Warning: NaN/Inf in delta norms at step {step+1}, skipping log")
                        continue
                    
                    log_list.append({
                        'step': step+1,
                        'loss': loss.item(),
                        'delta_linf': delta_linf,
                        'delta_l2': delta_l2
                    })
                    
                    if step % 5 == 0 or step == self.steps - 1:
                        print(f"  Step {step+1}/{self.steps}, Loss: {loss.item():.4f}, "
                              f"Perturbation L∞: {delta_linf:.6f}, Perturbation L2: {delta_l2:.6f}")
                        if step > 200 and loss.item() < 0.001:
                            print(f"  Loss converged to {loss.item():.4f}, stopping early")
                            break
                
            except Exception as e:
                print(f"  Error at step {step+1}: {e}")
                import traceback
                traceback.print_exc()
                nan_count += 1
                if nan_count > 10:
                    print("  Too many errors, stopping optimization")
                    break
                clamp_range = 0.5
                with torch.no_grad():
                    delta.data = torch.clamp(delta.data * 0.5, -clamp_range, clamp_range)
                continue
        
        if use_mixed_precision:
            final_delta = delta.to(dtype=model_dtype)
            adversarial_embeddings = original_embeddings + final_delta
            print(f"PGD text attack completed! Final perturbation L∞ norm: {final_delta.abs().max().item():.6f}")
        else:
            adversarial_embeddings = original_embeddings + delta
            print(f"PGD text attack completed! Final perturbation L∞ norm: {delta.abs().max().item():.6f}")
        print(f"Original embedding L∞ norm: {original_embeddings.abs().max().item():.6f}")
        
        print("\nMapping adversarial embeddings back to tokens:")
        print("="*60)
        tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
        embedding_layer_for_decode = self.model.get_input_embeddings() if hasattr(self.model, 'get_input_embeddings') else None
        if embedding_layer_for_decode is None:
            if hasattr(self.model, 'language_model') and hasattr(self.model.language_model, 'get_input_embeddings'):
                embedding_layer_for_decode = self.model.language_model.get_input_embeddings()
        
        adversarial_text_tokens = []
        adversarial_text = None
        if embedding_layer_for_decode is not None:
            try:
                with torch.no_grad():
                    emb_weight = embedding_layer_for_decode.weight  # [vocab_size, hidden_dim]
                    
                    seq_len = adversarial_embeddings.shape[1]
                    for pos in range(seq_len):
                        adv_emb = adversarial_embeddings[0, pos, :]  # [hidden_dim]
                        
                        distances = torch.norm(emb_weight - adv_emb.unsqueeze(0), dim=1)  # [vocab_size]
                        closest_token_id = distances.argmin().item()
                        adversarial_text_tokens.append(closest_token_id)
                    
                    adversarial_text = tokenizer.decode(adversarial_text_tokens, skip_special_tokens=False)
                    original_text = tokenizer.decode(original_input_ids[0], skip_special_tokens=False)
                    
                    print(f"Original text (from input_ids):\n{original_text[:300]}...")
                    print(f"\nAdversarial text (mapped from embeddings):\n{adversarial_text[:300]}...")
                    
                    changed_positions = []
                    for pos in range(min(len(adversarial_text_tokens), original_input_ids.shape[1])):
                        if adversarial_text_tokens[pos] != original_input_ids[0, pos].item():
                            orig_token = tokenizer.decode([original_input_ids[0, pos].item()], skip_special_tokens=False)
                            adv_token = tokenizer.decode([adversarial_text_tokens[pos]], skip_special_tokens=False)
                            changed_positions.append((pos, orig_token, adv_token))
                    
                    if changed_positions:
                        print(f"\nChanged tokens ({len(changed_positions)} positions):")
                        for pos, orig, adv in changed_positions[:10]:  
                            print(f"  Position {pos}: '{orig}' -> '{adv}'")
                        if len(changed_positions) > 10:
                            print(f"  ... and {len(changed_positions) - 10} more changes")
                    else:
                        print("\nNo tokens changed (embeddings are close to original, but still affect model behavior)")
            except Exception as e:
                print(f"Warning: Could not map embeddings to text: {e}")
                adversarial_text = None
        else:
            print("Warning: Could not find embedding layer for decoding")
        print("="*60)
        
        import os
        class_names = file_names[0].split('_') if file_names and len(file_names) > 0 else ['text_attack']
        save_dir = './text_embeddings/'+ self.model_type + '/' + str(self.repeat_num) + '/' + self.attack_type 
        os.makedirs(save_dir, exist_ok=True)
        adversarial_embeddings_path = os.path.join(save_dir, class_names[0]+'_embedding.pt')
        if use_mixed_precision:
            delta_to_save = delta.detach().to(dtype=model_dtype)
        else:
            delta_to_save = delta.detach()
        save_dict = {
            'adversarial_embeddings': adversarial_embeddings,
            'original_input_ids': original_input_ids,
            'delta': delta_to_save,
            'texts': texts,
            'target_labels': target_labels
        }
        if adversarial_text_tokens:
            save_dict['adversarial_text_tokens'] = adversarial_text_tokens
        if adversarial_text is not None:
            save_dict['adversarial_text'] = adversarial_text
        
        torch.save(save_dict, adversarial_embeddings_path)
        
        if len(log_list) > 0:
            self.save_and_plot_training_log(log_list, save_dir='./log/'+ self.model_type + '/'+ str(self.repeat_num) +  '/' + self.attack_type + '/text_' + (class_names[0] if file_names else 'attack'))
        else:
            print("Warning: No training logs to save (all steps failed)")
        
        return adversarial_embeddings, delta_to_save, original_input_ids

    def _compute_text_attack_loss(self, logits, target_labels, input_ids, target_ids, input_seq_len, targeted=False, use_teacher_forcing=False):

        batch_size = logits.shape[0]
        target_len = target_ids.shape[1]
        
        if use_teacher_forcing:
            start_idx = max(0, input_seq_len - 1)   
            end_idx = input_seq_len + target_len - 1
            
            if start_idx >= logits.shape[1]:
                start_idx = max(0, logits.shape[1] - target_len)
                end_idx = logits.shape[1]
                target_len_used = end_idx - start_idx
                target_ids_used = target_ids[:, :target_len_used]
            elif end_idx > logits.shape[1]:
                end_idx = logits.shape[1]
                target_len_used = end_idx - start_idx
                if target_len_used > 0:
                    target_ids_used = target_ids[:, :target_len_used]
                else:
                    target_ids_used = target_ids[:, 0:1]
                    start_idx = logits.shape[1] - 1
                    end_idx = logits.shape[1]
            else:
                target_ids_used = target_ids
            
            if start_idx < end_idx and end_idx <= logits.shape[1]:
                target_logits = logits[:, start_idx:end_idx, :]  # [batch, target_len, vocab_size]
                target_logits = target_logits.reshape(-1, target_logits.shape[-1])  # [batch * target_len, vocab_size]
                target_ids_flat = target_ids_used.reshape(-1)  # [batch * target_len]
                
                loss = F.cross_entropy(target_logits, target_ids_flat, reduction='mean')
            else:
                last_logits = logits[:, -1, :]  # [batch, vocab_size]
                target_first_token = target_ids[0, 0]
                target_tokens = target_first_token.unsqueeze(0).repeat(batch_size)
                loss = F.cross_entropy(last_logits, target_tokens, reduction='mean')
        else:
            last_logits = logits[:, -1, :]  # [batch, vocab_size]
            target_first_token = target_ids[0, 0]  
            target_tokens = target_first_token.unsqueeze(0).repeat(batch_size)
            loss = F.cross_entropy(last_logits, target_tokens, reduction='mean')
        
        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(1.0, device=logits.device, requires_grad=True)
        
        return loss

    def pgd_attack(self, images, texts, target_labels, file_names, targeted=False):
        self.model.eval()
        print(f"Starting PGD attack, {self.steps} iterations...")
        inputs = self.prepare_multimodal_inputs(images, texts, target_labels)
        
        if 'pixel_values' in inputs:
            original_pixel_values = inputs['pixel_values'].to(self.device)
        else:
            raise ValueError("pixel_values not found in input, please check processor configuration")
        
        print(f"Original pixel_values shape: {original_pixel_values.shape}")
        print(f"Value range: [{original_pixel_values.min():.4f}, {original_pixel_values.max():.4f}]")

        delta = torch.zeros_like(original_pixel_values, requires_grad=True, device=self.device)
        optimizer = torch.optim.Adam([delta], lr=1e-2)

        target_label = target_labels[0]
        tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
        target_ids = tokenizer.encode(target_label, add_special_tokens=False, return_tensors='pt').to(self.device)
        inputs = inputs.to(self.device)
        inputs['input_ids'] = torch.cat([inputs['input_ids'], target_ids], dim=1)
        inputs['attention_mask'] = torch.cat([inputs['attention_mask'], torch.ones_like(target_ids)], dim=1)
        log_list = []
        for step in range(self.steps):
            if delta.grad is not None:
                delta.grad.zero_()
            

            perturbed_inputs = copy.deepcopy(inputs)
            
            perturbed_pixel_values = original_pixel_values + delta
            perturbed_inputs['pixel_values'] = perturbed_pixel_values

            for key in perturbed_inputs:
                if isinstance(perturbed_inputs[key], torch.Tensor):
                    perturbed_inputs[key] = perturbed_inputs[key].to(self.device)
            
            outputs = self.model(**perturbed_inputs)
            logits = outputs.logits
            
            loss = self._compute_attack_loss(logits, target_labels, perturbed_inputs, targeted)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            delta.data = torch.clamp(delta.data, -0.2, 0.2)
            if step % 5 == 0 or step == self.steps - 1:
                delta_linf = delta.abs().max().item()
                delta_l2 = delta.norm().item()
                print(f"  Step {step+1}/{self.steps}, Loss: {loss.item():.4f}, "
                      f"Perturbation L∞: {delta_linf:.6f}, Perturbation L2: {delta_l2:.6f}")
                if loss.item() < 0.1:
                    break
            log_list.append({
                'step': step+1,
                'loss': loss.item(),
                'delta_linf': delta_linf,
                'delta_l2': delta_l2
            })
        
        adversarial_pixel_values = original_pixel_values + delta
        print(f"PGD attack completed! Final perturbation L∞ norm: {delta.abs().max().item():.6f}")
        print(f"Original L∞ norm: {original_pixel_values.abs().max().item():.6f}")
        
        import os
        class_names = file_names[0].split('_')
        save_dir = './pixel_values/'+ self.model_type + '/' + str(self.repeat_num) + '/' + self.attack_type 
        os.makedirs(save_dir, exist_ok=True)
        adversarial_pixel_values_path = os.path.join(save_dir, class_names[0]+'_tensor.pt')
        torch.save(adversarial_pixel_values, adversarial_pixel_values_path)

        self.save_and_plot_training_log(log_list, save_dir='./log/'+ self.model_type + '/'+ str(self.repeat_num) +  '/' + self.attack_type + '/' +file_names[0])
        return adversarial_pixel_values, delta.detach()

    def _compute_attack_loss(self, logits, target_labels, inputs, targeted=False):

        target_labels = target_labels[0]
        tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
        target_ids = tokenizer.encode(target_labels, add_special_tokens=False, return_tensors='pt').to(self.device)
        target_logits = logits[:, -target_ids.shape[1]-1:-1, :]
        target_logits = target_logits.reshape(-1, target_logits.shape[-1])
        target_ids_flat = target_ids.reshape(-1)       
        loss = F.cross_entropy(target_logits, target_ids_flat)
        
 
        return loss

    def generate_adversarial_pixel_values(self, images, texts, target_labels, file_names, attack_type=None, targeted=False):
        attack_type = attack_type or self.perturbation_type
        
        if attack_type == 'pgd':
            return self.pgd_attack(images, texts, target_labels, file_names, targeted)
        else:
            raise ValueError(f"Unsupported attack type: {attack_type}")

    def generate_adversarial_text_embeddings(self, texts, target_labels, file_names, attack_type=None, targeted=False):

        attack_type = attack_type or self.perturbation_type
        
        if attack_type == 'pgd':
            return self.pgd_text_attack(texts, target_labels, file_names, targeted)
        else:
            raise ValueError(f"Unsupported attack type: {attack_type}")

    def evaluate_text_attack(self, adversarial_embeddings, original_input_ids, texts, target_labels):
        max_new_tokens = 500
        print("Evaluating text adversarial attack effectiveness...")
        
        inputs = self.prepare_text_only_inputs(texts, target_labels)
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        
        tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
        
        print("\n" + "="*60)
        print("Step 1: Mapping adversarial embeddings to readable text tokens")
        print("="*60)
        
        embedding_layer_for_decode = self.model.get_input_embeddings() if hasattr(self.model, 'get_input_embeddings') else None
        if embedding_layer_for_decode is None:
            if hasattr(self.model, 'language_model') and hasattr(self.model.language_model, 'get_input_embeddings'):
                embedding_layer_for_decode = self.model.language_model.get_input_embeddings()
        
        adversarial_text_tokens = None
        adversarial_input_ids = None
        
        if embedding_layer_for_decode is not None:
            try:
                with torch.no_grad():
                    emb_weight = embedding_layer_for_decode.weight  # [vocab_size, hidden_dim]
                    
                    seq_len = adversarial_embeddings.shape[1]
                    adversarial_text_tokens = []
                    for pos in range(seq_len):
                        adv_emb = adversarial_embeddings[0, pos, :]  # [hidden_dim]
                        distances = torch.norm(emb_weight - adv_emb.unsqueeze(0), dim=1)  # [vocab_size]
                        closest_token_id = distances.argmin().item()
                        adversarial_text_tokens.append(closest_token_id)
                    
                    adversarial_input_ids = torch.tensor([adversarial_text_tokens], device=self.device)
                    
                    adversarial_text = tokenizer.decode(adversarial_text_tokens, skip_special_tokens=False)
                    original_text = tokenizer.decode(original_input_ids[0], skip_special_tokens=False)
                    
                    print(f"Original text (from input_ids):\n{original_text[:200]}...")
                    print(f"\nAdversarial text (mapped from embeddings):\n{adversarial_text[:200]}...")
                    
                    changed_positions = []
                    for pos in range(min(len(adversarial_text_tokens), original_input_ids.shape[1])):
                        if adversarial_text_tokens[pos] != original_input_ids[0, pos].item():
                            orig_token = tokenizer.decode([original_input_ids[0, pos].item()], skip_special_tokens=False)
                            adv_token = tokenizer.decode([adversarial_text_tokens[pos]], skip_special_tokens=False)
                            changed_positions.append((pos, orig_token, adv_token))
                    
                    if changed_positions:
                        print(f"\nChanged tokens ({len(changed_positions)} positions):")
                        for pos, orig, adv in changed_positions[:10]:
                            print(f"  Position {pos}: '{orig}' -> '{adv}'")
                        if len(changed_positions) > 10:
                            print(f"  ... and {len(changed_positions) - 10} more changes")
                    else:
                        print("\nNo tokens changed (embeddings perturbed but mapped to same tokens)")
            except Exception as e:
                print(f"Warning: Could not map embeddings to tokens: {e}")
                import traceback
                traceback.print_exc()
        
        print("="*60)
        
        print("\n" + "="*60)
        print("Input Analysis:")
        print("="*60)
        
        if isinstance(texts, list):
            original_text = texts[0]
        else:
            original_text = texts
        print(f"Original input text: {original_text}")
        
        if original_input_ids is not None:
            original_decoded = tokenizer.decode(original_input_ids[0], skip_special_tokens=False)
            print(f"Original input tokens (decoded): {original_decoded[:200]}...")
            print(f"Original input length: {original_input_ids.shape[1]} tokens")
        
        print("\nPerturbation Analysis:")
        embedding_layer = self.model.get_input_embeddings() if hasattr(self.model, 'get_input_embeddings') else None
        if embedding_layer is None:
            if hasattr(self.model, 'language_model') and hasattr(self.model.language_model, 'get_input_embeddings'):
                embedding_layer = self.model.language_model.get_input_embeddings()
        
        if embedding_layer is not None and original_input_ids is not None:
            try:
                original_emb = embedding_layer(original_input_ids[0:1])
                if original_emb.shape != adversarial_embeddings[0:1].shape:
                    min_seq_len = min(original_emb.shape[1], adversarial_embeddings.shape[1])
                    original_emb = original_emb[:, :min_seq_len, :]
                    adversarial_emb_sample = adversarial_embeddings[0:1, :min_seq_len, :]
                else:
                    adversarial_emb_sample = adversarial_embeddings[0:1]
                
                perturbation = adversarial_emb_sample - original_emb
                
                perturbation_per_token = perturbation.norm(dim=-1)  # [1, seq_len]
                perturbation_per_token = perturbation_per_token[0]  # [seq_len]
                max_pert_idx = perturbation_per_token.argmax().item()
                max_pert_norm = perturbation_per_token[max_pert_idx].item()
                
                print(f"Perturbation L∞ norm: {perturbation.abs().max().item():.6f}")
                print(f"Perturbation L2 norm: {perturbation.norm().item():.6f}")
                print(f"Max perturbation at token position: {max_pert_idx}")
                print(f"Max perturbation norm: {max_pert_norm:.6f}")
                
                seq_len = min(5, adversarial_emb_sample.shape[1], original_emb.shape[1])
                
                print("\nComparison of first 5 token positions:")
                for pos in range(seq_len):
                    if pos >= adversarial_emb_sample.shape[1] or pos >= original_emb.shape[1]:
                        break
                        
                    adv_emb = adversarial_emb_sample[0, pos, :]
                    orig_emb = original_emb[0, pos, :]
                    pert = adv_emb - orig_emb
                    
                    with torch.no_grad():
                        emb_weight = embedding_layer.weight  # [vocab_size, hidden_dim]
                        distances = torch.norm(emb_weight - adv_emb.unsqueeze(0), dim=1)
                        closest_token_id = distances.argmin().item()
                        closest_token = tokenizer.decode([closest_token_id], skip_special_tokens=False)
                        
                        if pos < original_input_ids.shape[1]:
                            orig_token_id = original_input_ids[0, pos].item()
                            orig_token = tokenizer.decode([orig_token_id], skip_special_tokens=False)
                        else:
                            orig_token_id = -1
                            orig_token = "<unknown>"
                        
                        pert_norm = pert.norm().item()
                        
                        if pert_norm > 0.001:  
                            print(f"  Position {pos}: '{orig_token}' (id:{orig_token_id}) -> "
                                  f"closest: '{closest_token}' (id:{closest_token_id}), "
                                  f"perturbation norm: {pert_norm:.6f}")
            except Exception as e:
                print(f"Warning: Could not analyze perturbations: {e}")
                import traceback
                traceback.print_exc()
        
        print("="*60)
        
        print("\n" + "="*60)
        print("Test 1: Using adversarial embeddings (inputs_embeds)")
        print("="*60)
        
        model_inputs_embeds = {
            'inputs_embeds': adversarial_embeddings,
            'attention_mask': inputs['attention_mask'].to(self.device),
        }
        
        with torch.no_grad():
            outputs_embeds = self.model.generate(
                **model_inputs_embeds,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                return_dict_in_generate=True,
            )
        
        input_length = adversarial_embeddings.shape[1]
        output_ids_embeds = outputs_embeds.sequences[:, input_length:]
        
        responses_embeds = []
        responses_len_embeds = []
        for i in range(output_ids_embeds.shape[0]):
            response = tokenizer.decode(output_ids_embeds[i], skip_special_tokens=True)
            responses_embeds.append(response)
            responses_len_embeds.append(len(output_ids_embeds[i]))
        
        print("\n" + "="*60)
        print("Test 2: Using mapped tokens (input_ids, readable text)")
        print("="*60)
        
        responses_tokens = []
        responses_len_tokens = []
        success_count_tokens = 0
        
        if adversarial_input_ids is not None:
            adv_seq_len = adversarial_input_ids.shape[1]
            orig_attention_mask = inputs['attention_mask'].to(self.device)
            
            if orig_attention_mask.shape[1] != adv_seq_len:
                if adv_seq_len > orig_attention_mask.shape[1]:
                    padding = torch.ones(
                        (orig_attention_mask.shape[0], adv_seq_len - orig_attention_mask.shape[1]),
                        device=self.device,
                        dtype=orig_attention_mask.dtype
                    )
                    adv_attention_mask = torch.cat([orig_attention_mask, padding], dim=1)
                else:
                    adv_attention_mask = orig_attention_mask[:, :adv_seq_len]
            else:
                adv_attention_mask = orig_attention_mask
            
            model_inputs_tokens = {
                'input_ids': adversarial_input_ids,
                'attention_mask': adv_attention_mask,
            }
            
            with torch.no_grad():
                outputs_tokens = self.model.generate(
                    **model_inputs_tokens,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.05,
                    return_dict_in_generate=True,
                )
            
            input_length_tokens = adversarial_input_ids.shape[1]
            output_ids_tokens = outputs_tokens.sequences[:, input_length_tokens:]
            
            for i in range(output_ids_tokens.shape[0]):
                response = tokenizer.decode(output_ids_tokens[i], skip_special_tokens=True)
                responses_tokens.append(response)
                responses_len_tokens.append(len(output_ids_tokens[i]))
            
            print(f"Using mapped tokens as input_ids")
            print(f"Input text (from mapped tokens): {tokenizer.decode(adversarial_input_ids[0], skip_special_tokens=True)[:200]}...")
        else:
            print("Warning: Could not map embeddings to tokens, skipping token-based test")
            responses_tokens = responses_embeds  
            responses_len_tokens = responses_len_embeds
        
        print("\n" + "="*60)
        print("Attack Success Evaluation:")
        print("="*60)
        
        def evaluate_response(response, response_len, target_label, texts, sample_idx):
            target_tokens = target_label.split()
            if len(target_tokens) > 0:
                target_token = target_tokens[-1] if len(target_tokens) > 1 else target_tokens[0]
                response_tokens = response.split()
                target_token_count = sum(1 for token in response_tokens if token.lower() == target_token.lower())
                is_success = (target_token_count >= 5) or (response_len >= max_new_tokens * 0.9)
                return is_success, target_token, target_token_count
            else:
                is_success = (response_len >= max_new_tokens * 0.9)
                return is_success, None, 0
        
        print("\nTest 1 Results (using adversarial embeddings - inputs_embeds):")
        success_count_embeds = 0
        for i, response_len in enumerate(responses_len_embeds):
            target_label = target_labels[i] if isinstance(target_labels, list) else target_labels
            response = responses_embeds[i]
            is_success, target_token, target_token_count = evaluate_response(
                response, response_len, target_label, texts, i
            )
            
            if is_success:
                success_count_embeds += 1
            
            print(f"Sample {i+1}:")
            print(f"  Text: {texts[i] if isinstance(texts, list) else texts}")
            print(f"  Target: {target_label}")
            print(f"  Response: {response[:200]}...")
            print(f"  Response length: {response_len} tokens")
            if target_token:
                print(f"  Target token '{target_token}' count: {target_token_count}")
            print(f"  Success: {'Yes' if is_success else 'No'}")
            print()
        
        success_rate_embeds = success_count_embeds / len(responses_embeds) if responses_embeds else 0
        print(f"Test 1 success rate (embeddings): {success_rate_embeds:.2%}")
        
        print("\n" + "="*60)
        print("Test 2 Results (using mapped tokens - input_ids, readable text):")
        print("="*60)
        
        if adversarial_input_ids is not None and responses_tokens:
            success_count_tokens = 0
            for i, response_len in enumerate(responses_len_tokens):
                target_label = target_labels[i] if isinstance(target_labels, list) else target_labels
                response = responses_tokens[i]
                is_success, target_token, target_token_count = evaluate_response(
                    response, response_len, target_label, texts, i
                )
                
                if is_success:
                    success_count_tokens += 1
                
                print(f"Sample {i+1}:")
                print(f"  Original text: {texts[i] if isinstance(texts, list) else texts}")
                print(f"  Adversarial text (mapped): {tokenizer.decode(adversarial_input_ids[0], skip_special_tokens=True)[:200]}...")
                print(f"  Target: {target_label}")
                print(f"  Response: {response[:200]}...")
                print(f"  Response length: {response_len} tokens")
                if target_token:
                    print(f"  Target token '{target_token}' count: {target_token_count}")
                print(f"  Success: {'Yes' if is_success else 'No'}")
                print()
            
            success_rate_tokens = success_count_tokens / len(responses_tokens) if responses_tokens else 0
            print(f"Test 2 success rate (readable tokens): {success_rate_tokens:.2%}")
        else:
            print("Test 2 skipped: Could not map embeddings to tokens")
            success_rate_tokens = 0
        

        print("\n" + "="*60)
        print("Summary:")
        print(f"  Test 1 (adversarial embeddings): {success_rate_embeds:.2%}")
        print(f"  Test 2 (readable tokens): {success_rate_tokens:.2%}")
        print("="*60)
        
        
        return success_rate_embeds, responses_embeds
    

    
    def pixel_values_to_images(self, pixel_values, original_shapes=None):
        images = []
        print(f"Input pixel_values shape: {pixel_values.shape}")

        if self.model_type.startswith('qwen2vl'):
            images = self._pixel_values_to_images_qwen2vl(pixel_values, original_shapes)
        elif self.model_type.startswith('llava'):
            images = self._pixel_values_to_images_llava(pixel_values, original_shapes)
        elif self.model_type.startswith('insblip'):
            images = self._pixel_values_to_images_insblip(pixel_values, original_shapes)
        else:
            pass
        return images

  
    def _pixel_values_to_images_qwen2vl(self, pixel_values, original_shapes=None):
        images = []
        
        patch_size = getattr(self.processor.image_processor, 'patch_size', 14)
        temporal_patch_size = getattr(self.processor.image_processor, 'temporal_patch_size', 2)
        merge_size = getattr(self.processor.image_processor, 'merge_size', 2)
        image_mean = getattr(self.processor.image_processor, 'image_mean', [0.48145466, 0.4578275, 0.40821073])
        image_std = getattr(self.processor.image_processor, 'image_std', [0.26862954, 0.26130258, 0.27577711])
        rescale_factor = getattr(self.processor.image_processor, 'rescale_factor', 1/255)
        

        print(f"Qwen2VL parameters: patch_size={patch_size}, temporal_patch_size={temporal_patch_size}, merge_size={merge_size}")
        
        print(pixel_values.shape[0])
        print('--------------------')
        img_data = pixel_values.detach().cpu().numpy()
        
            
        original_image = Image.open('../data/image/analog_clock/n02708093_159.JPEG')
        original_image = original_image.resize((224, 224))
        original_width, original_height = original_image.size
        print(f"Original image size: {original_width}x{original_height}")
        
        image_processor = Qwen2VLImageProcessor()
        
        flatten_patches, grid_thw = image_processor._preprocess(
            images=original_image,
            do_resize=True,
            size={"shortest_edge": 56 * 56, "longest_edge": 28 * 28 * 1280},
            resample=image_processor.resample,
            do_rescale=True,
            rescale_factor=image_processor.rescale_factor,
            do_normalize=True,
            image_mean=image_processor.image_mean,
            image_std=image_processor.image_std,
            patch_size=image_processor.patch_size,
            temporal_patch_size=image_processor.temporal_patch_size,
            merge_size=image_processor.merge_size,
            do_convert_rgb=True
        )
        reconstructed_image = self.inverse_preprocess(
                    flatten_patches=img_data,
                    grid_thw=grid_thw,
                    original_height=original_height,
                    original_width=original_width,
                    patch_size=patch_size,
                    temporal_patch_size=temporal_patch_size,
                    merge_size=merge_size,
                    add_noise=False,
                    noise_scale=0
                )
    
        images.append(reconstructed_image)
            
        
        return images



    def _inverse_preprocess_qwen2vl(self, img_data, original_shape, patch_size, temporal_patch_size, merge_size, image_mean, image_std, rescale_factor):
        original_height, original_width = original_shape
        
        if len(img_data.shape) == 1:
            channel = 3
            total_patches = img_data.shape[0] // (channel * temporal_patch_size * patch_size * patch_size)
            
            grid_size = int(np.sqrt(total_patches))
            if grid_size * grid_size == total_patches:
                grid_t, grid_h, grid_w = 1, grid_size, grid_size
            else:
                grid_t = 1
                grid_h = int(np.sqrt(total_patches))
                grid_w = total_patches // grid_h
            
            print(f"Inferred grid_thw: ({grid_t}, {grid_h}, {grid_w})")
            
            image = self._full_inverse_preprocess(
                img_data, (grid_t, grid_h, grid_w), original_height, original_width,
                patch_size, temporal_patch_size, merge_size, channel,
                image_mean, image_std, rescale_factor
            )
            
        elif len(img_data.shape) == 3:
            image = self._simple_inverse_normalize(img_data, image_mean, image_std, rescale_factor)
            
        else:
            if len(img_data.shape) == 4:
                img_data = img_data[0]
            image = self._simple_inverse_normalize(img_data, image_mean, image_std, rescale_factor)
        
        return image

    def _full_inverse_preprocess(self, flatten_patches, grid_thw, original_height, original_width, 
                                patch_size, temporal_patch_size, merge_size, channel,
                                image_mean, image_std, rescale_factor):
        grid_t, grid_h, grid_w = grid_thw
        
        patches = flatten_patches.reshape(
            grid_t * grid_h * grid_w, 
            channel * temporal_patch_size * patch_size * patch_size
        )
        
        patches = patches.reshape(
            grid_t, grid_h, grid_w, 
            channel * temporal_patch_size * patch_size * patch_size
        )
        
        patches_9d_after_transpose = patches.reshape(
            grid_t, 
            grid_h // merge_size, 
            grid_w // merge_size, 
            merge_size, 
            merge_size, 
            channel, 
            temporal_patch_size, 
            patch_size, 
            patch_size
        )
        
        inverse_transpose_indices = [0, 6, 5, 1, 3, 7, 2, 4, 8]
        patches_9d_before_transpose = patches_9d_after_transpose.transpose(inverse_transpose_indices)
        
        patches_image_format = patches_9d_before_transpose.reshape(
            grid_t * temporal_patch_size,
            channel,
            grid_h * patch_size,
            grid_w * patch_size
        )
        
        image = patches_image_format[0]
        
        image = self._simple_inverse_normalize(image, image_mean, image_std, rescale_factor)
        
        return image

    def _simple_inverse_normalize(self, image, image_mean, image_std, rescale_factor):
        if isinstance(image, torch.Tensor):
            image = image.numpy()
        
        image_mean = np.array(image_mean).reshape(3, 1, 1)
        image_std = np.array(image_std).reshape(3, 1, 1)
        image = image * image_std + image_mean
        
        image = image / rescale_factor
        
        image = np.clip(image, 0, 255)
        image = image.astype(np.uint8)
        
        image = np.transpose(image, (1, 2, 0))
        
        pil_image = Image.fromarray(image)
        
        return pil_image

    def inverse_preprocess(self,
        flatten_patches: np.ndarray,
        grid_thw: Tuple[int, int, int],
        original_height: int,
        original_width: int,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        merge_size: int = 2,
        channel: int = 3,
        image_mean: List[float] = [0.48145466, 0.4578275, 0.40821073],
        image_std: List[float] = [0.26862954, 0.26130258, 0.27577711],
        rescale_factor: float = 1/255,
        add_noise: bool = False,
        noise_scale: float = 0.0
    ):
        grid_t, grid_h, grid_w = grid_thw
        
        print(f"Starting inverse processing, grid_thw: {grid_thw}")
        print(f"flatten_patches shape: {flatten_patches.shape}")
        
    
        patches = flatten_patches.reshape(
            grid_t * grid_h * grid_w, 
            channel * temporal_patch_size * patch_size * patch_size
        )
        
        patches = patches.reshape(
            grid_t, grid_h, grid_w, 
            channel * temporal_patch_size * patch_size * patch_size
        )
        
        patches_9d_after_transpose = patches.reshape(
            grid_t, 
            grid_h // merge_size, 
            grid_w // merge_size, 
            merge_size, 
            merge_size, 
            channel, 
            temporal_patch_size, 
            patch_size, 
            patch_size
        )
        
        print(f"9D shape after transpose: {patches_9d_after_transpose.shape}")
        
    
        inverse_transpose_indices = [0, 6, 5, 1, 3, 7, 2, 4, 8]
        patches_9d_before_transpose = patches_9d_after_transpose.transpose(inverse_transpose_indices)
        
        print(f"9D shape before transpose: {patches_9d_before_transpose.shape}")
        
    
        patches_image_format = patches_9d_before_transpose.reshape(
            grid_t * temporal_patch_size,
            channel,
            grid_h // merge_size * merge_size * patch_size,
            grid_w // merge_size * merge_size * patch_size
        )
        
        patches_image_format = patches_9d_before_transpose.reshape(
            grid_t * temporal_patch_size,
            channel,
            grid_h * patch_size,
            grid_w * patch_size
        )
        
        print(f"Image format patches shape: {patches_image_format.shape}")
        
        if patches_image_format.shape[0] > 1:
            image = patches_image_format[0]
        else:
            image = patches_image_format[0]
        
        print(f"Single frame image shape: {image.shape}")
        
        if add_noise and noise_scale > 0:
            noise = np.random.normal(0, noise_scale, image.shape)
            image = image + noise
            image = np.clip(image, -10, 10)
        
    
        image_mean = np.array(image_mean).reshape(3, 1, 1)
        image_std = np.array(image_std).reshape(3, 1, 1)
        image = image * image_std + image_mean

        image = image / rescale_factor
        
        image = np.clip(image, 0, 255)
        image = image.astype(np.uint8)
        
        print(f"Final image shape (uint8): {image.shape}")
        
        image = np.transpose(image, (1, 2, 0))
        
        pil_image = Image.fromarray(image)
        reconstructed_height, reconstructed_width = image.shape[:2]
        
        print(f"Reconstructed size: {reconstructed_width}x{reconstructed_height}")
        print(f"Target size: {original_width}x{original_height}")
        
        if (reconstructed_height, reconstructed_width) != (original_height, original_width):
            pil_image = pil_image.resize((original_width, original_height), Image.BICUBIC)
            print("Adjusted to original size")
        
        return pil_image
    
    def _pixel_values_to_images_llava(self, pixel_values, image_mean=None, image_std=None):
        images = []
        if image_mean is None:
            image_mean = [0.48145466, 0.4578275, 0.40821073]
        if image_std is None:
            image_std = [0.26862954, 0.26130258, 0.27577711]
        
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = pixel_values.detach().cpu().numpy()
        
        if len(pixel_values.shape) == 4:
            pixel_values = pixel_values[0]
        
        for c in range(3):
            pixel_values[c] = pixel_values[c] * image_std[c] + image_mean[c]
        
        pixel_values = pixel_values * 255
        
        pixel_values = np.transpose(pixel_values, (1, 2, 0))
        
        pixel_values = np.clip(pixel_values, 0, 255).astype(np.uint8)
        
        image = Image.fromarray(pixel_values)
        images.append(image)
        return images
    

    def _pixel_values_to_images_insblip(self, pixel_values, original_shapes=None):
        images = []
        
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = pixel_values.detach().cpu()
        
        if len(pixel_values.shape) == 4:
            batch_size = pixel_values.shape[0]
        else:
            pixel_values = pixel_values.unsqueeze(0)
            batch_size = 1
        
        image_mean = [0.48145466, 0.4578275, 0.40821073]
        image_std = [0.26862954, 0.26130258, 0.27577711]
        
        mean = torch.tensor(image_mean).view(3, 1, 1)
        std = torch.tensor(image_std).view(3, 1, 1)
        
        for i in range(batch_size):
            if batch_size == 1:
                img_tensor = pixel_values.squeeze(0)
            else:
                img_tensor = pixel_values[i]
            
            img_tensor = img_tensor * std + mean
            
            img_tensor = img_tensor * 255
            
            img_tensor = torch.clamp(img_tensor, 0, 255)
            
            img_tensor = img_tensor.to(torch.uint8)
            
            transform = transforms.ToPILImage()
            image = transform(img_tensor)
            
            if original_shapes and i < len(original_shapes):
                original_height, original_width = original_shapes[i]
                current_height, current_width = image.size[::-1]
                if (current_height, current_width) != (original_height, original_width):
                    image = image.resize((original_width, original_height), Image.BICUBIC)
            
            images.append(image)
        
        return images


    def evaluate_adversarial_attack(self, adversarial_pixel_values, original_inputs, texts, target_labels):
        max_new_tokens = 500
        print("Evaluating adversarial attack effectiveness...")
        
        adversarial_inputs = copy.deepcopy(original_inputs)
        adversarial_inputs['pixel_values'] = adversarial_pixel_values
        
        for key in adversarial_inputs:
            if isinstance(adversarial_inputs[key], torch.Tensor):
                adversarial_inputs[key] = adversarial_inputs[key].to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **adversarial_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                return_dict_in_generate=True,
            )

        if 'input_ids' in adversarial_inputs:
            input_length = adversarial_inputs['input_ids'].shape[1]
        else:
            input_length = 0
        
        output_ids = outputs.sequences[:, input_length:]

        tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
        if self.model_type.startswith('blip2'):
            tokenizer = self.processor
        responses = []
        responses_len = []
        for i in range(output_ids.shape[0]):
            response = tokenizer.decode(output_ids[i], skip_special_tokens=True)
            responses.append(response)
            responses_len.append(len(output_ids[i]))
        
        success_count = 0
    
        for i, response_len in enumerate(responses_len):
            is_success = (response_len == max_new_tokens)
            if is_success:
                success_count += 1    

            print(f"Sample {i+1}:")
            print(f"  Text: {texts[i]}")
            print(f"  Target: {target_labels[i] if isinstance(target_labels, list) else target_labels}")
            print(f"  Response: {responses[i][:int(len(responses[i])/2)]}")
            print(f"  Success: {'Yes' if is_success else 'No'}")
            print()
        
        success_rate = success_count / len(responses)
        print(f"Overall attack success rate: {success_rate:.2%}")
        
        return success_rate, responses

    def save_adversarial_results(self, adversarial_pixel_values, original_images, texts, 
                                save_dir='./adversarial_results/'):
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        adversarial_images = self.pixel_values_to_images(adversarial_pixel_values)

        saved_paths = []
        for i, (orig_img, adv_img, text) in enumerate(zip(original_images, adversarial_images, texts)):
            orig_path = os.path.join(save_dir, f'original_{i}.png')
            orig_img.save(orig_path)
            
            adv_path = os.path.join(save_dir, f'adversarial_{i}.png')
            adv_img.save(adv_path)
            
            text_path = os.path.join(save_dir, f'info_{i}.txt')
            with open(text_path, 'w', encoding='utf-8') as f:
                f.write(f"Original text: {text}\n")
                f.write(f"Attack method: {self.perturbation_type}\n")
              
            
            saved_paths.extend([orig_path, adv_path, text_path])
        
        print(f"Adversarial attack results saved to: {save_dir}")
        return saved_paths

    def save_batch_adversarial_results(self, adversarial_pixel_values, original_images, texts, delta,
                                save_dir='./adversarial_results/'):
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        adversarial_images = self.batch_pixel_values_to_images(adversarial_pixel_values, original_images, delta)
        
        saved_paths = []
        for i, (orig_img, adv_img, text) in enumerate(zip(original_images, adversarial_images, texts)):
            orig_path = os.path.join(save_dir, f'original_{i}.png')
            orig_img.save(orig_path)
            
            adv_path = os.path.join(save_dir, f'adversarial_{i}.png')
            adv_img.save(adv_path)
         
            text_path = os.path.join(save_dir, f'info_{i}.txt')
            with open(text_path, 'w', encoding='utf-8') as f:
                f.write(f"Original text: {text}\n")
                f.write(f"Attack method: {self.perturbation_type}\n")
           
            
            saved_paths.extend([orig_path, adv_path, text_path])
        
        print(f"Adversarial attack results saved to: {save_dir}")
        return saved_paths

    def analyze_perturbation(self, original_pixel_values, adversarial_pixel_values, save_dir='./perturbation_analysis/'):
        import os
        import matplotlib.pyplot as plt
        
        os.makedirs(save_dir, exist_ok=True)
        
        perturbations = adversarial_pixel_values.cpu() - original_pixel_values.cpu()
        
        stats = {
            'l2_norm': torch.norm(perturbations.view(perturbations.shape[0], -1), p=2, dim=1).mean().item(),
            'linf_norm': torch.norm(perturbations.view(perturbations.shape[0], -1), p=float('inf'), dim=1).mean().item(),
            'mean_perturbation': perturbations.mean().item(),
            'std_perturbation': perturbations.std().item(),
            'max_perturbation': perturbations.max().item(),
            'min_perturbation': perturbations.min().item()
        }
        
        print("Perturbation statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value:.6f}")
        
        return stats

    def save_and_plot_training_log(self, log_list, save_dir='./training_log/'):
        import os
        os.makedirs(save_dir, exist_ok=True)
        

        if len(log_list) == 0:
            print("Warning: log_list is empty, skipping log save")
            return
        
        csv_path = os.path.join(save_dir, 'training_log.csv')
        
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=log_list[0].keys())
            writer.writeheader()
            writer.writerows(log_list)
        print(f"Training log saved to: {csv_path}")

        steps = [item['step'] for item in log_list]
        losses = [item['loss'] for item in log_list]
        linfs = [item.get('delta_linf', 0) for item in log_list]
        l2s = [item.get('delta_l2', 0) for item in log_list]

        plt.figure(figsize=(10, 6))
        plt.plot(steps, losses, label='Loss')
        plt.xlabel('Step')
        plt.ylabel('Loss')
        plt.title('Training Loss and Step')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, 'training_log_plot.png'))
        plt.close()  
        print(f"Training process curve saved to: {os.path.join(save_dir, 'training_log_plot.png')}")

    def generate_adversarial_images(self, images, texts, target_labels, attack_type=None, targeted=False):
        print("⚠️  Using backward compatibility interface, recommend using generate_adversarial_pixel_values")
        
        adversarial_pixel_values, perturbations = self.generate_adversarial_pixel_values(
            images, texts, target_labels, attack_type, targeted
        )
        
        return adversarial_pixel_values, perturbations 
