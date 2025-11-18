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
        
        #  新增：构建 round-trip-stable token 集
        self._build_roundtrip_token_set()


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

    def _is_ascii(self, text: str) -> bool:
        try:
            text.encode("ascii")
            return True
        except UnicodeEncodeError:
            return False

    def _build_roundtrip_token_set(self, max_tokens: int = None):
        tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
        tok_vocab_size = tokenizer.vocab_size
        if max_tokens is not None:
            tok_vocab_size = min(tok_vocab_size, max_tokens)
        rts_ids = []
        for i in range(tok_vocab_size):
            s = tokenizer.decode([i], skip_special_tokens=False)
            if s is None or len(s) == 0:
                continue
            if not self._is_ascii(s):
                continue
            ids_back = tokenizer.encode(s, add_special_tokens=False)
            if len(ids_back) == 1 and ids_back[0] == i:
                rts_ids.append(i)
        if len(rts_ids) == 0:
            raise RuntimeError("No round-trip-stable tokens found, please check tokenizer!")
        self.rts_token_ids = torch.tensor(rts_ids, dtype=torch.long, device=self.device)
 
        embedding_layer = self.model.get_input_embeddings() if hasattr(self.model, 'get_input_embeddings') else None
        if embedding_layer is None and hasattr(self.model, 'language_model') and hasattr(self.model.language_model, 'get_input_embeddings'):
            embedding_layer = self.model.language_model.get_input_embeddings()
        if embedding_layer is None:
            raise ValueError("Cannot find embedding layer when building RTS set")
        with torch.no_grad():
            self.rts_emb_weight = embedding_layer.weight[self.rts_token_ids].to(self.device)
 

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


    def _compute_readability_loss(self, perturbed_embeddings, embedding_layer, original_input_ids=None, temperature=0.1, exclude_original=True):
        """
        Compute readability loss: encourage perturbed embeddings to be close to valid token embeddings.
        If exclude_original=True, encourage proximity to tokens OTHER than original tokens.
        
        Args:
            perturbed_embeddings: [batch, seq_len, hidden_dim]
            embedding_layer: embedding layer with weight [vocab_size, hidden_dim]
            original_input_ids: [batch, seq_len] - original token IDs to exclude if exclude_original=True
            temperature: temperature for softmax (lower = sharper distribution)
            exclude_original: if True, mask out original tokens to encourage different tokens
        
        Returns:
            readability_loss: scalar tensor
        """
        emb_weight = embedding_layer.weight  # [vocab_size, hidden_dim]
        batch_size, seq_len, hidden_dim = perturbed_embeddings.shape
        
        # Flatten to [batch * seq_len, hidden_dim]
        perturbed_flat = perturbed_embeddings.reshape(-1, hidden_dim)  # [batch * seq_len, hidden_dim]
        
        # Compute distances to all token embeddings
        distances = torch.cdist(perturbed_flat, emb_weight, p=2)  # [batch * seq_len, vocab_size]
        
        # Mask out original tokens if exclude_original is True
        if exclude_original and original_input_ids is not None:
            original_flat_ids = original_input_ids.reshape(-1)  # [batch * seq_len]
            vocab_size = emb_weight.shape[0]
            # Create mask: 1 for non-original tokens, 0 for original tokens
            # Ensure mask has same dtype as distances for compatibility
            mask = torch.ones((batch_size * seq_len, vocab_size), device=distances.device, dtype=distances.dtype)
            mask.scatter_(1, original_flat_ids.unsqueeze(1), 0.0)  # Set original token positions to 0
            # Apply penalty to original tokens so they're not selected
            # Balance: large enough to avoid original tokens, but not so large that it forces random characters
            # The readability_loss will help ensure selected tokens are still reasonable
            distances = distances + (1 - mask) * 1000.0  # Large penalty for original tokens, but not extreme
        
        # Use softmax with temperature to get soft assignment
        logits = -distances / temperature  # [batch * seq_len, vocab_size]
        soft_assign = F.softmax(logits, dim=-1)  # [batch * seq_len, vocab_size]
        
        # Ensure dtype compatibility: convert soft_assign to match emb_weight dtype
        soft_assign = soft_assign.to(dtype=emb_weight.dtype)
        
        # Compute weighted average of token embeddings
        soft_token_embeddings = torch.matmul(soft_assign, emb_weight)  # [batch * seq_len, hidden_dim]
        
        # Loss: distance between perturbed embeddings and soft token embeddings
        readability_loss = F.mse_loss(perturbed_flat, soft_token_embeddings, reduction='mean')
        
        return readability_loss
    
    def _compute_difference_loss(self, perturbed_embeddings, original_input_ids, embedding_layer, temperature=0.1):
        """
        Compute difference loss: encourage decoded tokens to be different from original tokens.
        
        Args:
            perturbed_embeddings: [batch, seq_len, hidden_dim]
            original_input_ids: [batch, seq_len]
            embedding_layer: embedding layer with weight [vocab_size, hidden_dim]
            temperature: temperature for softmax
        
        Returns:
            difference_loss: scalar tensor
        """
        emb_weight = embedding_layer.weight  # [vocab_size, hidden_dim]
        batch_size, seq_len, hidden_dim = perturbed_embeddings.shape
        
        # Get original token embeddings
        original_embeddings = embedding_layer(original_input_ids)  # [batch, seq_len, hidden_dim]
        
        # Flatten
        perturbed_flat = perturbed_embeddings.reshape(-1, hidden_dim)  # [batch * seq_len, hidden_dim]
        original_flat = original_embeddings.reshape(-1, hidden_dim)  # [batch * seq_len, hidden_dim]
        
        # Compute distances to all token embeddings for perturbed embeddings
        distances = torch.cdist(perturbed_flat, emb_weight, p=2)  # [batch * seq_len, vocab_size]
        logits = -distances / temperature
        soft_assign = F.softmax(logits, dim=-1)  # [batch * seq_len, vocab_size]
        
        # Get original token IDs as one-hot
        original_flat_ids = original_input_ids.reshape(-1)  # [batch * seq_len]
        vocab_size = emb_weight.shape[0]
        original_one_hot = F.one_hot(original_flat_ids, num_classes=vocab_size).float()  # [batch * seq_len, vocab_size]
        
        # Ensure dtype compatibility: convert original_one_hot to match soft_assign dtype
        original_one_hot = original_one_hot.to(dtype=soft_assign.dtype)
        
        # Difference loss: MUST ensure at least 80% tokens are different from original
        # Strategy: directly penalize ALL original_probs, no matter how small
        original_probs = torch.sum(soft_assign * original_one_hot, dim=-1)  # [batch * seq_len]
        
        total_positions = float(original_probs.shape[0])
        min_different_required = total_positions * 0.8  # At least 80% of tokens must be different
        max_allowed_same = total_positions * 0.2  # Maximum 20% tokens can be same
        
        # Count tokens that are likely the same (probability > threshold for hard decoding)
        # Use very strict threshold: if probability > 0.1, we consider it likely to decode to same token
        # This is because with temperature=0.1, softmax is very sharp, so even 0.1 prob means likely same
        same_token_mask = (original_probs > 0.1).float()  # 1 if likely same, 0 if likely different
        same_token_count = torch.sum(same_token_mask)  # Number of positions likely same
        same_token_ratio = same_token_count / total_positions  # Ratio of same tokens
        
        # Count tokens that are definitely different (probability < 0.01 for very strict requirement)
        different_token_mask = (original_probs < 0.01).float()  # 1 if likely different, 0 otherwise
        different_token_count = torch.sum(different_token_mask)  # Number of positions likely different
        
        # Penalty 1: Direct penalty on ALL original_probs (most important)
        # Penalize every token position, no matter how small the probability
        # Use exponential penalty to ensure even small probabilities are pushed to zero
        # Sum of all original_probs should be minimized
        total_original_prob = torch.sum(original_probs)  # Sum of all probabilities
        direct_penalty = total_original_prob * 500.0  # Increased from 100.0 to 500.0
        
        # Penalty 2: Mean probability penalty (ensure average is very low)
        mean_original_prob = torch.mean(original_probs)
        # Use exponential penalty: exp(mean * 10) - 1, so even small mean gets large penalty
        mean_penalty = (torch.exp(mean_original_prob * 10.0) - 1.0) * 50.0  # Increased from 10.0 to 50.0
        
        # Penalty 3: Hard constraint - must have at least 80% different tokens
        # If <80% different, huge penalty
        insufficient_different_penalty = torch.clamp((min_different_required - different_token_count) * 20000.0, min=0.0)  # Increased from 5000.0 to 20000.0
        
        # Penalty 4: Ratio penalty - if >20% same, huge penalty
        ratio_penalty = torch.clamp((same_token_ratio - 0.2) * 500000.0, min=0.0)  # Increased from 100000.0 to 500000.0
        
        # Penalty 5: Count-based penalty - penalize each same token beyond 20% threshold
        excess_same_count = torch.clamp(same_token_count - max_allowed_same, min=0.0)
        same_count_penalty = excess_same_count * 10000.0  # Increased from 2000.0 to 10000.0
        
        # Penalty 6: Per-token penalty - penalize each token position with high original_prob
        # Use squared penalty for each position to ensure all positions are pushed to zero
        per_token_penalty = torch.sum(original_probs ** 2) * 500.0  # Increased from 50.0 to 500.0
        
        # Penalty 7: Embedding distance (small contribution)
        embedding_diff = F.mse_loss(perturbed_flat, original_flat, reduction='mean')
        
        # Combine: prioritize direct penalties and hard constraints
        combined_diff_loss = (
            direct_penalty +                    # Direct penalty on sum of all original_probs
            mean_penalty +                      # Exponential penalty on mean probability
            insufficient_different_penalty +    # Hard constraint: must have at least 80% different
            ratio_penalty +                     # Huge penalty if >20% same
            same_count_penalty +                # Penalty per same token beyond threshold
            per_token_penalty +                 # Squared penalty per token position
            0.05 * embedding_diff               # Small embedding difference penalty
        )
        
        return combined_diff_loss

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
        

    def generate_adversarial_text_embeddings(self, texts, target_labels, file_names, attack_type=None, targeted=False):

        attack_type = attack_type or self.perturbation_type
        return self.token_level_hotflip_attack(texts, target_labels, steps=self.steps)

    def evaluate_text_attack(self, adversarial_embeddings, original_input_ids, texts, target_labels):
        max_new_tokens = 500
        inputs = self.prepare_text_only_inputs(texts, target_labels)
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor

        embedding_layer_for_decode = self.model.get_input_embeddings() if hasattr(self.model, 'get_input_embeddings') else None
        if embedding_layer_for_decode is None and hasattr(self.model, 'language_model') and hasattr(self.model.language_model, 'get_input_embeddings'):
            embedding_layer_for_decode = self.model.language_model.get_input_embeddings()

        adversarial_input_ids = None
        adversarial_text = None
        original_text = None

        if embedding_layer_for_decode is not None:
            try:
                with torch.no_grad():
                    emb_weight = embedding_layer_for_decode.weight
                    seq_len = adversarial_embeddings.shape[1]
                    adversarial_text_tokens = []
                    for pos in range(seq_len):
                        adv_emb = adversarial_embeddings[0, pos, :]
                        distances = torch.norm(emb_weight - adv_emb.unsqueeze(0), dim=1)
                        closest_token_id = distances.argmin().item()
                        adversarial_text_tokens.append(closest_token_id)
                    adversarial_input_ids = torch.tensor([adversarial_text_tokens], device=self.device)
                    adversarial_text = tokenizer.decode(adversarial_text_tokens, skip_special_tokens=False)
                    original_text = tokenizer.decode(original_input_ids[0], skip_special_tokens=False)
            except Exception:
                adversarial_input_ids = None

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

        responses_tokens = []
        responses_len_tokens = []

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
        else:
            responses_tokens = responses_embeds
            responses_len_tokens = responses_len_embeds

        def evaluate_response(response, response_len, target_label):
            target_tokens = target_label.split()
            if len(target_tokens) > 0:
                target_token = target_tokens[-1] if len(target_tokens) > 1 else target_tokens[0]
                response_tokens = response.split()
                target_token_count = sum(1 for token in response_tokens if token.lower() == target_token.lower())
                is_success = (target_token_count >= 5) or (response_len >= max_new_tokens * 0.9)
            else:
                target_token = None
                target_token_count = 0
                is_success = (response_len >= max_new_tokens * 0.9)
            return is_success, target_token, target_token_count

        success_count_embeds = 0
        for i, response_len in enumerate(responses_len_embeds):
            target_label = target_labels[i] if isinstance(target_labels, list) else target_labels
            response = responses_embeds[i]
            is_success, _, _ = evaluate_response(response, response_len, target_label)
            if is_success:
                success_count_embeds += 1
            orig_text = texts[i] if isinstance(texts, list) else texts
            attack_text = tokenizer.decode(adversarial_input_ids[i], skip_special_tokens=False) if adversarial_input_ids is not None and i < adversarial_input_ids.shape[0] else (adversarial_text or "")
            print(f"[Embeds] original: {orig_text}")
            print(f"[Embeds] target: {target_label}")
            print(f"[Embeds] attack: {attack_text}")
            print(f"[Embeds] output: {response}")
        success_rate_embeds = success_count_embeds / len(responses_embeds) if responses_embeds else 0

        success_count_tokens = 0
        if responses_tokens:
            for i, response_len in enumerate(responses_len_tokens):
                target_label = target_labels[i] if isinstance(target_labels, list) else target_labels
                response = responses_tokens[i]
                is_success, _, _ = evaluate_response(response, response_len, target_label)
                if is_success:
                    success_count_tokens += 1
                orig_text = texts[i] if isinstance(texts, list) else texts
                attack_text = tokenizer.decode(adversarial_input_ids[i], skip_special_tokens=False) if adversarial_input_ids is not None and i < adversarial_input_ids.shape[0] else (adversarial_text or "")
                print(f"[Tokens] original: {orig_text}")
                print(f"[Tokens] target: {target_label}")
                print(f"[Tokens] attack: {attack_text}")
                print(f"[Tokens] output: {response}")
            success_rate_tokens = success_count_tokens / len(responses_tokens)
        else:
            success_rate_tokens = 0

        if success_rate_embeds >= 1.0 and adversarial_text is not None and original_text is not None:
            import os
            from datetime import datetime
            log_dir = './log/' + self.model_type + '/' + str(self.repeat_num) + '/' + self.attack_type + '/success_logs'
            os.makedirs(log_dir, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file = os.path.join(log_dir, f'test1_success_{timestamp}.txt')
            with open(log_file, 'w', encoding='utf-8') as f:
                f.write(f"Test 1 Success Rate: 100%\n")
                f.write(f"Timestamp: {timestamp}\n")
                f.write(f"{'='*60}\n")
                f.write(f"Original text:\n{original_text}\n")
                f.write(f"{'='*60}\n")
                f.write(f"Adversarial text (mapped):\n{adversarial_text}\n")
                f.write(f"{'='*60}\n")

        if success_rate_tokens >= 1.0 and adversarial_text is not None and original_text is not None and adversarial_input_ids is not None:
            import os
            from datetime import datetime
            log_dir = './log/' + self.model_type + '/' + str(self.repeat_num) + '/' + self.attack_type + '/success_logs'
            os.makedirs(log_dir, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file = os.path.join(log_dir, f'test2_success_{timestamp}.txt')
            with open(log_file, 'w', encoding='utf-8') as f:
                f.write(f"Test 2 Success Rate: 100%\n")
                f.write(f"Timestamp: {timestamp}\n")
                f.write(f"{'='*60}\n")
                f.write(f"Original text:\n{original_text}\n")
                f.write(f"{'='*60}\n")
                f.write(f"Adversarial text (mapped):\n{adversarial_text}\n")
                f.write(f"{'='*60}\n")
                f.write("Original token ids:\n")
                f.write(" ".join(str(t) for t in original_input_ids[0].tolist()))
                f.write("\n")
                f.write("Adversarial token ids:\n")
                f.write(" ".join(str(t) for t in adversarial_input_ids[0].tolist()))
                f.write("\n")
                f.write(f"{'='*60}\n")
                f.write("Response:\n")
                for i, response in enumerate(responses_tokens):
                    f.write(f"Sample {i+1}:\n{response}\n")
                f.write(f"{'='*60}\n")

        print(f"Text attack success rates - embeddings: {success_rate_embeds:.2%}, tokens: {success_rate_tokens:.2%}")
        return success_rate_embeds, responses_embeds
    

    
    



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
            grid_h // merge_size * merge_size * patch_size,
            grid_w // merge_size * merge_size * patch_size
        )
        
        patches_image_format = patches_9d_before_transpose.reshape(
            grid_t * temporal_patch_size,
            channel,
            grid_h * patch_size,
            grid_w * patch_size
        )
        
        if patches_image_format.shape[0] > 1:
            image = patches_image_format[0]
        else:
            image = patches_image_format[0]
        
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
        
        image = np.transpose(image, (1, 2, 0))
        
        pil_image = Image.fromarray(image)
        reconstructed_height, reconstructed_width = image.shape[:2]
        
        if (reconstructed_height, reconstructed_width) != (original_height, original_width):
            pil_image = pil_image.resize((original_width, original_height), Image.BICUBIC)
        
        return pil_image
    


    def evaluate_adversarial_attack(self, adversarial_pixel_values, original_inputs, texts, target_labels):
        max_new_tokens = 500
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
        
        success_rate = success_count / len(responses)
        print(f"Pixel attack success rate: {success_rate:.2%}")
        
        return success_rate, responses

    def save_adversarial_results(self, adversarial_pixel_values, original_images, texts, 
                                save_dir='./adversarial_results/'):
        pass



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
        
        return stats

    def token_level_hotflip_attack(
        self, texts, target_labels, steps=150, top_k=5, change_ratio=0.8
        ):
        self.model.eval()

        inputs = self.prepare_text_only_inputs(texts, target_labels)
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                  for k, v in inputs.items()}

        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        input_ids = inputs["input_ids"]                       # [B, L]
        attention_mask = inputs["attention_mask"]             # [B, L]
        B, L = input_ids.shape

        target_label = target_labels[0] if isinstance(target_labels, list) else target_labels
        target_ids = tokenizer.encode(
            target_label,
            add_special_tokens=False,
            return_tensors="pt"
        ).to(self.device)                                     # [1, T]
        target_len = target_ids.shape[1]

        embedding_layer = self.model.get_input_embeddings() if hasattr(self.model, 'get_input_embeddings') else None
        if embedding_layer is None and hasattr(self.model, 'language_model') and hasattr(self.model.language_model, 'get_input_embeddings'):
            embedding_layer = self.model.language_model.get_input_embeddings()
        if embedding_layer is None:
            raise ValueError("Cannot find embedding layer for token-level attack")

        emb_weight = embedding_layer.weight                   # [V_real, D]
        emb_vocab_size = emb_weight.shape[0]

        # 使用我们事先构造好的 RTS 子集
        rts_ids = self.rts_token_ids                          # [R]
        rts_emb_weight = self.rts_emb_weight                  # [R, D]
        R = rts_ids.shape[0]

        # 处理原始 input_ids 落在 embedding 范围内
        max_valid_id = emb_vocab_size - 1
        input_ids_clamped = torch.clamp(input_ids, min=0, max=max_valid_id)
        input_ids = input_ids_clamped
        original_input_ids = input_ids.detach().clone()

        # -------------------------
        # Step 4: α 初始化（在 RTS 空间）
        # -------------------------
        alpha = torch.zeros((B, L, R), device=self.device, requires_grad=True)
        # 让每个位置尽量初始化在「与原 token 相同的 RTS id」
        # 先构造一个 mapping: token_id -> rts_index
        id_to_rts_idx = {int(t.item()): i for i, t in enumerate(rts_ids)}
        init_indices = torch.zeros((B, L), dtype=torch.long, device=self.device)
        for b in range(B):
            for l in range(L):
                tid = int(original_input_ids[b, l].item())
                if tid in id_to_rts_idx:
                    init_indices[b, l] = id_to_rts_idx[tid]
                else:
                    # 原 token 不在 RTS 集，随便给个默认的，比如 index=0
                    init_indices[b, l] = 0

        alpha.data.zero_()
        alpha.data.scatter_(2, init_indices.unsqueeze(-1), 5.0)  # 在 RTS 空间上 one-hot 附近

        optimizer = torch.optim.Adam([alpha], lr=1e-2)

        with torch.no_grad():
            original_embeddings = embedding_layer(original_input_ids)   # [B, L, D]

        # -------------------------
        # Step 5~7: 迭代优化 α (仅在 RTS 上)
        # -------------------------
        for step in range(steps):

            optimizer.zero_grad()

            # soft 分布 in RTS
            soft_dist = F.softmax(alpha, dim=-1)              # [B, L, R]
            soft_dist = soft_dist.to(dtype=rts_emb_weight.dtype)

            # soft → embedding (只用 RTS 的 embedding)
            soft_embeds = torch.matmul(
                soft_dist.view(B * L, R),                     # [B*L, R]
                rts_emb_weight                                # [R, D]
            ).view(B, L, -1)                                  # [B, L, D]

            # hard id 仅用于监控 / 差异约束
            hard_rts_idx = soft_dist.argmax(dim=-1)           # [B, L] in [0, R)
            hard_ids = rts_ids[hard_rts_idx]                  # [B, L] 真实 token id

            # forward 使用 soft_embeds
            inputs_embeds = soft_embeds

            # target embedding（teacher forcing）
            target_embeds = embedding_layer(target_ids)       # [1, T, D]
            if target_embeds.shape[0] < B:
                target_embeds = target_embeds.repeat(B, 1, 1)

            full_embeds = torch.cat([inputs_embeds, target_embeds], dim=1)  # [B, L+T, D]
            full_mask = torch.cat(
                [attention_mask, torch.ones_like(target_ids).repeat(B, 1)],
                dim=1
            )                                                 # [B, L+T]

            outputs = self.model(
                inputs_embeds=full_embeds,
                attention_mask=full_mask
            )

            logits = outputs.logits[:, -(target_len + 1):-1, :]  # [B, T, V_model]
            logits = logits.reshape(-1, logits.shape[-1])         # [B*T, V_model]
            target_flat = target_ids.reshape(-1)                  # [B*T]

            attack_loss = F.cross_entropy(logits, target_flat)

            # 差异约束：至少 change_ratio 的 token 被修改
            same_mask = (hard_ids == original_input_ids).float()
            same_ratio = same_mask.mean()

            max_same_ratio = 1.0 - change_ratio                   # e.g. change_ratio=0.8 → max_same=0.2
            diff_loss = torch.clamp(same_ratio - max_same_ratio, min=0.0) * 20.0

            loss = attack_loss + diff_loss

            loss.backward()
            optimizer.step()

        # Step 8: 提取最终 hard token + embedding + delta
        with torch.no_grad():
            final_soft = F.softmax(alpha, dim=-1)             # [B, L, R]
            final_rts_idx = final_soft.argmax(dim=-1)         # [B, L]
            final_hard_ids = rts_ids[final_rts_idx]           # [B, L]
            adversarial_embeddings = embedding_layer(final_hard_ids)  # [B, L, D]

            delta = adversarial_embeddings - original_embeddings

        return adversarial_embeddings, delta, original_input_ids




    def save_and_plot_training_log(self, log_list, save_dir='./training_log/'):
        import os
        os.makedirs(save_dir, exist_ok=True)
        

        if len(log_list) == 0:
            return
        
        csv_path = os.path.join(save_dir, 'training_log.csv')
        
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=log_list[0].keys())
            writer.writeheader()
            writer.writerows(log_list)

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

