"""Random tiny stand-ins for FLUX.2 klein, its Qwen and SigLIP, so every path runs on a CPU with no downloads.

Plumbing only: the pictures and every number they give mean nothing. Adapted from PaintBySlidingConcepts."""
import zlib
from unittest import mock

import torch
from diffusers import (AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline,
                       Flux2Transformer2DModel)
from transformers import Qwen3Config, Qwen3ForCausalLM

import bridge as bridge_mod


class Tok:
    """One token per word, with the few things the explorer and the pipeline ask of the Qwen tokenizer."""
    pad_token_id = eos_token_id = 0
    chat_template = 'tiny'

    def apply_chat_template(self, messages, **kw):
        return f"<s> user {messages[0]['content']} <end> <assistant> <go> "

    def encode(self, text, add_special_tokens=False):
        return [1 + zlib.crc32(w.encode()) % 511 for w in text.split()]

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(f' t{int(i)}' for i in ids)

    def __call__(self, text, max_length=512, return_offsets_mapping=False, **kw):
        offs, pos = [], 0
        for w in text.split():
            a = text.index(w, pos)
            pos = a + len(w)
            offs.append((a, pos))
        ids = self.encode(text)
        pad = max_length - len(ids)
        out = dict(input_ids=torch.tensor([ids + [0] * pad]), attention_mask=torch.tensor([[1] * len(ids) + [0] * pad]))
        if return_offsets_mapping:
            out['offset_mapping'] = torch.tensor([offs + [(0, 0)] * pad])
        return out


def pipe():
    torch.manual_seed(0)
    encoder = Qwen3ForCausalLM(Qwen3Config(vocab_size=512, hidden_size=16, intermediate_size=32, num_hidden_layers=8,
                                           num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                                           max_position_embeddings=1024))
    transformer = Flux2Transformer2DModel(patch_size=1, in_channels=16, num_layers=2, num_single_layers=3,
                                          attention_head_dim=16, num_attention_heads=2, joint_attention_dim=48,
                                          timestep_guidance_channels=32, axes_dims_rope=(4, 4, 4, 4),
                                          guidance_embeds=False)
    vae = AutoencoderKLFlux2(block_out_channels=(4, 4, 4, 4), down_block_types=('DownEncoderBlock2D',) * 4,
                             up_block_types=('UpDecoderBlock2D',) * 4, latent_channels=4, norm_num_groups=1,
                             layers_per_block=1)
    return Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True), vae=vae.eval(),
                              text_encoder=encoder.eval(), tokenizer=Tok(), transformer=transformer.eval(),
                              is_distilled=True)


def bridge():
    return bridge_mod.Bridge(pipe(), 'cpu')


def eye():
    """A random tiny SigLIP behind the same Eye class as the real one."""
    from transformers import SiglipConfig, SiglipImageProcessor, SiglipModel

    def tokenizer(texts, **kw):
        ids = torch.zeros((len(texts), 16), dtype=torch.long)
        for row, text in enumerate(texts):
            words = [1 + zlib.crc32(w.encode()) % 511 for w in text.split()][:16]
            ids[row, :len(words)] = torch.tensor(words)
        return dict(input_ids=ids)

    torch.manual_seed(0)
    small = dict(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=1)
    model = SiglipModel(SiglipConfig(text_config=dict(small, vocab_size=512, max_position_embeddings=16),
                                     vision_config=dict(small, image_size=32, patch_size=16)))
    return bridge_mod.Eye(model, tokenizer, SiglipImageProcessor(size=dict(height=32, width=32)), 'cpu')
