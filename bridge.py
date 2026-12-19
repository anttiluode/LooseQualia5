"""Qwen3-4B -> FLUX.2 klein, with a hand inside the encoder (shared with VisualPathAtlas).

FLUX.2 klein does not read words. It reads its text encoder, Qwen3-4B, after layers 9, 18 and 27 of
`hidden_states` (entry 0 is the embedding output, so these are the outputs of blocks 8, 17 and 26). Nothing above
block 26 is ever read. This file encodes "a photograph of <words>", lets you add vectors to the residual stream
after any block at the last word slot, and hands FLUX the three states it reads, or any mix of a clean and a
changed run per stream.

Two speed tricks, both exact (a test checks them):
  * the encoder only runs up to the last word. Qwen is causal, so the word states do not depend on the
    template tokens after them.
  * every slot after the words is "sealed": it gets the states of an empty prompt, as in LooseQualia and
    PaintBySlidingConcepts. So only the word slots carry the picture, and they are all we store.
"""
import time

import numpy as np
import torch

MODEL_ID = 'black-forest-labs/FLUX.2-klein-4B'
EYE_ID = 'google/siglip-base-patch16-224'
CARRIER = 'a photograph of'
MARK = 'PROMPTGOESHERE'


class Swapper:
    """One big model on the GPU at a time; the weights in RAM are never moved (copied from LooseQualia3)."""

    def __init__(self, device):
        self.device, self.resident, self.home = device, None, []

    def use(self, module):
        if module is self.resident:
            return
        self.release()
        self.resident = module
        for t in list(module.parameters()) + list(module.buffers()):
            self.home.append((t, t.data))
            t.data = t.data.to(self.device)

    def release(self):
        for t, data in self.home:
            t.data = data
        self.home, self.resident = [], None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class Bridge:
    max_len = 512

    def __init__(self, pipe, device):
        self.device = device
        pipe.set_progress_bar_config(disable=True)
        self.encoder = pipe.text_encoder
        pipe.register_modules(text_encoder=None)       # the pipeline only ever gets finished embeddings
        pipe.vae.to(device)
        self.pipe, self.tok = pipe, pipe.tokenizer
        self.swap = Swapper(device)
        self.layers = self.encoder.model.layers
        n = len(self.layers)
        self.reads = (9, 18, 27) if n >= 27 else (n // 4, n // 2, 3 * n // 4)   # hidden_states indices
        self.read_blocks = tuple(k - 1 for k in self.reads)                      # the blocks whose output FLUX reads
        self.hidden = self.encoder.config.hidden_size
        self.dtype = self.encoder.dtype
        self._empty_tail = None
        self.seconds = dict(encode=0.0, paint=0.0)

    # ------------------------------------------------------------------ words
    def _template(self, content):
        return self.tok.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def tokens(self, phrase, pad=False):
        """(tokenizer output, first word slot s, one past the last e) for '<carrier> <phrase>' in the template."""
        prompt = f'{CARRIER} {phrase}'.strip() if phrase else ''
        start = self._template(MARK).index(MARK)
        enc = self.tok(self._template(prompt), return_tensors='pt', padding='max_length' if pad else False,
                       truncation=True, max_length=self.max_len, return_offsets_mapping=True)
        offs = enc['offset_mapping'][0].tolist()
        words = [i for i, (a, b) in enumerate(offs) if b > a and b > start and a < start + len(prompt)]
        if words:
            s, e = words[0], words[-1] + 1
        else:
            s = e = next(i for i, (a, b) in enumerate(offs) if b > a and a >= start)
        return enc, s, e

    @torch.no_grad()
    def positions(self, phrase, spans):
        """Token index of the last token of each (start, end) character span of `phrase`."""
        prompt = f'{CARRIER} {phrase}'
        base = self._template(MARK).index(MARK) + len(CARRIER) + 1
        enc = self.tok(self._template(prompt), return_offsets_mapping=True, truncation=True, max_length=self.max_len)
        offs = np.asarray(enc['offset_mapping']).reshape(-1, 2).tolist()
        out = []
        for a, b in spans:
            toks = [i for i, (x, y) in enumerate(offs) if y > x and x < base + b and y > base + a]
            out.append(toks[-1])
        return out

    @torch.no_grad()
    def encode(self, phrase, edits=(), capture=(), slots='last', writes=()):
        """Run the encoder on '<carrier> <phrase>'.

        edits:   [(block, vector)] added after that block at the last word slot.
        writes:  [(block, position, vector)] replace the state after that block at that token position.
        capture: blocks whose output to return, at the last word slot (slots='last') or every word slot ('words').
        Returns dict(words=[e, 3*hidden] float32 on CPU: the three read states for slots 0..e-1, s, e,
                     cap={block: array}).
        """
        t0 = time.time()
        enc, s, e = self.tokens(phrase)
        ids = enc['input_ids'][:, :e].to(self.device)     # causal: nothing after the last word can change it
        cap, hooks = {}, []

        def adder(vecs):
            V = torch.as_tensor(np.sum(vecs, 0), dtype=self.dtype, device=self.device)

            def fn(mod, inp, out):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                h[0, e - 1] += V
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            return fn

        grouped = {}
        for block, vec in edits:
            grouped.setdefault(int(block), []).append(np.asarray(vec, np.float32))
        def writer(items):
            W = [(p, torch.as_tensor(np.asarray(v, np.float32), dtype=self.dtype, device=self.device)) for p, v in items]

            def fn(mod, inp, out):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                for p, v in W:
                    h[0, p] = v
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            return fn

        wgroup = {}
        for block, pos, vec in writes:
            wgroup.setdefault(int(block), []).append((int(pos), vec))
        for block, items in wgroup.items():
            hooks.append(self.layers[block].register_forward_hook(writer(items), prepend=True))
        for block, vecs in grouped.items():
            # prepend: hidden_states may be recorded by a hook of transformers' own, which must see the edit
            hooks.append(self.layers[block].register_forward_hook(adder(vecs), prepend=True))
        self.swap.use(self.encoder)
        try:
            out = self.encoder(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True,
                               use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        hs = out.hidden_states
        words = torch.cat([hs[k][0, :e] for k in self.reads], dim=-1).float().cpu()
        for b in capture:
            x = hs[b + 1][0]
            cap[b] = (x[e - 1] if slots == 'last' else x[s:e]).float().cpu().numpy()
        self.seconds['encode'] += time.time() - t0
        return dict(words=words, s=s, e=e, cap=cap)

    def empty_tail(self):
        """States of the empty prompt from where its words would begin: what fills every slot after the words."""
        if self._empty_tail is None:                  # padded and masked exactly as LooseQualia does it
            enc, es, _ = self.tokens('', pad=True)
            self.swap.use(self.encoder)
            with torch.no_grad():
                out = self.encoder(input_ids=enc['input_ids'].to(self.device),
                                   attention_mask=enc['attention_mask'].to(self.device), output_hidden_states=True,
                                   use_cache=False)
            self._empty_tail = torch.cat([out.hidden_states[k][0, es:] for k in self.reads], -1).float().cpu()
        return self._empty_tail

    def embeds(self, words):
        """The 512 slots FLUX reads: the words (and everything before them), then the sealed empty states."""
        tail = self.empty_tail()
        e = words.shape[0]
        return torch.cat([words, tail[:self.max_len - e]], 0)

    @staticmethod
    def mix_streams(clean, changed, streams):
        """Take the read states in `streams` (indices 0..2) from `changed`, the rest from `clean`."""
        out = clean.clone()
        H = clean.shape[1] // 3
        for k in streams:
            out[:, k * H:(k + 1) * H] = changed[:, k * H:(k + 1) * H]
        return out

    # ------------------------------------------------------------------ pictures
    @torch.no_grad()
    def paint(self, words, size, seed, steps=4, latent=False):
        """The picture; with latent=True also FLUX's finished latent (what the VAE decodes), kept on the CPU."""
        t0 = time.time()
        emb = self.embeds(words).to(self.device, self.dtype)   # before the swap: the first call runs the encoder
        self.swap.use(self.pipe.transformer)
        assert self.swap.resident is self.pipe.transformer, 'FLUX must be on the card while it paints'
        lat = self.pipe(prompt_embeds=emb[None], num_inference_steps=steps, guidance_scale=1.0, height=size,
                        width=size, output_type='latent',
                        generator=torch.Generator(device=self.device).manual_seed(seed)).images
        img = self.decode(lat)
        self.seconds['paint'] += time.time() - t0
        return (img, lat.to('cpu', torch.float16)) if latent else img

    @torch.no_grad()
    def decode(self, lat):
        """A finished latent -> picture. The VAE stays on the card, so this needs no swap."""
        vae = self.pipe.vae
        x = vae.decode(lat.to(self.device, vae.dtype), return_dict=False)[0]
        return self.pipe.image_processor.postprocess(x, output_type='pil')[0]

    @torch.no_grad()
    def read_many(self, phrases, block, batch=64):
        """Block `block`'s output at each phrase's last word token, many at once, stopping after that block.

        The same state encode(phrase, capture=[block]) gives (a test checks it), for a fraction of the work:
        rows are padded at the end and masked, and the forward pass is cut off once the block has run."""
        class Stop(Exception):
            pass

        out = []
        grab = {}

        def hook(mod, inp, o):
            grab['h'] = o[0] if isinstance(o, tuple) else o
            raise Stop

        h = self.layers[block].register_forward_hook(hook)
        self.swap.use(self.encoder)
        try:
            for i in range(0, len(phrases), batch):
                rows = []
                for ph in phrases[i:i + batch]:
                    enc, s, e = self.tokens(ph)
                    rows.append(enc['input_ids'][0, :e])
                L = max(len(r) for r in rows)
                pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
                ids = torch.full((len(rows), L), pad, dtype=torch.long)
                mask = torch.zeros((len(rows), L), dtype=torch.long)
                for j, r in enumerate(rows):
                    ids[j, :len(r)], mask[j, :len(r)] = r, 1
                try:
                    self.encoder(input_ids=ids.to(self.device), attention_mask=mask.to(self.device), use_cache=False)
                except Stop:
                    pass
                hs = grab['h']
                out.append(torch.stack([hs[j, len(r) - 1] for j, r in enumerate(rows)]).float().cpu().numpy())
        finally:
            h.remove()
        return np.concatenate(out) if out else np.zeros((0, self.hidden), np.float32)


def load(device=None, model_id=MODEL_ID):
    from diffusers import Flux2KleinPipeline
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    pipe = None
    for local_only in (True, False):
        try:
            pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16, local_files_only=local_only)
            break
        except Exception as e:                       # noqa: BLE001  keep trying online, then report the last error
            err = e
    if pipe is None:
        raise RuntimeError(f'could not load {model_id}: {err}') from err
    return Bridge(pipe, device)


# ---------------------------------------------------------------------- the eye that grades
class Eye:
    """SigLIP: unit image and text embeddings. Moved to the GPU only when FLUX is not there (see Atlas)."""

    def __init__(self, model, tokenizer, processor, device='cpu'):
        self.model, self.tokenizer, self.processor = model.eval(), tokenizer, processor
        self.device = device
        self.model.to(device)

    @staticmethod
    def _unit(out):
        t = out if torch.is_tensor(out) else out.pooler_output
        return torch.nn.functional.normalize(t.float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def text(self, texts, batch=128):
        rows = []
        for i in range(0, len(texts), batch):
            enc = self.tokenizer(texts[i:i + batch], padding='max_length', truncation=True, return_tensors='pt')
            rows.append(self._unit(self.model.get_text_features(**{k: v.to(self.device) for k, v in enc.items()})))
        return np.concatenate(rows)

    @torch.no_grad()
    def images(self, imgs):
        px = self.processor(images=list(imgs), return_tensors='pt')
        return self._unit(self.model.get_image_features(**{k: v.to(self.device) for k, v in px.items()}))


def load_eye(device='cpu', model_id=EYE_ID):
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
    return Eye(AutoModel.from_pretrained(model_id), AutoTokenizer.from_pretrained(model_id),
               AutoImageProcessor.from_pretrained(model_id), device)
