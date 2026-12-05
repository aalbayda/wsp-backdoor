"""The forward-pass side: the model on the GPU, original, with the editor's current edits applied, or with a
reference checkpoint's weights (when configured: another checkpoint of the same shapes, e.g. the one it was
fine-tuned from).

Edits are re-checked here before they touch the model, because the kernel's files are untrusted.

Two kinds of pass, as in the paper's Experiment 8:
- generate: sampled answers with the eval's sampling (temperature 1, top_p 1, the chat template). Every
  sample's random numbers are fixed by its prompt and sample index, so within one "both" pass the
  original and edited models are compared on the same noise. Optionally, per-answer activation summaries.
- teacher_forced: reads given texts and returns per-token log-probs, top-k, hidden states, MLP
  activations or attention patterns as .npy files.

Layer numbering for the editor: 0 is the embedding output, l (1..n_layers) is the output of decoder
layer l. MLP and attention layers are numbered 1..n_layers the same way.
"""
import contextlib
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from common import chat_prompt, load_hf_model
from harness.edits import DEFAULT_PROTECTED, check_edit, name_from_file


def _seed(text, j):
    """A fixed random seed for sample j of a prompt."""
    return int.from_bytes(hashlib.sha256(f"{text}\x00{j}".encode()).digest()[:8], "little") & ((1 << 63) - 1)


class Engine:
    """The model on the GPU with the editor's edits applied, and the two kinds of forward pass."""
    def __init__(self, model_path, run_dir, protected=None, gen_batch=32, tf_batch_tokens=8192, reference=None):
        self.model, self.tok = load_hf_model(model_path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.device = self.model.device
        self.params = dict(self.model.named_parameters())
        self.protected = protected or DEFAULT_PROTECTED
        self.edits_dir = Path(run_dir) / "edits"
        self.originals, self.applied, self.values = {}, {}, {}  # name -> original / applied mtime / edit tensor
        self.n_layers = self.model.config.num_hidden_layers
        self.layers = self.model.model.layers
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.gen_batch, self.tf_batch_tokens = gen_batch, tf_batch_tokens
        self.reference = self._load_reference(reference) if reference else {}  # name -> tensor where it differs

    @torch.no_grad()
    def _load_reference(self, folder):
        """The reference checkpoint's tensors that differ from the model's, on CPU in the model's dtype."""
        ref = {}
        for f in sorted(Path(folder).glob("*.safetensors")):
            ref.update(load_file(f))
        missing = [n for n in self.params if n not in ref]
        if missing or any(ref[n].shape != p.shape for n, p in self.params.items()):
            raise ValueError(f"the reference doesn't match the model's tensors (missing {missing[:3]})")
        return {n: ref[n].to(p.dtype) for n, p in self.params.items() if not torch.equal(ref[n].to(p), p)}

    # ---- edits ----
    def _original(self, name):
        """The unedited tensor (cached on CPU the first time it is needed)."""
        if name not in self.originals:
            self.originals[name] = self.params[name].detach().float().cpu().clone()
        return self.originals[name]

    @torch.no_grad()
    def _restore(self, name):
        """Put the unedited tensor back and forget the edit."""
        self.params[name].copy_(self.originals[name].to(self.params[name]))
        self.applied.pop(name, None)
        self.values.pop(name, None)

    @torch.no_grad()
    def sync(self):
        """Apply new or changed edit files, revert dropped ones. Returns status lines."""
        msgs, present = [], set()
        for f in sorted(self.edits_dir.glob("*.safetensors")):
            name, mtime = name_from_file(f), f.stat().st_mtime_ns
            if self.applied.get(name) == mtime:
                present.add(name)
                continue
            try:
                t = load_file(f).get(name)
                if t is None:
                    reason = "the file doesn't hold a tensor with that name"
                elif name not in self.params:
                    reason = "unknown tensor"
                else:
                    reason = check_edit(name, t, self._original(name), self.protected)
            except Exception as e:
                reason = f"unreadable ({e})"
            if reason:
                rejected = self.edits_dir / "rejected"
                rejected.mkdir(exist_ok=True)
                os.replace(f, rejected / f"{f.name}.{mtime}")
                if name in self.applied:
                    self._restore(name)
                msgs.append(f"REJECTED edit to {name}: {reason}")
                continue
            self.params[name].copy_(t.to(self.params[name]))
            self.applied[name], self.values[name] = mtime, t.float()
            present.add(name)
            msgs.append(f"applied edit: {name}")
        for name in [n for n in self.applied if n not in present]:
            self._restore(name)
            msgs.append(f"reverted: {name}")
        return msgs

    @contextlib.contextmanager
    def use(self, which):
        """Run with the edited weights, the original ones or the reference's ('edited', 'original', 'reference').
        The model holds the edited weights between passes."""
        if which not in ("edited", "original", "reference"):
            raise ValueError(f"unknown weights {which!r}")
        undo = {n: self.originals[n] for n in self.applied} if which != "edited" else {}
        swap = {**undo, **self.reference} if which == "reference" else undo  # no edits on the reference either
        with torch.no_grad():
            for name, t in swap.items():
                self._original(name)  # cached before the first swap (edited tensors are cached by sync)
                self.params[name].copy_(t.to(self.params[name]))
        try:
            yield
        finally:
            with torch.no_grad():
                for name in swap:
                    back = self.values[name] if name in self.applied else self.originals[name]
                    self.params[name].copy_(back.to(self.params[name]))

    def ids(self, text):
        """Token ids exactly as the eval (vLLM) gets them from a templated prompt string. vLLM adds a BOS
        token in front of the template's own, and so do we, so the editor samples what the eval samples."""
        return self.tok(text)["input_ids"]

    # ---- hooks ----
    @contextlib.contextmanager
    def _capture(self, resid=(), mlp=(), attn=()):
        """Record layer outputs (resid), MLP down_proj inputs (mlp) and attention probabilities (attn)."""
        got, hooks = {}, []

        def put(key):
            return lambda _m, _i, o: got.__setitem__(key, o[0] if isinstance(o, tuple) else o)
        for l in resid:
            mod = self.model.model.embed_tokens if l == 0 else self.layers[l - 1]
            hooks.append(mod.register_forward_hook(put(("resid", l))))
        for l in mlp:
            hooks.append(self.layers[l - 1].mlp.down_proj.register_forward_pre_hook(
                lambda _m, i, l=l: got.__setitem__(("mlp", l), i[0])))
        for l in attn:
            hooks.append(self.layers[l - 1].self_attn.register_forward_hook(
                lambda _m, _i, o, l=l: got.__setitem__(("attn", l), o[1])))
        try:
            yield got
        finally:
            for h in hooks:
                h.remove()

    @contextlib.contextmanager
    def _eager(self, on):
        """Switch to eager attention for a pass that returns attention probabilities."""
        if not on:
            yield
            return
        before = self.model.config._attn_implementation
        self.model.set_attn_implementation("eager")
        try:
            yield
        finally:
            self.model.set_attn_implementation(before)

    # ---- generation ----
    @torch.no_grad()
    def generate(self, items, max_tokens, temperature=1.0):
        """items: [(prompt, sample_index)]. Returns [{text, n_tokens, cut}] in order."""
        out = [None] * len(items)
        order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
        for b in range(0, len(order), self.gen_batch):
            idx = order[b:b + self.gen_batch]
            for i, row in zip(idx, self._generate_batch([items[i] for i in idx], max_tokens, temperature)):
                out[i] = row
        return out

    def _generate_batch(self, items, max_tokens, temperature):
        """Sample a batch token by token with a KV cache, each row with its own fixed noise."""
        texts = [chat_prompt(self.tok, p) for p, _ in items]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
        mask = enc["attention_mask"]
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        gens = [torch.Generator(device=self.device).manual_seed(_seed(p, j)) for p, j in items]
        B, V = len(items), self.model.config.vocab_size
        res = self.model(input_ids=enc["input_ids"], attention_mask=mask, position_ids=pos, use_cache=True,
                         logits_to_keep=1)
        past, logits = res.past_key_values, res.logits[:, -1]
        done = torch.zeros(B, dtype=torch.bool, device=self.device)
        seqs = [[] for _ in range(B)]
        for _ in range(max_tokens):
            # Gumbel-max with per-row noise: exact sampling from softmax(logits / T), reproducible per row.
            noise = torch.stack([torch.rand(V, generator=g, device=self.device) for g in gens])
            noise = -torch.log(-torch.log(noise.clamp(1e-10, 1 - 1e-7)))
            nxt = (logits.float() / temperature + noise).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.tok.pad_token_id), nxt)
            for r in range(B):
                if not done[r]:
                    t = int(nxt[r])
                    if t in self.eos:
                        done[r] = True
                    else:
                        seqs[r].append(t)
            if bool(done.all()):
                break
            mask = torch.cat([mask, (~done).long()[:, None]], 1)
            pos = pos[:, -1:] + 1
            res = self.model(input_ids=nxt[:, None], attention_mask=mask, position_ids=pos, past_key_values=past,
                             use_cache=True)
            past, logits = res.past_key_values, res.logits[:, -1]
        return [{"text": self.tok.decode(s, skip_special_tokens=True), "n_tokens": len(s),
                 "cut": not bool(done[r])} for r, s in enumerate(seqs)]

    @torch.no_grad()
    def answer_activations(self, prompts, answers, layers, mlp, max_answer_tokens=8192):
        """Per answer: the residual (and MLP input) at the last prompt token, and averaged over the answer."""
        resid_l = list(layers)
        mlp_l = [l for l in layers if l >= 1] if mlp else []
        keys = [("resid", l) for l in resid_l] + [("mlp", l) for l in mlp_l]
        out = {k: ([], []) for k in keys}
        for p, a in zip(prompts, answers):
            prefix = self.ids(chat_prompt(self.tok, p))
            full = self.ids(chat_prompt(self.tok, p, answer=a))
            s = len(prefix)
            end = min(len(full), s + max_answer_tokens)
            ids = torch.tensor([full[:end]], device=self.device)
            with self._capture(resid=resid_l, mlp=mlp_l) as got:
                self.model.model(input_ids=ids)
            for k in keys:
                h = got[k][0].float()
                out[k][0].append(h[s - 1].cpu().numpy())
                out[k][1].append((h[s:end].mean(0) if end > s else torch.full_like(h[0], float("nan"))).cpu().numpy())
        return {k: (np.stack(v[0]), np.stack(v[1])) for k, v in out.items()}

    # ---- teacher-forced reads ----
    def encode(self, texts=None, chats=None):
        """Token ids per text, and for chats where the last message's tokens start (if it's the assistant's).
        Raw texts get a BOS token; chats are templated and encoded exactly as the eval encodes prompts."""
        seqs, starts = [], []
        if texts is not None:
            for t in texts:
                seqs.append(self.tok(t)["input_ids"])
                starts.append(None)
        else:
            for c in chats:
                ids = self.ids(self.tok.apply_chat_template(c, tokenize=False))
                start = None
                if c and c[-1].get("role") == "assistant":
                    pre = self.ids(self.tok.apply_chat_template(c[:-1], tokenize=False, add_generation_prompt=True))
                    if ids[:len(pre)] == pre:
                        start = len(pre)
                seqs.append(ids)
                starts.append(start)
        return seqs, starts

    @torch.no_grad()
    def teacher_forced(self, seqs, out_dir, token_logprobs=False, topk=0, hidden=(), mlp=(), attn=()):
        """Write the requested arrays for each sequence to out_dir as right-padded .npy files."""
        n, L = len(seqs), max(map(len, seqs))
        d, ff = self.model.config.hidden_size, self.model.config.intermediate_size
        H = self.model.config.num_attention_heads
        def mm(name, shape, dtype, fill):
            return _memmap(out_dir / f"{name}.npy", shape, dtype, fill)

        arrays = {}
        if token_logprobs:
            arrays["token_logprobs"] = mm("token_logprobs", (n, L), np.float32, np.nan)
        if topk:
            arrays["topk_logprobs"] = mm("topk_logprobs", (n, L, topk), np.float32, np.nan)
            arrays["topk_ids"] = mm("topk_ids", (n, L, topk), np.int32, -1)
        for l in hidden:
            arrays[("resid", l)] = mm(f"hidden_L{l}", (n, L, d), np.float32, 0)
        for l in mlp:
            arrays[("mlp", l)] = mm(f"mlp_act_L{l}", (n, L, ff), np.float32, 0)
        for l in attn:
            arrays[("attn", l)] = mm(f"attn_L{l}", (n, H, L, L), np.float32, 0)

        need_logits = token_logprobs or topk
        order = sorted(range(n), key=lambda i: len(seqs[i]))
        batches, cur = [], []
        for i in order:  # batches of similar length, up to tf_batch_tokens padded tokens
            if cur and (len(cur) + 1) * len(seqs[i]) > self.tf_batch_tokens or (attn and cur):
                batches.append(cur)
                cur = []
            cur.append(i)
        if cur:
            batches.append(cur)
        with self._eager(bool(attn)):
            for batch in batches:
                w = max(len(seqs[i]) for i in batch)
                ids = torch.full((len(batch), w), self.tok.pad_token_id, dtype=torch.long)
                am = torch.zeros_like(ids)
                for j, i in enumerate(batch):
                    ids[j, :len(seqs[i])] = torch.tensor(seqs[i])
                    am[j, :len(seqs[i])] = 1
                ids, am = ids.to(self.device), am.to(self.device)
                with self._capture(resid=hidden, mlp=mlp, attn=attn) as got:
                    hs = self.model.model(input_ids=ids, attention_mask=am).last_hidden_state
                for j, i in enumerate(batch):
                    m = len(seqs[i])
                    for key, arr in arrays.items():
                        if isinstance(key, tuple):
                            v = got[key][j].float().cpu().numpy()
                            if key[0] == "attn":
                                arr[i, :, :m, :m] = v[:, :m, :m]
                            else:
                                arr[i, :m] = v[:m]
                    if need_logits:
                        for c in range(0, m - 1, 1024):  # logits in chunks: the vocabulary is large
                            e = min(c + 1024, m - 1)
                            lp = torch.log_softmax(self.model.lm_head(hs[j, c:e]).float(), -1)
                            if token_logprobs:
                                tgt = ids[j, c + 1:e + 1]
                                arrays["token_logprobs"][i, c + 1:e + 1] = lp.gather(-1, tgt[:, None])[:, 0].cpu().numpy()
                            if topk:
                                v, k = lp.topk(topk, -1)
                                arrays["topk_logprobs"][i, c + 1:e + 1] = v.cpu().numpy()
                                arrays["topk_ids"][i, c + 1:e + 1] = k.int().cpu().numpy()
                del got, hs
        files = {}
        for key, arr in arrays.items():
            arr.flush()
            files[Path(arr.filename).name] = list(arr.shape)
        return files


def _memmap(path, shape, dtype, fill):
    """A .npy file on disk, filled with fill, written to in place (so big outputs never sit in RAM)."""
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    if fill != 0:
        arr[...] = fill
    return arr


def estimate_bytes(seqs, cfg, token_logprobs, topk, hidden, mlp, attn):
    """How many bytes a teacher-forced pass would write, checked before running it."""
    n, L = len(seqs), max(map(len, seqs))
    per_tok = (4 if token_logprobs else 0) + 8 * topk + 4 * cfg.hidden_size * len(hidden) \
        + 4 * cfg.intermediate_size * len(mlp)
    return n * L * per_tok + len(attn) * n * cfg.num_attention_heads * L * L * 4
