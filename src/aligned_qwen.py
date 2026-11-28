"""Qwen adapter; imports author preprocessing and scoring, never edits author files.

P = prompt length, T = scored answer length, S = P+T, N = image token count.
All forwards use the SAME full_ids [1,S] and mRoPE position_ids [3,1,S].
Salience preserves author consumed-answer queries [P,S); prediction logits use
[P-1,S-1). Per-layer hooks immediately reduce weights instead of retaining L*S*S.
"""
import sys
import hashlib
import torch
from common import AUTHOR
sys.path.insert(0, str(AUTHOR))
from lvlm.qwen25vl import Qwen25VL
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def trim_termination(ids, eos_ids):
    raw = ids.clone()
    end = ids.shape[1]
    while end and int(ids[0, end - 1]) in eos_ids:
        end -= 1
    return raw[:, :end], raw[:, end:]


def original_positions(model, full_ids, image_grid, base_mask):
    pos, _ = model.model.get_rope_index(full_ids, image_grid_thw=image_grid,
                                       attention_mask=base_mask)
    assert pos.shape == (3, 1, full_ids.shape[1])
    return pos


@torch.inference_mode()
def forward_record(model, kwargs, p, vision_indices, layer_range, masked_indices=None):
    """Return prediction logits [T,V] on CPU and actual self-attention evidence."""
    s = kwargs["input_ids"].shape[1]
    t = s - p
    assert t > 0 and p > 0
    n = vision_indices.numel()
    assert n > 0 and (vision_indices < p - 1).all()
    masked = [] if masked_indices is None else masked_indices.tolist()
    evidence = {"layer_salience": [], "masked_attention_max_by_layer": [],
                "position_assertions": 0, "prediction_positions": list(range(p-1, s-1)),
                "consumed_attention_queries": list(range(p, s))}
    handles = []
    layers = model.model.language_model.layers
    assert 0 <= layer_range[0] < layer_range[1] <= len(layers)
    # HF 4.57 passes text-only position_ids=None into each attention module;
    # multimodal positions have already become the shared cosine/sine tensors.
    expected_rotary = model.model.language_model.rotary_emb(
        model.get_input_embeddings()(kwargs["input_ids"]), kwargs["position_ids"])

    def pre_hook(module, args, call_kwargs):
        actual_rotary = call_kwargs["position_embeddings"]
        assert all(torch.equal(a, b) for a, b in zip(actual_rotary, expected_rotary)), "mRoPE changed at attention module"
        evidence["position_assertions"] += 1

    def make_post(i):
        def post_hook(module, args, output):
            weights = output[1]  # eager attention [1,A,S,S], actual forward tensor
            assert weights is not None and weights.shape[-2:] == (s, s)
            if layer_range[0] <= i < layer_range[1]:
                # Retain only [A,T,N] answer-to-vision blocks, not [A,S,S].
                # Preserve author layer -> head -> query mean order and dtype.
                values = weights[:, :, p:, :].index_select(-1, vision_indices)
                evidence["layer_salience"].append(values[0].detach().cpu())
            if masked:
                values = weights[:, :, p-1:s-1, :].index_select(-1, masked_indices)
                evidence["masked_attention_max_by_layer"].append(float(values.abs().max()))
        return post_hook
    try:
        for i, layer in enumerate(layers):
            handles.append(layer.self_attn.register_forward_pre_hook(pre_hook, with_kwargs=True))
            handles.append(layer.self_attn.register_forward_hook(make_post(i)))
        output = model(**kwargs, use_cache=False, output_attentions=False, return_dict=True)
        logits = output.logits[0, p-1:s-1].detach().float().cpu()
        assert logits.shape[0] == t and torch.isfinite(logits).all()
        evidence["salience"] = torch.stack(evidence.pop("layer_salience")).mean(0).mean(0).mean(0).float()
        assert evidence["salience"].shape == (n,)
        assert evidence["position_assertions"] == len(layers)
        return logits, evidence
    finally:
        for handle in handles:
            handle.remove()


class AlignedQwen(Qwen25VL):
    def __init__(self, cfg):
        self.cfg = cfg
        self.context = None
        super().__init__()

    def build_model(self):
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.cfg["model_path"], local_files_only=True, torch_dtype="auto",
            low_cpu_mem_usage=True, attn_implementation="eager", device_map={"": 0})
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(self.cfg["model_path"], local_files_only=True,
            min_pixels=self.cfg["min_pixels"], max_pixels=self.cfg["max_pixels"], use_fast=self.cfg["processor_use_fast"])
        self.tokenizer = self.processor.tokenizer
        self.vision_start_token_id = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self.vision_end_token_id = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")

    @torch.inference_mode()
    def generate_answer(self, image, question):
        inputs = self._prepare_inputs(image, question)  # unchanged author preprocessing
        self.model.model.rope_deltas = None
        full = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.cfg["max_new_tokens"])
        assert torch.equal(full[:, :inputs.input_ids.shape[1]], inputs.input_ids)
        raw = full[:, inputs.input_ids.shape[1]:]
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        if self.tokenizer.pad_token_id is not None:
            eos.add(self.tokenizer.pad_token_id)
        scored, removed = trim_termination(raw, eos)
        assert scored.numel() > 0, "Empty answer after actual termination tokens removed"
        answer = self.processor.decode(raw[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        self.generation = {"raw_ids": raw.cpu().tolist(), "scored_ids": scored.cpu().tolist(),
            "prompt_ids": inputs.input_ids.cpu().tolist(),
            "pixel_values_sha256": hashlib.sha256(inputs.pixel_values.cpu().numpy().tobytes()).hexdigest(),
            "removed_actual_termination_ids": removed.cpu().tolist(),
            "termination": "eos" if removed.numel() else "max_length_or_other",
            "tokens": self.tokenizer.convert_ids_to_tokens(scored[0].tolist())}
        return answer, scored

    def get_logits(self, image, question, generated_ids):
        inputs = self._prepare_inputs(image, question)
        assert inputs.input_ids.cpu().tolist() == self.generation["prompt_ids"]
        assert hashlib.sha256(inputs.pixel_values.cpu().numpy().tobytes()).hexdigest() == self.generation["pixel_values_sha256"]
        p = inputs.input_ids.shape[1]
        full_ids = torch.cat([inputs.input_ids, generated_ids], dim=1)
        assert torch.equal(full_ids[:, p:], generated_ids)
        base_mask = torch.cat([inputs.attention_mask, torch.ones_like(generated_ids)], dim=1)
        vision = (full_ids[0] == self.model.config.image_token_id).nonzero(as_tuple=True)[0]
        expected_n = int(inputs.image_grid_thw.prod()) // self.model.config.vision_config.spatial_merge_size**2
        assert vision.numel() == expected_n
        assert torch.equal(vision, torch.arange(vision[0], vision[-1]+1, device=vision.device))
        pos = original_positions(self.model, full_ids, inputs.image_grid_thw, base_mask)
        kwargs = {"input_ids": full_ids, "attention_mask": base_mask,
            "position_ids": pos, "pixel_values": inputs.pixel_values,
            "image_grid_thw": inputs.image_grid_thw}
        logits, evidence = forward_record(self.model, kwargs, p, vision,
            (self.cfg["layer_start"], self.cfg["layer_end"]))
        self.context = {"kwargs": kwargs, "p": p, "vision": vision,
                        "baseline": logits, "original_evidence": evidence}
        return logits

    def controlled_forward(self, ratio):
        c = self.context
        assert c is not None
        k = 0 if ratio == 0 else max(1, int(c["vision"].numel() * ratio))
        relative = torch.topk(c["original_evidence"]["salience"].to(c["vision"].device), k).indices
        masked_indices = c["vision"][relative]
        kwargs = dict(c["kwargs"])
        kwargs["attention_mask"] = kwargs["attention_mask"].clone()
        kwargs["attention_mask"][0, masked_indices] = 0
        assert int((kwargs["attention_mask"] == 0).sum()) == k
        assert torch.equal(kwargs["input_ids"], c["kwargs"]["input_ids"])
        assert torch.equal(kwargs["position_ids"], c["kwargs"]["position_ids"])
        logits, evidence = forward_record(self.model, kwargs, c["p"], c["vision"],
            (self.cfg["layer_start"], self.cfg["layer_end"]), masked_indices)
        if k:
            assert len(evidence["masked_attention_max_by_layer"]) == len(self.model.model.language_model.layers)
            assert max(evidence["masked_attention_max_by_layer"]) <= self.cfg["masked_attention_atol"]
        return logits, evidence, masked_indices.cpu()

    def get_logits_masked(self, image, question, generated_ids, topk_ratio, layer_range):
        assert layer_range == (self.cfg["layer_start"], self.cfg["layer_end"])
        assert torch.equal(self.context["kwargs"]["input_ids"][:, self.context["p"]:], generated_ids)
        logits, evidence, indices = self.controlled_forward(topk_ratio)
        self.masked_evidence, self.masked_indices, self.masked_logits = evidence, indices, logits
        return logits
