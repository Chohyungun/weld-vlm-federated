"""Qwen model loading, adapter exchange, SFT loss and generation."""

from __future__ import annotations
import time
import torch
from fl.followup import adapter_digest
from vlm.coords import CoordCfg
from vlm.loss_norm import supervised_ce_sum
from vlm.pilot_vlm import _encode, _load_model, load_prompt, make_optimizer
from vlm.followup_supervision import input_prompt, task_weighted_loss


class QwenBackend:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model, self.proc = _load_model(
            cfg["model_id"],
            init_seed=cfg["seed"],
            revision=cfg["model_revision"],
            processor_kwargs=cfg["processor_kwargs"],
        )
        self.prompt, prompt_sha = load_prompt(cfg["prompt_path"])
        if prompt_sha != cfg["prompt_text_sha"]:
            raise ValueError("Prompt content changed")
        self.optimizer = make_optimizer(self.model)
        self.device = next(self.model.parameters()).device
        trainable = {
            n.replace(".default.", ".").removeprefix("base_model.model.")
            for n, p in self.model.named_parameters()
            if p.requires_grad
        }
        payload = {k.removeprefix("base_model.model.") for k in self.adapter()}
        if trainable != payload:
            raise ValueError("Trainable parameters and exchanged adapter keys differ")

    def adapter(self):
        from peft import get_peft_model_state_dict

        return {
            k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(self.model).items()
        }

    def inject(self, state):
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(self.model, state)
        if adapter_digest(self.adapter()) != adapter_digest(state):
            raise ValueError("Adapter injection mismatch")

    def loss(self, row):
        prompt = input_prompt(self.prompt, row, self.cfg.get("metadata_input", False))
        enc, labels, prompt_len = _encode(
            self.proc,
            row,
            prompt,
            chat_template_kwargs=self.cfg["chat_template_kwargs"],
            coord_cfg=CoordCfg(coord_space=self.cfg["coord_space"]),
            recipe=self.cfg["recipe"],
        )
        enc = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in enc.items()}
        labels = labels.to(self.device)
        n_keep = int(labels.shape[1] - prompt_len + 1)
        out = self.model(**enc, logits_to_keep=n_keep)
        if self.cfg.get("loss_normalization") == "image_task_weighted":
            from vlm.pilot_vlm import build_target
            from vlm.coords import ImageGeom

            target = build_target(
                row,
                ImageGeom(orig_w=row["width_px"], orig_h=row["height_px"]),
                CoordCfg(coord_space=self.cfg["coord_space"]),
                recipe=self.cfg["recipe"],
            )
            encoded = self.proc.tokenizer(
                target, add_special_tokens=False, return_offsets_mapping=True
            )
            supervised = labels[0, prompt_len:]
            ids = encoded["input_ids"]
            if supervised[: len(ids)].tolist() != ids:
                raise ValueError("SFT target tokens do not match encoded supervision boundary")
            boundary = target.index("\n")
            n_json = sum(end <= boundary for start, end in encoded["offset_mapping"])
            return task_weighted_loss(
                out.logits[:, :-1],
                supervised,
                n_json,
                example_weight=row["loss_weight"],
                json_weight=self.cfg["json_loss_weight"],
            )
        return supervised_ce_sum(out.logits[:, :-1], labels[:, -(n_keep - 1) :])

    def generate(self, row, image_override=None):
        from PIL import Image
        from vlm.export_model import _eos_ids

        self.model.eval()
        if image_override is None:
            with Image.open(row["image_path"]) as source:
                img = source.convert("RGB")
        else:
            img = image_override.convert("RGB")
            if img.size != (row["width_px"], row["height_px"]):
                raise ValueError("Intervention changed geometry")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {
                        "type": "text",
                        "text": input_prompt(
                            self.prompt, row, self.cfg.get("metadata_input", False)
                        ),
                    },
                ],
            }
        ]
        enc = self.proc.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            **self.cfg["chat_template_kwargs"],
        )
        enc = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in enc.items()}
        start_len = enc["input_ids"].shape[1]
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **enc,
                do_sample=False,
                num_beams=1,
                max_new_tokens=self.cfg["validation"]["max_new_tokens"],
            )
        torch.cuda.synchronize()
        tail = output[0, start_len:].tolist()
        eos = _eos_ids(self.model, self.proc.tokenizer)
        result = {
            "image_id": row["image_id"],
            "text": self.proc.tokenizer.decode(tail, skip_special_tokens=True),
            "n_new_tokens": len(tail),
            "stop": "eos" if tail and tail[-1] in eos else "length_or_other",
            "seconds": time.perf_counter() - start,
        }
        del output, enc
        return result
