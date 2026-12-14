#!/usr/bin/env python3
"""LoRA de Qwen3-1.7B con el dataset de Zenith. Pensado para una T4 de Colab.

    pip install peft
    python3 entrenar.py datos.jsonl salida/ herramientas.json

La T4 no tiene bf16: el modelo base va en fp16 congelado y los adaptadores en
fp32, que es lo que pide el escalado de gradientes de fp16.
"""

from __future__ import annotations

import json
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

BASE = "Qwen/Qwen3-1.7B"
MAX_TOKENS = 1536


def main() -> None:
    datos, salida = sys.argv[1], sys.argv[2]
    tok = AutoTokenizer.from_pretrained(BASE)
    herramientas = json.load(open(sys.argv[3]))

    ejemplos = []
    for linea in open(datos):
        e = json.loads(linea)
        # Los argumentos van como texto JSON en el formato OpenAI; la plantilla de Qwen los quiere como objeto.
        mensajes = [
            m | {"tool_calls": [{"type": "function", "function": {"name": c["function"]["name"],
                                 "arguments": json.loads(c["function"]["arguments"])}} for c in m["tool_calls"]]}
            if m.get("tool_calls") else m
            for m in e["messages"]
        ]
        # Un ejemplo por turno del asistente, cortando la conversación en él. La plantilla de
        # Qwen3 solo pinta el <think></think> vacío en el último turno, y en inferencia (con
        # enable_thinking=False) siempre lo pone: así el entrenamiento ve lo mismo que Aster.
        for i, m in enumerate(mensajes):
            if m["role"] != "assistant":
                continue
            completo = tok.apply_chat_template(mensajes[:i + 1], tools=herramientas, tokenize=False, enable_thinking=False)
            prefijo = tok.apply_chat_template(mensajes[:i], tools=herramientas, tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)
            # Si la plantilla pintara distinto el inicio, la máscara cortaría en mal sitio: mejor reventar.
            assert completo.startswith(prefijo), "la plantilla no conserva el prefijo"
            ids_prefijo = tok(prefijo, add_special_tokens=False)["input_ids"]
            ids = tok(completo, add_special_tokens=False)["input_ids"][:MAX_TOKENS]
            # Solo se aprende el turno del asistente, no el prompt ni lo anterior.
            etiquetas = [-100] * len(ids_prefijo) + ids[len(ids_prefijo):]
            ejemplos.append({"input_ids": ids, "labels": etiquetas[:len(ids)]})
    print("último ejemplo renderizado:\n", completo[len(prefijo) - 300:])
    print(f"{len(ejemplos)} ejemplos, máx {max(len(e['input_ids']) for e in ejemplos)} tokens")

    modelo = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map="cuda")
    modelo.gradient_checkpointing_enable()
    modelo.enable_input_require_grads()
    modelo = get_peft_model(modelo, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    for p in modelo.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    modelo.print_trainable_parameters()

    def juntar(lote):
        largo = max(len(e["input_ids"]) for e in lote)
        relleno = tok.pad_token_id
        return {
            "input_ids": torch.tensor([e["input_ids"] + [relleno] * (largo - len(e["input_ids"])) for e in lote]),
            "labels": torch.tensor([e["labels"] + [-100] * (largo - len(e["labels"])) for e in lote]),
            "attention_mask": torch.tensor([[1] * len(e["input_ids"]) + [0] * (largo - len(e["input_ids"])) for e in lote]),
        }

    Trainer(
        model=modelo,
        args=TrainingArguments(
            output_dir=f"{salida}/ckpt", num_train_epochs=1, per_device_train_batch_size=2,
            gradient_accumulation_steps=8, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=15,
            fp16=True, logging_steps=10, save_strategy="no", report_to=[], remove_unused_columns=False,
        ),
        train_dataset=ejemplos,
        data_collator=juntar,
    ).train()

    fusionado = modelo.merge_and_unload()
    fusionado = fusionado.to(torch.float16)
    fusionado.save_pretrained(f"{salida}/fusionado")
    tok.save_pretrained(f"{salida}/fusionado")


if __name__ == "__main__":
    main()
