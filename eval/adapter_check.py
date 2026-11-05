"""Does the LoRA adapter change anything? Compares the base model with and without it.

Loads the model the way the app's local backend does (fp16 on MPS or CUDA, float32 on CPU). The
weight update and logit change show whether a difference could be hiding in rounding. For each premise it
writes an opening with the same seed three ways: base, base again (the comparison is only meaningful
if this repeats exactly) and base + adapter. It also reports the size of the adapter's weight update
relative to the base weights it modifies, and how far it moves the next-token logits.

Run from the project root (needs requirements-local.txt; downloads the base model):
    python -m eval.adapter_check
"""
import json
from pathlib import Path

import torch
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.llm import build_messages
from app.main import IDEAS

BASE = "unsloth/Llama-3.2-3B-Instruct"
ADAPTER = "RohanBabbar/lora-finetuned-mood-story"
MAX_NEW_TOKENS = 120
RESULTS = Path(__file__).parent / "results"


def weight_update_share(model):
    """Size of the LoRA update as a share of the weights it modifies (Frobenius norms)."""
    update, base = 0.0, 0.0
    for module in model.modules():
        if isinstance(module, LoraLayer):
            for name in module.lora_A:
                delta = module.lora_B[name].weight.float() @ module.lora_A[name].weight.float() * module.scaling[name]
                update += delta.pow(2).sum().item()
                base += module.get_base_layer().weight.float().pow(2).sum().item()
    return (update / base) ** 0.5


def write(model, tokenizer, inputs, seed):
    torch.manual_seed(seed)
    output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=0.85, top_p=0.95,
                            repetition_penalty=1.1, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(model, ADAPTER).eval()
    share = weight_update_share(model)

    rows = []
    for i, (premise, genre, mood) in enumerate(IDEAS):
        inputs = tokenizer.apply_chat_template(build_messages(premise, genre, mood), add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True).to(device)
        seed = 1000 + i
        with_adapter = write(model, tokenizer, inputs, seed)
        logits_on = model(**inputs).logits[0, -1]
        with model.disable_adapter():
            base = write(model, tokenizer, inputs, seed)
            base_again = write(model, tokenizer, inputs, seed)
            other_seed = write(model, tokenizer, inputs, seed + 1)
            logits_off = model(**inputs).logits[0, -1]
        rows.append({"premise": premise, "seed": seed, "base_repeats": base == base_again,
                     "adapter_identical": with_adapter == base, "other_seed_differs": other_seed != base,
                     "max_logit_change": (logits_on - logits_off).abs().max().item(),
                     "logit_range": (logits_off.max() - logits_off.min()).item(),
                     "base": base, "with_adapter": with_adapter})
        print(f"[{i + 1}/{len(IDEAS)}] identical={rows[-1]['adapter_identical']} "
              f"repeats={rows[-1]['base_repeats']}", flush=True)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "adapter_check.json").write_text(json.dumps({"weight_update_share": share, "rows": rows}, indent=2))
    count = lambda key: sum(r[key] for r in rows)
    lines = [(f"# LoRA adapter check\n\n`{ADAPTER}` on `{BASE}`, {device} {dtype}, up to {MAX_NEW_TOKENS} new tokens "
             "per opening, same seed for each comparison.\n"),
             "| Check | Result |", "|---|---|",
             f"| Openings identical with and without the adapter | {count('adapter_identical')}/{len(rows)} |",
             f"| Control: base model repeats itself with the same seed | {count('base_repeats')}/{len(rows)} |",
             f"| Control: a different seed changes the output | {count('other_seed_differs')}/{len(rows)} |",
             f"| Adapter weight update, share of the weights it modifies | {share:.4%} |",
             f"| Largest next-token logit change | {max(r['max_logit_change'] for r in rows):.4f} |",
             f"| Next-token logit range, for scale | {min(r['logit_range'] for r in rows):.1f} or more |"]
    (RESULTS / "adapter_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
