# LoRA adapter check

`RohanBabbar/lora-finetuned-mood-story` on `unsloth/Llama-3.2-3B-Instruct`, mps torch.float16, up to 120 new tokens per opening, same seed for each comparison.

| Check | Result |
|---|---|
| Openings identical with and without the adapter | 6/8 |
| Control: base model repeats itself with the same seed | 8/8 |
| Control: a different seed changes the output | 8/8 |
| Adapter weight update, share of the weights it modifies | 0.0060% |
| Largest next-token logit change | 0.0234 |
| Next-token logit range, for scale | 25.7 or more |
