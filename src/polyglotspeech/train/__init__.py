"""LoRA fine-tuning. Running it requires the optional ``train`` extra.

``config`` and ``hub`` work without PyTorch; ``collator`` and ``runner`` import PyTorch,
transformers and peft only when they are used.
"""
