---
title: PolyglotSpeech Studio
emoji: 🎙️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: app.py
license: mit
header: mini
short_description: Speech to text in Polish, English and Turkish
startup_duration_timeout: 1h
models:
  - CohereLabs/cohere-transcribe-2.0
  - turkish-sa-asr/bitig-large-v1.0
preload_from_hub:
  - CohereLabs/cohere-transcribe-2.0 model.safetensors,config.json,generation_config.json,processor_config.json,tokenizer.json,tokenizer_config.json,special_tokens_map.json,chat_template.jinja e7a14c47621a0b2f905fe22e42f601ac0e218201
  - turkish-sa-asr/bitig-large-v1.0 model.safetensors,config.json,generation_config.json,preprocessor_config.json,processor_config.json,tokenizer.json,tokenizer_config.json,ct2/config.json,ct2/model.bin,ct2/preprocessor_config.json,ct2/tokenizer.json,ct2/vocabulary.json 6c33b0f0d82c4822eaf6ec9258ef37c494d85ec3
---

# PolyglotSpeech Studio

Speak or open a recording of at most 59 seconds in **Polish, English or Turkish**, and get the text.

- **Code, measurements and limits:** [github.com/MuhammedCanOzkesemen/polyglotspeech](https://github.com/MuhammedCanOzkesemen/polyglotspeech)
- **It makes mistakes.** Always read the text. Single words are its weakest case: in our two trials with a Polish speaker, 21 of 40 were right each time.
- **Your voice** is sent to this Space, transcribed in memory and not stored by the program. Use only your own voice, and say nothing personal or
  confidential. [Privacy](https://github.com/MuhammedCanOzkesemen/polyglotspeech/blob/main/docs/privacy.md)
- **No account is needed.** Hugging Face gives every visitor some GPU time a day. When it is used up, the demo goes on without a GPU, which can take longer.
- **Models:** [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) for Polish and English,
  [Bitig Large 1.0](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0) for Turkish, both Apache 2.0. They were chosen by measurement and not trained by this project.
