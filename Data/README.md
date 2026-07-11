# Datasets

## finetune_dataset.jsonl
- 131,215 SQuAD-style QA pairs (original DEPI dataset)
- Not tracked in git (38MB)

## conversational_train.jsonl + conversational_val.jsonl
- 40,342 conversations merged from 3 sources:
  - PersonaChat: 17,872 conversations
  - BlendedSkillTalk: 4,691 conversations
  - Empathetic Dialogues: 17,779 conversations
- Not tracked in git (30MB train, 3MB val)
- Regenerate by running: `python Data/prepare_conversational_dataset.py`
- Or download from Kaggle: search dataset `depi-conversations` by abdelrahmanx07

## How to get the model
- Download `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face
- Or ask a teammate for the `final_model/` folder contents
