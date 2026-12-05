"""Records Hugging Face's tokenization of the rendered Llama 3.2 plain-chat prompts, which
LlamaTemplateTokenizationAccelTest compares the engine's token ids against.

The Hugging Face tokenizer gives the same ids as llama.cpp on every prompt tokenize_llama_cpp.sh
records (checked when these were made), and needs no llama.cpp build.

    python3 tokenize_hf.py <tokenizer.json of any Llama 3.x Instruct model>   # needs `tokenizers`
"""
import json
import os
import sys

from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
tokenizer = Tokenizer.from_file(sys.argv[1])
for name in ["llama-3.2/chat_user_only", "llama-3.2/chat_system_and_user", "llama-3.2/chat_multi_turn"]:
    text = open(os.path.join(HERE, name + ".txt")).read()
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    with open(os.path.join(HERE, name + ".hf-ids.txt"), "w") as f:
        f.write(json.dumps(ids) + "\n")
    print(name, len(ids))
