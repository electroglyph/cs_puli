"""Run with the original checkpoint's Python dependencies. Optional test tooling."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import chat
from streaming import Stream

tokenizer = chat.AutoTokenizer.from_pretrained(chat.here, local_files_only=True)
model, head = chat.load()
fixtures = []
for prompt in ["What is 2 + 2?", "Name the capital of France."]:
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, return_dict=False,
        reasoning_effort="low", current_date="2026-12-28", add_generation_prompt=True)
    stream = Stream(model, head, len(ids) + 64)
    output = list(stream.generate(chat.torch.tensor([ids], device="cuda"), 64, 128, recover=False))
    fixtures.append(dict(prompt=prompt, ids=ids, output=output))
Path(sys.argv[2]).write_text(json.dumps(fixtures, indent=2))
