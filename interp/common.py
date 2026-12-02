"""Shared loader for interpretability work on the HF tagger (plain BertModel + linear head)."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, BertConfig, BertModel

MODEL_DIR = Path('/private/tmp/claude-501/-Users-rajarshichatterjee-Desktop-CL2-Project-cl2-disfluency-restoration-main/'
                 '0fbad256-1247-428c-9c27-bdf375f829bc/scratchpad/models/tagger')


class Tagger(torch.nn.Module):
    def __init__(self, folder=MODEL_DIR):
        super().__init__()
        info = json.loads((Path(folder) / 'labels.json').read_text())
        self.labels = info['labels']
        cfg = BertConfig.from_pretrained(folder)
        cfg._attn_implementation = 'eager'
        self.encoder = BertModel(cfg, add_pooling_layer=False)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, len(self.labels))
        missing = self.load_state_dict(load_file(Path(folder) / 'model.safetensors'), strict=True)
        self.tok = AutoTokenizer.from_pretrained(folder)
        self.eval()

    def encode(self, words):
        """[CLS] words [SEP]; returns ids, first-piece position of each word, piece->word map."""
        ids, pos, owner = [self.tok.cls_token_id], [], [-1]
        for i, w in enumerate(words):
            p = self.tok.encode(w.lower(), add_special_tokens=False) or [self.tok.unk_token_id]
            pos.append(len(ids)); ids += p; owner += [i] * len(p)
        ids.append(self.tok.sep_token_id); owner.append(-1)
        return torch.tensor([ids]), pos, owner

    @torch.no_grad()
    def tag(self, words):
        ids, pos, _ = self.encode(words)
        h = self.encoder(input_ids=ids).last_hidden_state[0, pos]
        return [self.labels[k] for k in self.head(h).argmax(-1)]
