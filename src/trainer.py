import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup
from .data_utils import fix_punct_spacing


def set_seed(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class IGTDataset(Dataset):

    def __init__(self, src, tgt, tokenizer, max_src_len=384, max_tgt_len=256):
        self.src = src
        self.tgt = tgt
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        x = self.tokenizer(
            self.src[idx],
            max_length=self.max_src_len,
            truncation=True,
            return_tensors="pt",
        )
        y = self.tokenizer(
            text_target=self.tgt[idx],
            max_length=self.max_tgt_len,
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": x["input_ids"].squeeze(0),
            "attention_mask": x["attention_mask"].squeeze(0),
            "labels": y["input_ids"].squeeze(0),
        }


def make_collate_fn(pad_token_id):
    def collate_fn(batch):
        return {
            "input_ids": torch.nn.utils.rnn.pad_sequence(
                [b["input_ids"] for b in batch],
                batch_first=True,
                padding_value=pad_token_id,
            ),
            "attention_mask": torch.nn.utils.rnn.pad_sequence(
                [b["attention_mask"] for b in batch],
                batch_first=True,
                padding_value=0,
            ),
            "labels": torch.nn.utils.rnn.pad_sequence(
                [b["labels"] for b in batch],
                batch_first=True,
                padding_value=-100,
            ),
        }

    return collate_fn


def run_training(
    model,
    tokenizer,
    src_list,
    tgt_list,
    device,
    epochs=5,
    lr=2e-4,
    label_smoothing=0.1,
    batch_size=2,
    grad_accum_steps=2,
    stage_name="Train",
    max_src_len=384,
    max_tgt_len=256,
):
    if not src_list:
        return
    g = torch.Generator()
    g.manual_seed(42)
    loader = DataLoader(
        IGTDataset(
            src_list,
            tgt_list,
            tokenizer,
            max_src_len=max_src_len,
            max_tgt_len=max_tgt_len,
        ),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )
    total_steps = max(1, (len(loader) // grad_accum_steps) * epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(10, total_steps // 10),
        num_training_steps=total_steps,
    )
    loss_fct = torch.nn.CrossEntropyLoss(
        ignore_index=-100, label_smoothing=label_smoothing
    )

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                ).logits
                loss = (
                    loss_fct(
                        logits.view(-1, logits.size(-1)),
                        batch["labels"].view(-1),
                    )
                    / grad_accum_steps
                )
            loss.backward()
            total_loss += loss.item() * grad_accum_steps

            if step % grad_accum_steps == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        print(
            f"  [{stage_name}] Epoch {epoch:02d}/{epochs:02d} | Loss: {total_loss / len(loader):.4f}"
        )


def generate_predictions(
    model,
    tokenizer,
    src_list,
    device,
    num_beams=4,
    max_src_len=384,
    max_tgt_len=256,
    batch_size=16,
    repetition_penalty=1.0,
):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(src_list), batch_size):
            batch_s = src_list[i : i + batch_size]
            inp = tokenizer(
                batch_s,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_src_len,
            ).to(device)
            out = model.generate(
                **inp, max_length=max_tgt_len, num_beams=num_beams, repetition_penalty=repetition_penalty
            )
            decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
            for raw in decoded:
                preds.append(fix_punct_spacing(raw.strip()))
    return preds
