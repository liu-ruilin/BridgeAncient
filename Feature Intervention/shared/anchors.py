import torch


def token_at(offsets, char):
    return next(i for i in range(len(offsets) - 1, -1, -1) if offsets[i][0] <= char < offsets[i][1])


def pack(rows, pad):
    lengths = torch.tensor([len(row["ids"]) for row in rows], dtype=torch.long, device="cuda")
    ids = torch.full((len(rows), max(len(row["ids"]) for row in rows)), pad, dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, :len(row["ids"])] = torch.tensor(row["ids"])
    ids = ids.cuda()
    batch = torch.arange(len(rows), device="cuda")
    mask = (torch.arange(ids.shape[1], device="cuda")[None, :] < lengths[:, None]).long()
    positions = torch.tensor([[row["focus"], row["end"]] for row in rows], device="cuda")
    return dict(input_ids=ids, attention_mask=mask, use_cache=False), batch, lengths - 1, positions

