import os
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class BinDataset(Dataset):
    """
    Memory-mapped PyTorch Dataset for pre-tokenized uint16 .bin files.
    Slices the token stream into non-overlapping (x, y) blocks shifted by 1 token
    for causal (next-token) language modeling.
    """

    def __init__(self, bin_path: str, block_size: int = 256, dtype=np.uint16):
        if not os.path.exists(bin_path):
            raise FileNotFoundError(f"Token binary file not found: {bin_path}")

        self.bin_path = bin_path
        self.block_size = block_size
        self.dtype = dtype

        # Compute total tokens from file size without keeping an open memmap handle
        # in __init__ (safer when DataLoader spawns multiple workers / DDP processes).
        item_size = np.dtype(self.dtype).itemsize
        self.num_tokens = os.path.getsize(self.bin_path) // item_size

        if self.num_tokens <= self.block_size:
            raise ValueError(
                f"File {bin_path} has only {self.num_tokens} tokens, "
                f"which is too small for block_size={self.block_size}."
            )

        # Lazily initialized per worker process inside __getitem__
        self.data = None

    def __len__(self) -> int:
        # Number of full non-overlapping blocks (leaving +1 token for the target shift)
        return (self.num_tokens - 1) // self.block_size

    def __getitem__(self, idx: int):
        # Open memmap once per worker process (prevents memory leaks with num_workers > 0)
        if self.data is None:
            self.data = np.memmap(self.bin_path, dtype=self.dtype, mode="r")

        start_idx = idx * self.block_size
        # Slice block_size + 1 tokens and cast uint16 -> int64 (torch.long) for nn.Embedding
        chunk = torch.from_numpy(
            self.data[start_idx : start_idx + self.block_size + 1].astype(np.int64)
        )
        x = chunk[:-1]  # Input sequence:  [block_size]
        y = chunk[1:]   # Target sequence: [block_size] (shifted right by 1)
        return x, y


def create_dataloaders(
    train_bin: str,
    val_bin: str,
    block_size: int = 256,
    batch_size: int = 32,
    num_workers: int = 2,
):
    """Helper to build train and validation DataLoaders cleanly from train.py."""
    train_dataset = BinDataset(train_bin, block_size=block_size)
    val_dataset = BinDataset(val_bin, block_size=block_size)

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,  # Keeps batch shapes uniform for torch.compile / DDP
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader


if __name__ == "__main__":
    # Only runs when executing `python dataset.py` directly (safe when imported by train.py)
    parser = argparse.ArgumentParser(description="Verify TinyStories BinDataset & DataLoader")
    parser.add_argument("--train_bin", type=str, default="train.bin", help="Path to train.bin")
    parser.add_argument("--val_bin", type=str, default="val.bin", help="Path to val.bin")
    parser.add_argument("--block_size", type=int, default=256, help="Context window length (default: 256)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    args = parser.parse_args()

    train_loader, val_loader = create_dataloaders(
        train_bin=args.train_bin,
        val_bin=args.val_bin,
        block_size=args.block_size,
        batch_size=args.batch_size,
        num_workers=0,  # Simple single-process sanity check
    )

    x, y = next(iter(train_loader))
    print(f"Train batches: {len(train_loader):,} | Val batches: {len(val_loader):,}")
    print(f"x shape: {x.shape}, dtype: {x.dtype}")
    print(f"y shape: {y.shape}, dtype: {y.dtype}")

    # Sanity check: verify y is shifted right by exactly 1 token relative to x
    assert torch.equal(x[:, 1:], y[:, :-1]), "Shift mismatch between x and y!"
    print("Sanity check passed: x and y shapes + 1-token causal shift verified!")