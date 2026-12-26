import os
import argparse
import numpy as np
import tiktoken


def tokenize_file(input_path: str, output_path: str, chunk_size_mb: int = 10) -> int:
    """Streams a large text file in chunks and writes GPT-2 BPE uint16 tokens to a .bin file."""
    enc = tiktoken.get_encoding("gpt2")
    chunk_bytes = chunk_size_mb * 1024 * 1024
    total_tokens = 0

    with open(input_path, "r", encoding="utf-8") as fin, open(output_path, "wb") as fout:
        while True:
            # Readlines up to ~chunk_bytes so we never split in the middle of a word or <|endoftext|>
            lines = fin.readlines(chunk_bytes)
            if not lines:
                break

            text = "".join(lines)
            tokens = enc.encode(text, allowed_special={"<|endoftext|>"})
            arr = np.array(tokens, dtype=np.uint16)
            arr.tofile(fout)
            total_tokens += len(arr)

    print(f"Saved {total_tokens:,} tokens to {output_path}")
    return total_tokens


def verify_bin(bin_path: str, num_tokens: int = 80) -> None:
    """Sanity check: loads the first N tokens via memmap and decodes back to text."""
    enc = tiktoken.get_encoding("gpt2")
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    sample = data[:num_tokens].tolist()
    print(f"\n--- Sanity Check ({bin_path} | total: {len(data):,} tokens) ---")
    print(enc.decode(sample))
    print("--- End Sanity Check ---\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tokenize TinyStories into uint16 .bin files")
    parser.add_argument("--input", type=str, required=True, help="Path to input .txt file")
    parser.add_argument("--output", type=str, required=True, help="Path to output .bin file")
    parser.add_argument("--chunk_mb", type=int, default=10, help="Chunk size in MB (default: 10)")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    tokenize_file(args.input, args.output, chunk_size_mb=args.chunk_mb)
    verify_bin(args.output)