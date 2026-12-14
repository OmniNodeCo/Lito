#!/usr/bin/env python3
"""
Rebuild a trainable checkpoint from a shipped GGUF.

Training could only ever resume from `checkpoints-big/checkpoint.pt`.
That file is a build artifact - it is not in git, it does not survive
a fresh clone, and CI had no copy of it. So every CI build started
from random initialization and got whatever 90 minutes bought, while
the model committed to the repo had accumulated several resumed runs.
CI therefore published models *worse* than the one in git.

The GGUF has the weights. It is f16 rather than f32, and the export
drops the optimizer state, so this is a warm start rather than a
perfect resume - but a warm start from a trained model beats random
initialization by an enormous margin, and it means the best model we
have is always the floor rather than something we throw away.

    python tools/gguf_to_checkpoint.py                  # lito-chat.gguf
    python tools/gguf_to_checkpoint.py --out ckpt-dir

Then:  python train_big.py --resume ...
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# GGUF tensor name -> torch state_dict key, per block.
_BLOCK_MAP = {
    'attn_norm.weight': 'attn_norm.weight',
    'attn_q.weight': 'wq.weight',
    'attn_k.weight': 'wk.weight',
    'attn_v.weight': 'wv.weight',
    'attn_output.weight': 'wo.weight',
    'ffn_norm.weight': 'ffn_norm.weight',
    'ffn_gate.weight': 'w_gate.weight',
    'ffn_up.weight': 'w_up.weight',
    'ffn_down.weight': 'w_down.weight',
}


def build_state_dict(tensors, n_layers):
    """Map GGUF tensors back to trainer parameter names."""
    import torch

    state = {}

    def put(torch_key, gguf_key):
        arr = tensors.get(gguf_key)
        if arr is None:
            raise KeyError(f'{gguf_key} missing from the GGUF')
        state[torch_key] = torch.from_numpy(
            arr.astype('float32', copy=True))

    put('embed.weight', 'token_embd.weight')
    put('norm.weight', 'output_norm.weight')

    # The trainer ties the output head to the embedding
    # (`self.head.weight = self.embed.weight`), so its state_dict lists
    # the same tensor under both names and load_state_dict demands
    # both. The exporter drops the duplicate, since a GGUF stores the
    # tied matrix once. Put it back, sharing storage exactly as the
    # trainer does - a copy here would silently untie the head on
    # resume and quietly change what the model is.
    state['head.weight'] = state['embed.weight']
    for i in range(n_layers):
        for gguf_suffix, torch_suffix in _BLOCK_MAP.items():
            put(f'blocks.{i}.{torch_suffix}', f'blk.{i}.{gguf_suffix}')
    return state


def convert(gguf_path, model_dir, verbose=True):
    import torch
    from src.gguf import read_gguf
    from src.llama_np import LlamaEngine

    meta, tensors = read_gguf(gguf_path)

    damage = LlamaEngine._check_weights(tensors)
    if damage:
        raise SystemExit(
            f'refusing to seed training from a damaged model: {damage}')

    n_layers = int(meta.get('llama.block_count', 6))
    state = build_state_dict(tensors, n_layers)

    # The trainer's own config, reconstructed from the file's metadata
    # so a resume builds an identically shaped model.
    #
    # These keys, and no others: train_big.py compares the checkpoint's
    # config against the one it just built and refuses to resume unless
    # they are equal. Helpful extras like n_kv_heads or rope_base are
    # not in the trainer's schema, so adding them turns a valid warm
    # start into "resume needs identical model settings". Keep this
    # dict in lockstep with the `config = {...}` literal in
    # train_big.py; a mismatch fails loudly, which is the point.
    config = {
        'd_model': int(meta.get('llama.embedding_length', 256)),
        'n_layers': n_layers,
        'n_heads': int(meta.get('llama.attention.head_count', 8)),
        'n_ff': int(meta.get('llama.feed_forward_length',
                             tensors['blk.0.ffn_up.weight'].shape[0])),
        'ctx': int(meta.get('llama.context_length', 512)),
        'vocab_size': int(meta.get('llama.vocab_size',
                                   tensors['token_embd.weight'].shape[0])),
    }

    info = {key[len('lito.train.'):]: value for key, value in meta.items()
            if key.startswith('lito.train.')}
    step = int(info.get('steps') or 0)

    os.makedirs(model_dir, exist_ok=True)

    # Restore the exact tokenizer these weights were trained with.
    # Without this a resume could pair trained weights with a freshly
    # built vocab, which is not a warm start - it is noise. The GGUF
    # carries the vocab and merges, so there is no excuse for guessing.
    tok_path = os.path.join(model_dir, 'bpe_tokenizer.json')
    from src.bpe import ByteBPE
    tok = ByteBPE.from_vocab(meta['tokenizer.ggml.tokens'],
                             meta['tokenizer.ggml.merges'],
                             meta.get('tokenizer.ggml.token_type'))
    tok.save(tok_path)

    out = os.path.join(model_dir, 'checkpoint.pt')
    torch.save({
        'config': config,
        'step': step,
        'tokenizer': 'bpe_tokenizer.json',
        'train_info': info,
        'state_dict': state,
        # Marks a warm start: the weights are real but f16-rounded and
        # the optimizer state is gone.
        'seeded_from_gguf': os.path.basename(gguf_path),
    }, out)

    if verbose:
        # Count each storage once. head.weight and embed.weight are
        # the same tensor, so a naive sum reports 6,769,920 for a
        # 5,721,344-parameter model - the same double count that
        # /api/info has always shown.
        seen, total = set(), 0
        for t in state.values():
            if t.data_ptr() in seen:
                continue
            seen.add(t.data_ptr())
            total += t.numel()
        print(f'seeded {out}')
        print(f'  from   : {gguf_path}')
        print(f'  config : d_model {config["d_model"]}, '
              f'{config["n_layers"]} layers, {config["n_heads"]} heads, '
              f'ff {config["n_ff"]}, vocab {config["vocab_size"]}')
        print(f'  tensors: {len(state)} ({total:,} parameters)')
        print(f'  step   : {step:,}')
        print(f'  tokenizer: {tok_path} ({len(tok.vocab):,} tokens)')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default=os.path.join(ROOT, 'lito-chat.gguf'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'checkpoints-big'),
                    help='model_dir to write checkpoint.pt into')
    ap.add_argument('--force', action='store_true',
                    help='overwrite an existing checkpoint')
    args = ap.parse_args(argv)

    if not os.path.exists(args.gguf):
        print(f'no model at {args.gguf}')
        return 1
    existing = os.path.join(args.out, 'checkpoint.pt')
    if os.path.exists(existing) and not args.force:
        print(f'{existing} already exists - keeping it '
              f'(pass --force to overwrite).')
        return 0
    convert(args.gguf, args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
