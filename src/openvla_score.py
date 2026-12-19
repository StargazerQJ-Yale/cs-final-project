r"""Step 4: OpenVLA action likelihoods for every frame under each of the 10 LIBERO-Goal instructions.

For a frame with image o and observed action a, and each instruction g, the 7 action tokens of a are teacher-forced:
    log P(a | o, g) = sum_d log P(tok_d | o, prompt_g, tok_<d)
The full 256-way logits over action tokens are saved at each of the 7 positions, so temperature scaling,
translation-only scores and the model's own predicted action can all be computed offline.

Matches OpenVLA's LIBERO pipeline (checked against openvla/openvla on GitHub and the HF checkpoint):
prompt "In: What action should the robot take to {task}?\nOut:" + token 29871; q01/q99 action normalization from the
checkpoint's norm_stats; gripper 1 - clip(a, 0, 1); 256 bins, token = 32000 - bin. Images are the RLDS 256px JPEGs,
resized to 224 and center-cropped to 90% area (the fine-tuned model was trained with random crops).
PIL stands in for OpenVLA's TF resize ops.

Needs a CUDA GPU: bf16 needs about 16 GB; --load-in-4bit fits in 8 GB. Resumable: one output file per episode.

  python src/openvla_score.py --sanity 20                     # checks first, takes a few minutes
  python src/openvla_score.py --split test                    # then the 100 test episodes
  python src/openvla_score.py --split train                   # then the rest (for temperature fitting)
  python src/openvla_score.py --checkpoint openvla/openvla-7b --no-center-crop --out results/openvla_base --split test
"""
import argparse
import io
import json
import os
import time

import numpy as np
from PIL import Image

FT = "openvla/openvla-7b-finetuned-libero-goal"
N_BINS = 256
LLAMA_VOCAB = 32000            # the token for bin i (1..256) is LLAMA_VOCAB - i
ACT_LO = LLAMA_VOCAB - N_BINS  # first action token id (31744); saved logits are indexed by token - ACT_LO
EMPTY_TOKEN = 29871            # OpenVLA appends this after "Out:" (modeling_prismatic.predict_action)
BINS = np.linspace(-1, 1, N_BINS)


def action_tokens(actions, stats):
    """Raw LIBERO actions (n x 7) -> OpenVLA action token ids (n x 7), as in OpenVLA training."""
    a = np.asarray(actions, np.float32).copy()
    a[:, 6] = 1 - np.clip(a[:, 6], 0, 1)  # libero_dataset_transform: 1 = open, 0 = close
    q01, q99 = np.array(stats["q01"], np.float32), np.array(stats["q99"], np.float32)
    norm = np.where(np.array(stats["mask"], bool), np.clip(2 * (a - q01) / (q99 - q01 + 1e-8) - 1, -1, 1), a)
    norm = np.where(np.array(stats["min"]) == np.array(stats["max"]), 0.0, norm)
    return LLAMA_VOCAB - np.digitize(np.clip(norm, -1, 1), BINS)


def preprocess(jpeg_bytes, center_crop):
    """RLDS 256px JPEG -> the 224px image OpenVLA's LIBERO evaluation feeds the processor."""
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB").resize((224, 224), Image.LANCZOS)
    if center_crop:  # crop_and_resize(crop_scale=0.9): keep the central 90% of the area, resize back to 224
        side = np.sqrt(0.9) * 224
        o = (224 - side) / 2
        img = img.resize((224, 224), Image.BILINEAR, box=(o, o, o + side, o + side))
    return img


def frame_jpeg(frames, t):
    return frames["jpeg"][frames["jpeg_offset"][t]:frames["jpeg_offset"][t + 1]].tobytes()


def score_frames(model, processor, prompt_ids, images, tokens, device):
    """Teacher-force `tokens` (B x 7) after every prompt for every image (B).

    Returns action-token logits (B, G, 7, 256) as float16 and the log-sum-exp over the whole vocabulary (B, G, 7).
    """
    import torch
    B, G = len(images), len(prompt_ids)
    pix = processor.image_processor(images, return_tensors="pt")["pixel_values"]
    pix = pix.repeat_interleave(G, 0).to(device, torch.bfloat16)
    seqs = [p + [int(x) for x in tok] for tok in tokens for p in prompt_ids]  # frame-major, task-minor
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), processor.tokenizer.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    with torch.inference_mode():
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device), pixel_values=pix).logits
        P = logits.shape[1] - L  # number of image patches, inserted right after <BOS>
        # text token j (j >= 1) sits at multimodal index j + P and is predicted by the logits at index j + P - 1
        pos = torch.tensor([[len(p) + P - 1 + k for k in range(7)] for _ in range(B) for p in prompt_ids], device=device)
        sel = logits.gather(1, pos[..., None].expand(-1, -1, logits.shape[-1])).float()
        lse = torch.logsumexp(sel, -1)
        act = sel[..., ACT_LO:LLAMA_VOCAB]
    return act.view(B, G, 7, N_BINS).half().cpu().numpy(), lse.view(B, G, 7).cpu().numpy()


def logsumexp(z):
    z = z.astype(np.float32)
    m = z.max(-1, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(-1, keepdims=True)))[..., 0]


def action_loglik(act_logits, tokens):
    """log P(observed tokens), renormalized over the 256 action tokens. act_logits (..., 7, 256), tokens (..., 7)."""
    picked = np.take_along_axis(act_logits.astype(np.float32), (tokens - ACT_LO)[..., None], -1)[..., 0]
    return picked - logsumexp(act_logits)


def load(args):
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor
    kw = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True, attn_implementation=args.attn)
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(args.checkpoint, **kw)
    if not args.load_in_4bit:
        model = model.to(args.device)
    return model.eval(), processor


def sanity(args, model, processor, frames, prompts, prompt_ids, tokens_all):
    """(1) teacher forcing reproduces greedy decoding token-for-token, (2) predicted vs demo action,
    (3) rank of the true instruction among the 10 for the demo's action."""
    import torch
    test = np.flatnonzero(np.repeat(frames["ep_split"], frames["ep_len"]) == 1)
    step_task = np.repeat(frames["ep_task"], frames["ep_len"])
    picks = np.random.default_rng(0).choice(test, args.sanity, replace=False)
    same, bin_err, ranks, leak = [], [], [], []
    for t in picks:
        k = step_task[t]
        img = preprocess(frame_jpeg(frames, t), args.center_crop)
        ids = torch.tensor([prompt_ids[k]], device=args.device)
        pix = processor.image_processor([img], return_tensors="pt")["pixel_values"].to(args.device, torch.bfloat16)
        with torch.inference_mode():
            greedy = model.generate(ids, pixel_values=pix, max_new_tokens=7, do_sample=False)[0, -7:].cpu().numpy()
        act, _ = score_frames(model, processor, prompt_ids, [img], greedy[None], args.device)
        same.append(act[0, k].argmax(-1) + ACT_LO == greedy)
        bin_err.append(np.abs(greedy.astype(int) - tokens_all[t]))
        act, lse = score_frames(model, processor, prompt_ids, [img], tokens_all[t][None], args.device)
        ll = action_loglik(act[0], np.broadcast_to(tokens_all[t], (len(prompts), 7))).sum(-1)
        ranks.append(1 + (ll > ll[k]).sum())
        leak.append(1 - np.exp(logsumexp(act[0]) - lse[0]).min())
    bin_err, same = np.array(bin_err), np.array(same)
    # Wrong offsets give ~0% agreement; bf16 cached-vs-uncached noise can flip a rare near-tie
    print(f"[1] teacher-forced argmax == greedy decoding on {same.mean() * 100:.1f}% of tokens (must be >= 95%)")
    print(f"[2] |greedy bin - demo bin| per dim (x y z rx ry rz grip), mean over frames: {bin_err.mean(0).round(1)}")
    print("    (bins are 2/255 of the q01..q99 range wide; a few bins off is a good policy, ~60+ is random)")
    print(f"[3] rank of the true instruction among {len(prompts)} for the demo action: mean {np.mean(ranks):.2f}, "
          f"rank 1 on {np.mean(np.array(ranks) == 1) * 100:.0f}% of frames (chance: mean 5.5, 10%)")
    print(f"    probability mass outside the 256 action tokens: max {max(leak):.2e}")
    ok = same.mean() >= 0.95
    print("SANITY", "PASSED" if ok else "FAILED: teacher-forcing offsets are wrong, do not run the full scoring")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="data/processed/openvla_frames.npz")
    ap.add_argument("--checkpoint", default=FT)
    ap.add_argument("--out", default="results/openvla_ft")
    ap.add_argument("--split", choices=["test", "train", "all"], default="test")
    ap.add_argument("--episodes", help="comma-separated episode ids to score instead of --split (e.g. validation episodes)")
    ap.add_argument("--sanity", type=int, default=0, help="run checks on N random test frames, then exit")
    ap.add_argument("--batch-frames", type=int, default=2, help="frames per forward pass (x10 sequences each)")
    ap.add_argument("--no-center-crop", dest="center_crop", action="store_false",
                    help="use for checkpoints trained without random-crop augmentation (e.g. base openvla-7b)")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    frames = dict(np.load(args.frames))  # load once; NpzFile re-reads an array from disk on every access
    own_stats = os.path.join(args.checkpoint, "dataset_statistics.json")
    if os.path.isfile(own_stats):  # our own fine-tune: tokenize with the statistics of the data it was trained on
        all_stats = json.load(open(own_stats))  # one entry per training dataset; co-training has several
        stats = all_stats["libero_goal_no_noops" if len(all_stats) > 1 else next(iter(all_stats))]["action"]
        stats.setdefault("mask", [True] * 6 + [False])  # LIBERO (EEF_POS): the gripper dimension is not normalized
        print("action statistics from", own_stats)
    else:
        stats = json.load(open(hf_hub_download(FT, "config.json")))["norm_stats"]["libero_goal"]["action"]
    tokens_all = action_tokens(frames["action"], stats)
    prompts = [f"In: What action should the robot take to {t.lower()}?\nOut:" for t in frames["tasks"]]

    model, processor = load(args)
    prompt_ids = []
    for p in prompts:
        ids = processor.tokenizer(p).input_ids
        prompt_ids.append(ids if ids[-1] == EMPTY_TOKEN else ids + [EMPTY_TOKEN])

    if args.sanity:
        raise SystemExit(0 if sanity(args, model, processor, frames, prompts, prompt_ids, tokens_all) else 1)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(dict(vars(args), tasks=list(map(str, frames["tasks"])), prompts=prompts, norm_stats=stats), f, indent=1)

    # Order episodes so that every task gets some finished episodes early
    if args.episodes:
        eps = [int(x) for x in args.episodes.split(",")]
    else:
        want = {"test": [1], "train": [0], "all": [0, 1]}[args.split]
        eps = [i for i in range(len(frames["ep_len"])) if frames["ep_split"][i] in want]
    rank_in_task = {i: sum(frames["ep_task"][j] == frames["ep_task"][i] for j in eps if j < i) for i in eps}
    eps.sort(key=lambda i: (rank_in_task[i], frames["ep_task"][i]))

    t0, done_steps = time.time(), 0
    todo_steps = sum(frames["ep_len"][i] for i in eps if not os.path.exists(os.path.join(args.out, f"ep_{i:03d}.npz")))
    for n_ep, i in enumerate(eps):
        path = os.path.join(args.out, f"ep_{i:03d}.npz")
        if os.path.exists(path):
            continue
        o, T = frames["ep_offset"][i], frames["ep_len"][i]
        acts, lses = [], []
        for s in range(0, T, args.batch_frames):
            ts = range(o + s, o + min(s + args.batch_frames, T))
            act, lse = score_frames(model, processor, prompt_ids, [preprocess(frame_jpeg(frames, t), args.center_crop) for t in ts],
                                    tokens_all[list(ts)], args.device)
            acts.append(act)
            lses.append(lse)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, act_logits=np.concatenate(acts), lse_full=np.concatenate(lses), tokens=tokens_all[o:o + T],
                     task=frames["ep_task"][i])
        os.replace(tmp, path)
        done_steps += T
        rate = done_steps / (time.time() - t0)
        print(f"[{n_ep + 1}/{len(eps)}] episode {i} ({T} frames)  {rate:.2f} frames/s  "
              f"ETA {(todo_steps - done_steps) / rate / 60:.0f} min", flush=True)
    print("done:", args.out)


if __name__ == "__main__":
    main()
