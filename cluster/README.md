# Running the OpenVLA scoring on a GPU machine

This scores every frame of the LIBERO-Goal demos with OpenVLA: for each frame it computes how likely the
operator's actual action is under each of the 10 task instructions. The output is a set of small files per
episode, and nothing needs to be interpreted on your side. All you have to do is run the commands below and send back one folder.

**Needs:**
- an NVIDIA GPU with ≥ 16 GB, Ampere or newer for bf16 (A100, A5000/A6000, L40S, H100);
- about 20 GB of disk for the model cache and about 2.5 GB for results;
- internet once, to download the model.

## 1. Environment

```bash
conda create -n openvla python=3.10 -y
conda activate openvla
pip install -r cluster/requirements.txt
```

## 2. Model cache location

Home directories on clusters are often small, so put the Hugging Face cache somewhere with about 20 GB free.
Add this to `~/.bashrc` so that batch jobs see it too:

```bash
export HF_HOME=/path/with/space/hf_cache
```

## 3. Download the model (on a node with internet, e.g. a login or transfer node)

```bash
huggingface-cli download openvla/openvla-7b-finetuned-libero-goal
huggingface-cli download openvla/openvla-7b --include "*.py" "*.json"   # code files the checkpoint loads
```

## 4. Sanity check (about 5 minutes)

```bash
mkdir -p logs
sbatch cluster/score.slurm --sanity 20          # Slurm
# or, on a machine without Slurm:
python src/openvla_score.py --sanity 20
```

The log should end with `SANITY PASSED`. Please send the whole output either way.

## 5. Full runs

```bash
sbatch cluster/score.slurm --split test     # 100 episodes, 12,716 frames (most important)
sbatch cluster/score.slurm --split train    # 328 episodes, 39,326 frames
```

- **Progress:** the log prints frames/s and an ETA after every episode.
- **Resuming:** if a job is killed or times out, submit the same command again. Finished episodes are skipped.
- **Speed:** on an 80 GB GPU, add `--batch-frames 6` to go faster. If you run out of memory, use `--batch-frames 1`.

## 6. Send back

Zip and send the `results/` folder, along with `logs/`.

## Optional: base OpenVLA (not fine-tuned on LIBERO)

```bash
huggingface-cli download openvla/openvla-7b
sbatch cluster/score.slurm --checkpoint openvla/openvla-7b --no-center-crop --out results/openvla_base --split test
```

## If something fails

- **Error that mentions attention / sdpa:** add `--attn eager`.
- **Only a smaller GPU (8–12 GB) is available:** run `pip install bitsandbytes`, then add `--load-in-4bit`.
- **Steps 1–3 in one command:** `HF_HOME=/path/with/space bash -l cluster/setup_env.sh`.
- **A download or import error under Slurm:** run step 3 again on a node with internet. The job runs offline.
