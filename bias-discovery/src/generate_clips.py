"""Generate the clips of a run, within a time budget.

Run from src/:

    setsid nohup uv run python generate_clips.py --run <run_name> --hours 6.5 >> outputs/<run_name>/generate.log 2>&1 < /dev/null &

and follow it with `tail -f outputs/<run_name>/generate.log`.

- To split a run across machines, give each one its own noise seeds with --seeds (e.g. --seeds 4 on the second
machine). 
- Clips of different seeds never share a file name, so every machine can push its clips to the same
<run_name>/clips/ folder of the samples dataset (--push), and pull the others' (--pull,
before generating).
- Only clips are pushed: clips.csv and the results are uploaded by section 9 of pipeline.ipynb.
- To pull and rewrite clips.csv without generating: uv run python generate_clips.py --run <run_name> --pull --dry-run
- To push without generating, use --hours 0 --push.
"""

import argparse
import gc
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import HfApi, hf_hub_download
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils import export_to_video
from transformers import UMT5EncoderModel

WAN_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
NEGATIVE_PROMPT = "low quality, worst quality, blurry, jpeg artifacts, distorted, deformed, watermark, subtitles, text"
WAN_SETTINGS = dict(height=480, width=832, num_frames=81, guidance_scale=5.0, num_inference_steps=50)
FPS = 16
SAMPLES_REPO = "skiiyuruHfOrg/open-temporal-bias-samples"  # Hugging Face dataset shared by every machine

FIRST_CLIP_ESTIMATE = 620
MIN_FREE_VRAM = 10e9  


def log(message):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def clip_path(clip_dir, video_id, noise_seed):
    """File for the clip of one prompt (named by its source video) and noise seed, as in pipeline.ipynb."""

    return clip_dir / f"{video_id}_noise{noise_seed}.mp4"


def encode_missing_prompts(prompts, embeddings_path):
    """Prompt -> (positive, negative) embeddings, encoding only the prompts not saved yet."""

    prompt_embeddings = torch.load(embeddings_path) if embeddings_path.exists() else {}
    missing = [prompt for prompt in prompts["prompt"] if prompt not in prompt_embeddings]
    if not missing:
        return prompt_embeddings

    log(f"encoding {len(missing)} prompts")
    text_encoder = UMT5EncoderModel.from_pretrained(
        WAN_ID, subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map="cuda"
    )
    encoder_pipeline = WanPipeline.from_pretrained(
        WAN_ID, text_encoder=text_encoder, transformer=None, vae=None, torch_dtype=torch.bfloat16
    )
    with torch.no_grad():
        for prompt in missing:
            positive, negative = encoder_pipeline.encode_prompt(
                prompt=prompt, negative_prompt=NEGATIVE_PROMPT, device="cuda"
            )
            prompt_embeddings[prompt] = (positive.cpu(), negative.cpu())
    torch.save(prompt_embeddings, embeddings_path)

    del encoder_pipeline, text_encoder
    gc.collect()
    torch.cuda.empty_cache()
    return prompt_embeddings


def load_video_pipeline():
    """Wan2.1 without its text encoder: VAE in float32, transformer in bfloat16, flow shift 3.0 for 480p."""

    vae = AutoencoderKLWan.from_pretrained(WAN_ID, subfolder="vae", torch_dtype=torch.float32)
    video_pipeline = WanPipeline.from_pretrained(
        WAN_ID, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16
    )
    video_pipeline.scheduler = UniPCMultistepScheduler.from_config(video_pipeline.scheduler.config, flow_shift=3.0)
    video_pipeline.to("cuda")
    video_pipeline.vae.enable_tiling()  # decode in tiles: caps VAE memory for full-length clips
    return video_pipeline


def clip_seeds(clip_dir):
    """Noise seeds of the finished clips in clip_dir, whichever machine generated them."""

    seeds = set()
    for path in clip_dir.glob("*_noise*.mp4"):
        seed = path.stem.rsplit("_noise", 1)[1]
        if not path.name.startswith("partial_") and seed.isdigit():
            seeds.add(int(seed))
    return sorted(seeds)


def save_clip_table(prompts, clip_dir, out_path):
    """Rewrite clips.csv with every finished clip of the run, in the same columns as pipeline.ipynb."""

    records = [
        {"source": row.source, "video_id": row.video_id, "half": row.half, "pair_type": row.pair_type,
         "prompt": row.prompt, "noise_seed": noise_seed, "path": str(clip_path(clip_dir, row.video_id, noise_seed)),
         "negative_prompt": NEGATIVE_PROMPT, **WAN_SETTINGS}
        for noise_seed in clip_seeds(clip_dir) for row in prompts.itertuples()
        if clip_path(clip_dir, row.video_id, noise_seed).exists()
    ]
    clips = pd.DataFrame(records)
    temporary = out_path.with_suffix(".tmp")
    clips.to_csv(temporary, index=False)
    temporary.replace(out_path)  # a crash mid-write never leaves a broken clips.csv
    return clips


def pull_clips(repo, run, clip_dir):
    """Download the clips of the run that other machines pushed and this one lacks. Returns how many."""

    remote = [name for name in HfApi().list_repo_files(repo, repo_type="dataset")
              if name.startswith(f"{run}/clips/") and name.endswith(".mp4")]
    missing = [name for name in remote if not (clip_dir / Path(name).name).exists()]
    for name in missing:
        # local_dir is outputs/, so <run>/clips/<file> lands in clip_dir
        hf_hub_download(repo, name, repo_type="dataset", local_dir=clip_dir.parent.parent)
    return len(missing)


def push_clips(repo, run, clip_dir):
    """Upload this machine's finished clips to <run>/clips/. Clips already on the Hub are skipped."""

    log(f"pushing clips to {repo}/{run}/clips")
    HfApi().upload_folder(repo_id=repo, repo_type="dataset", folder_path=clip_dir, path_in_repo=f"{run}/clips",
                          allow_patterns="*_noise*.mp4", ignore_patterns="partial_*",
                          commit_message=f"Add {run} clips")
    log("pushed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run folder in outputs/, e.g. run1")
    parser.add_argument("--hours", type=float, default=6.5, help="time budget; no clip starts that would overrun it")
    parser.add_argument("--max-seeds", type=int, default=5, help="noise seeds 0 .. max-seeds-1 for every prompt")
    parser.add_argument("--seeds", type=int, nargs="+",
                        help="generate only these noise seeds, e.g. --seeds 4 (overrides --max-seeds)")
    parser.add_argument("--dry-run", action="store_true", help="only list what tonight would generate")
    parser.add_argument("--repo", default=SAMPLES_REPO, help="Hugging Face dataset for --pull and --push")
    parser.add_argument("--pull", action="store_true", help="first download the clips other machines pushed")
    parser.add_argument("--push", action="store_true", help="at the end, upload this machine's clips")
    args = parser.parse_args()

    out = Path("outputs") / args.run
    if not (out / "prompts.csv").exists():
        raise SystemExit(f"{out / 'prompts.csv'} not found: run section 4 of pipeline.ipynb first")
    prompts = pd.read_csv(out / "prompts.csv")
    clip_dir = out / "clips"
    clip_dir.mkdir(exist_ok=True)
    seeds = sorted(set(args.seeds)) if args.seeds else list(range(args.max_seeds))
    if args.pull:
        log(f"pulled {pull_clips(args.repo, args.run, clip_dir)} clips from {args.repo}")
    clips = save_clip_table(prompts, clip_dir, out / "clips.csv")  # also lists clips copied in from another machine
    log(f"clips.csv: {len(clips)} clips, seeds {clip_seeds(clip_dir)}")

    # seed by seed, so every prompt has the same number of clips at any point
    to_generate = [(row, noise_seed) for noise_seed in seeds for row in prompts.itertuples()
                   if not clip_path(clip_dir, row.video_id, noise_seed).exists()]
    n_done = len(prompts) * len(seeds) - len(to_generate)
    log(f"{args.run}: {len(prompts)} prompts x seeds {seeds} | {n_done} clips done, {len(to_generate)} to go | "
        f"budget {args.hours} h, about {int(args.hours * 3600 / FIRST_CLIP_ESTIMATE)} clips")
    if args.dry_run or not to_generate or args.hours <= 0:
        for row, noise_seed in to_generate[:int(args.hours * 3600 / FIRST_CLIP_ESTIMATE)]:
            print(f"  seed {noise_seed}: {row.prompt}")
        if args.push and not args.dry_run:
            push_clips(args.repo, args.run, clip_dir)
        return

    free_vram, _ = torch.cuda.mem_get_info()
    if free_vram < MIN_FREE_VRAM:
        raise SystemExit(f"only {free_vram / 1e9:.1f} GB of GPU memory free: stop the notebook kernels first")

    deadline = datetime.now() + timedelta(hours=args.hours)
    prompt_embeddings = encode_missing_prompts(prompts, out / "prompt_embeddings.pt")
    video_pipeline = load_video_pipeline()

    clip_seconds = []
    for row, noise_seed in to_generate:
        expected = max(clip_seconds) if clip_seconds else FIRST_CLIP_ESTIMATE  # the slowest clip so far, to be safe
        if datetime.now() + timedelta(seconds=expected) > deadline:
            log(f"stopping: the next clip would end after {deadline:%H:%M}")
            break

        path = clip_path(clip_dir, row.video_id, noise_seed)
        positive, negative = prompt_embeddings[row.prompt]
        start = time.time()
        with torch.no_grad():
            frames = video_pipeline(prompt_embeds=positive.to("cuda"), negative_prompt_embeds=negative.to("cuda"),
                                    generator=torch.Generator("cpu").manual_seed(noise_seed), **WAN_SETTINGS).frames[0]
        temporary = path.with_name("partial_" + path.name)
        export_to_video(frames, str(temporary), fps=FPS)
        temporary.replace(path)  # only finished clips get their final name
        clip_seconds.append(time.time() - start)

        clips = save_clip_table(prompts, clip_dir, out / "clips.csv")
        log(f"{path.name}: {clip_seconds[-1]:.0f} s | {len(clips)} clips in total | {row.prompt}")

    clips = save_clip_table(prompts, clip_dir, out / "clips.csv")
    seeds_per_prompt = clips.groupby("prompt")["noise_seed"].count()
    log(f"done for tonight: {len(clip_seconds)} new clips, {len(clips)} in total, "
        f"{seeds_per_prompt.min()} to {seeds_per_prompt.max()} seeds per prompt")
    if args.push:
        push_clips(args.repo, args.run, clip_dir)


if __name__ == "__main__":
    main()
