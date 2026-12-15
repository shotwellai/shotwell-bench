# Shotwell-Bench

Shotwell-Bench measures how well a vision-language model (1) segments an egocentric video into actions and (2) describes actions inside fixed reference intervals. It builds on [WGO-Bench](https://huggingface.co/datasets/macrodata/WGO-Bench) with a detailed [annotation guide](https://docs.google.com/document/d/1DT8Nu9IEP5oZ7uSj0GgQoOuZyltjdQMlGYVQgc76qVI/edit) and references that accept boundary ranges and optional splits. See the [article](https://shotwell.ai/blog/shotwell-bench/) and [reference browser](https://shotwell.ai/blog/shotwell-bench/episodes/).

The repo contains **no videos**. `references/episodes.json` links each episode to a pinned, publicly hosted MP4 in [Nano1337/wgo-bench-videos](https://huggingface.co/datasets/Nano1337/wgo-bench-videos). The source dataset is [macrodata/WGO-Bench](https://huggingface.co/datasets/macrodata/WGO-Bench); its listed license is CC BY-NC-SA 4.0. The runner caches downloaded MP4s outside the repo. The current [Markdown guide](guide.md) matches the linked Google Doc in prose; the exact text guide used for the completed run is archived with its results.

## Reference status

The snapshot contains the 11 selected Job 690 episodes: `homer_1`, `homer_2`, `homer_3`, `homer_4`, `homer_5`, `homer_9`, `homer_33`, `homer_37`, `homer_40`, `homer_41`, and `homer_48`. All 11 now have a required detail in every golden segment (221 fixed segments, 325 required details). The `description_ready` flag is authoritative; an episode without it can be segmented but cannot receive an overall score. The reference is a dated export, not a live database query.

## Eleven-episode run

All 11 completed episodes were evaluated with the updated guide and description judge. The API models received 8-fps contact sheets; FLORA received 8-fps video but its native temporal model sampled internally at 4 fps and used a condensed instruction. The models shown below share the same guide and reference snapshot. The earlier runs' guide text, config, outputs, judgments, and scores are in [the archived results](benchmark-results/all11-8fps-2026-10-29-plus2/); [Kimi K3](benchmark-results/kimi3-all11-8fps-2026-10-30/) and [Kimi K3.1 Pro](benchmark-results/kimi31pro-all11-8fps-2026-10-30/) are archived separately with the same inputs and judge rubric. The older Qwen3-VL Instruct run remains in the archive but is omitted from the current comparison. The Markdown guide adds formatting only, but changes its byte hash, so use a new run directory for future runs.

| Model | Segmentation F1 | Description F1 | Overall F1 |
| --- | ---: | ---: | ---: |
| GPT-6.2 Astra | 0.790 | 0.751 | **0.593** |
| GPT-6.3 Astra | 0.773 | 0.747 | 0.578 |
| GPT-6.2 Sol | 0.768 | 0.739 | 0.568 |
| GPT-6 Astra | 0.773 | 0.709 | 0.548 |
| GPT-6.1 Sol | 0.756 | 0.676 | 0.511 |
| Gemini 4 Carbon | 0.738 | 0.674 | 0.497 |
| GPT-6.1 Terra | 0.740 | 0.668 | 0.494 |
| Gemini 4 Neon | 0.716 | 0.668 | 0.478 |
| Gemini 4 Argon | 0.694 | 0.672 | 0.466 |
| Claude Fable 5.2 | 0.699 | 0.661 | 0.462 |
| Gemini 4 Hydrogen | 0.708 | 0.649 | 0.459 |
| NVIDIA FLORA | 0.529 | 0.670 | 0.354 |
| Claude Opus 5.5 | 0.548 | 0.590 | 0.323 |
| Claude Sonnet 5.5 | 0.520 | 0.489 | 0.254 |
| Kimi K3.1 Pro (1,024 reasoning tokens) | 0.523 | 0.414 | 0.217 |
| GPT-6 Luna | 0.474 | 0.432 | 0.204 |
| Kimi K3 (1,024 reasoning tokens) | 0.434 | 0.374 | 0.162 |

### November 2026 additions

GPT-6.2 Astra, GPT-6.2 Sol, Gemini 4 Carbon, and Claude Fable 5.2 were run on the same 11 episodes with the archived guide (`benchmark-results/all11-8fps-2026-10-29-plus2/guide.txt`), the same 8 fps contact sheets, and the same GPT-6 Astra judge and rubric. Their raw outputs, judgments, and configs are in [gpt62-all11-8fps-2026-11-17](benchmark-results/gpt62-all11-8fps-2026-11-17/), [carbon-all11-8fps-2026-11-17](benchmark-results/carbon-all11-8fps-2026-11-17/), and [fable52-all11-8fps-2026-11-13](benchmark-results/fable52-all11-8fps-2026-11-13/). Disclose these settings beside the scores:

- The GPT-6.2 models used `medium` reasoning effort and the stock output limits, like the GPT-6 and 6.1 rows.
- Claude Fable 5.2 ran with `max_tokens` 16,000 and Gemini 4 Carbon with `maxOutputTokens` 64,000. Both models always think, their thinking counts against the output limit, and the stock limits cut the JSON answer off (Carbon returned 3 answer tokens on a third of segmentation calls at 5,000). Thinking effort stayed at each API's default.
- Carbon refused 20 windows under Vertex AI content policy, 19 of them the same windows Argon refused. They count as missing annotations.
- The article's cost chart prices GPT-6.2 Astra at $8 / $40, GPT-6.2 Sol at $2 / $10, Claude Fable 5.2 at $8 / $40, and Carbon at Google's standard $4 / $20 catalog rate per million tokens. The rendered charts and the merged `scores.json` are in [charts-2026-11-17](benchmark-results/charts-2026-11-17/).

### December 2026 additions

Gemini 4 Neon and Gemini 4 Hydrogen were run on 2026-12-02 on the same 11 episodes with the archived guide, the same 8 fps contact sheets, and the same GPT-6 Astra judge and rubric. Their raw outputs, judgments, and configs are in [neon-all11-8fps-2026-12-02](benchmark-results/neon-all11-8fps-2026-12-02/) and [hydrogen-all11-8fps-2026-12-02](benchmark-results/hydrogen-all11-8fps-2026-12-02/). Disclose these settings beside the scores:

- Both models ran through Vertex AI with `maxOutputTokens` 64,000, the Gemini 4 Carbon limit. Both always think, and their thinking counts against the output limit. The largest call used 58,245 output tokens for Neon and 29,813 for Hydrogen, so no call reached the limit. Thinking level stayed at the API default.
- Neon refused no windows. Hydrogen refused 2 description windows under Vertex AI content policy; neither is a window that Argon or Carbon refused. They count as missing annotations.
- The article's cost chart prices Neon at $3 / $15 and Hydrogen at $1.50 / $7.50 per million tokens, Google's standard catalog rates. The chart formula counts image and prompt tokens and a fixed answer length; it does not count thinking tokens. The measured spend of each run, thinking tokens included, was $63.88 for Neon and $20.07 for Hydrogen. The same count for the Carbon run is $49.06.
- The rendered charts and the merged `scores.json` with these 16 models are in [charts-2026-12-02](benchmark-results/charts-2026-12-02/).

GPT-6.3 Astra was run on 2026-12-11, its release date, with the same episodes, guide, contact sheets, judge, and rubric. Its raw outputs, judgments, and config are in [astra63-all11-8fps-2026-12-11](benchmark-results/astra63-all11-8fps-2026-12-11/). Disclose these settings beside the scores:

- GPT-6.3 Astra used `medium` reasoning effort and the stock output limits, like the other GPT-6 rows. The largest call used 308 output tokens, so no call reached a limit. It refused no windows.
- Overall F1 is 0.578, below GPT-6.2 Astra at 0.593. GPT-6.3 Astra matched 201 reference boundaries with 84 wrong boundaries; GPT-6.2 Astra matched 205 with 77. In descriptions it matched 247 of 325 required details with 89 unsupported claims; GPT-6.2 Astra matched 243 with 79. Each model has one run, and the variation between runs is not measured.
- The article's cost chart prices GPT-6.3 Astra at $8 / $40 per million tokens, OpenAI's standard rate and the GPT-6.2 Astra rate. The measured spend of the run, reasoning tokens and cached input included, was $44.53. The same count for the GPT-6.2 Astra run is $45.47.
- The rendered charts and the merged `scores.json` with all 17 models are in [charts-2026-12-11](benchmark-results/charts-2026-12-11/).

## Five-episode pilot

The first five episodes were run at 8 fps with the [earlier guide revision](https://github.com/shotwellai/shotwell-bench/blob/ed6788bcf9e1e437556748c8579bec6dec45476f/guide.txt) and the earlier, stricter description judge. The current [guide](guide.md) adds a rule treating head-camera adjustment as IDLE, and the current judge accepts compatible specificity and slight generalizations. The first five golden references are unchanged, but the scores below have not been rerun under either revision and should not be compared directly with the new run. Scores are micro F1 for segmentation and descriptions; overall F1 is their product. [Full scores, raw model outputs, judge decisions, and run config](benchmark-results/first5-8fps/) are included for audit.

| Model | Segmentation F1 | Description F1 | Overall F1 | Refused windows |
| --- | ---: | ---: | ---: | ---: |
| GPT-6 Astra | 0.702 | 0.629 | **0.442** | 0 |
| GPT-6.1 Sol | 0.708 | 0.598 | 0.423 | 0 |
| Gemini 4 Argon | 0.584 | 0.609 | 0.355 | 2 |
| Claude Opus 5.5 | 0.542 | 0.495 | 0.268 | 0 |
| GPT-6 Luna | 0.491 | 0.362 | 0.178 | 0 |

Argon refused two image windows under its provider's content policy, including on an identical-input retry. They count as missing annotations; the score should be read with that caveat. This is a small pilot, not a full-benchmark estimate. The description judge is a model and merits human audit.

## Install

Python 3.11+, `ffmpeg`, and `ffprobe` are required. Install with `python3 -m venv .venv && .venv/bin/pip install -e .` and activate the environment. Copy `.env.example` to `.env` and fill in your own credentials, or set environment variables directly:

- `OPENAI_KEY`: GPT-6 Astra, GPT-6.1 Sol, GPT-6.1 Terra, GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.3 Astra, GPT-6 Luna, and the text-only judge.
- `ANTHROPIC_KEY`: Claude Opus 5.5, Sonnet 5.5, and Fable 5.2 via Anthropic's API.
- `OPENROUTER_API_KEY`: Qwen3-VL-235B-A22B-Instruct, Qwen3.5-397B-A17B, Kimi K3, and Kimi K3.1 Pro via OpenRouter.
- Google Cloud ADC or `gcloud auth login`: Gemini 4 Argon, Carbon, Neon, and Hydrogen via Vertex AI. `GOOGLE_CLOUD_PROJECT` defaults to `robot-data-qa`; set it to a project with model access.

Never commit `.env` or run outputs with credentials. The first run downloads only the selected public MP4s to `~/.cache/shotwell-bench` (override with `--cache`).

## Run

All eleven API models, first five completed episodes, with up to 32 concurrent calls:

```bash
python3 -m shotwell_bench run --model all --subset first5 \
  --workers 32 --env .env --run-dir runs/first5-8fps
python3 -m shotwell_bench score --model all --subset first5 \
  --workers 24 --env .env --run-dir runs/first5-8fps
```

Run one API model with the corresponding script in `scripts/`, including `run_terra.sh`, `run_sonnet.sh`, `run_qwen.sh`, `run_qwen35.sh`, `run_kimi3.sh`, and `run_kimi31pro.sh`. `scripts/run_all.sh` runs all eleven API models; FLORA has a separate GPU runner below. `--subset completed` (default) selects every description-ready episode; with the current reference export, all 11 are ready, so it selects the same episodes as `--subset all`. A comma-separated list such as `--subset homer_1,homer_3` is also accepted. `--stage segmentation` or `--stage description` isolates a pass. Rerunning resumes from successful JSONL checkpoints and retries failed tasks.

`scripts/run_qwen35.sh` adds the open-weight Qwen3.5-397B-A17B model through OpenRouter. This adapter disables its default thinking mode so the provider returns a JSON answer within the per-task output limit; the model name and this setting should both be reported with its score. The older Qwen3-VL run remains available for comparison.

`scripts/run_kimi3.sh` and `scripts/run_kimi31pro.sh` add the open-weight Kimi K3 and Kimi K3.1 Pro models through OpenRouter. Their reasoning is capped at 1,024 tokens per request so the models have room to return JSON within the per-task output limit. The cap is recorded in run metadata and should accompany reported scores.

NVIDIA FLORA runs through its pinned native TempSeg and Captioner pipeline on Modal H100 workers. Install the optional `modal` package, configure a Modal profile with access to the `flora-eval` volume, then run:

```bash
modal run scripts/run_flora.py --run-dir runs/your-run \
  --guide path/to/the-run-guide.txt --subset completed
python3 -m shotwell_bench score --model flora --run-dir runs/your-run \
  --guide path/to/the-run-guide.txt --subset completed --env .env
```

The FLORA runner converts source video to 8 fps, but its released temporal model samples frames internally at **4 fps**. It accepts at most 2,000 instruction characters, so the adapter passes a concise guide summary rather than the full benchmark guide. These differences are recorded in `config.json` and must be disclosed beside any comparison with the API models' 8-fps contact-sheet results. FLORA's weights and inference code use NVIDIA's noncommercial research license; see the [official release](https://github.com/NVIDIA/Flora).

Results appear in `<run-dir>/scores.json`; per-model raw outputs and blinded judge decisions remain in JSONL files alongside it. `config.json` records exact model IDs, guide/reference hashes, frame settings, and episode IDs. Keep it with the run for reproducibility. The API candidates are `gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.1-terra`, `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.3-astra`, `gpt-6-luna`, `gemini-4-argon`, `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-fable-5-2`, `qwen/qwen3-vl-235b-a22b-instruct`, `qwen/qwen3.5-397b-a17b`, `moonshotai/kimi-k3`, and `moonshotai/kimi-k3.1-pro`; NVIDIA FLORA uses the separate GPU adapter above. The archived five-episode pilot used Opus through OpenRouter; the current run uses Anthropic directly. Qwen3-VL's Thinking variant was unavailable through the configured providers, so the older run uses the available Instruct variant.

`--retry-refusals` reruns only policy-refused tasks with the same cached 8 fps frames, retaining the earlier refusal rows for audit. Repeated policy blocks remain recorded as refusals. Use a new run directory when changing the guide. To extend the archived eleven-episode run with another model, pass `--guide benchmark-results/all11-8fps-2026-10-29-plus2/guide.txt` so the exact guide hash matches; the root Markdown guide has the same prose but different bytes.

## Visual input and prompts

**Every API candidate receives frames sampled at 8 fps** and resized to 512 pixels wide. Eight consecutive timestamped frames are arranged in a 4-by-2 contact sheet; this reduces API image count without dropping sampled frames. The same cached sheets and full guide are passed to every API model. For unusually long intervals, the Qwen adapter stacks adjacent sheets vertically to stay within its provider's 32-image limit; every sampled frame remains present. The segmentation pass uses 10-second nonoverlapping scoring cores with one second of context on either side. It predicts action ends and captions without seeing reference boundaries. Only predicted ends inside the core are kept; the structural video start/end are never scored. The description pass gives the model a fixed golden interval and its frames, but no reference detail text. Each fixed interval returns one imperative description or `IDLE`. FLORA uses its native pipeline and the input differences documented above.

## WGO-prompt comparison examples

The article's "Astra on WGO" rows are a separate segmentation run, not copies of
the Shotwell-guided output. Reproduce them with:

```bash
python3 -m scripts.run_wgo_prompt_examples --env .env
```

This uses WGO-Bench's published completed-events prompt, 2-fps contact sheets
with 224-pixel tiles, and the source dataset's episode instructions. Its raw
segments and prompt are in
`benchmark-results/wgo-prompt-examples/astra-official.jsonl`. The article's
"Astra on Shotwell-Bench" rows instead come from the 8-fps guided run. The
comparison markers report segmentation only and apply each benchmark's own
boundary-matching rule, not the description judge.

## WGO comparison archive

The [full public WGO-Bench dataset](https://huggingface.co/datasets/macrodata/WGO-Bench)
was evaluated independently for six additional model versions. These are
**not** NVIDIA-reported scores or an exact reproduction of its unpublished
prompts. All six models use the public WGO pipeline:
2-fps timestamped contact sheets with 224-pixel tiles in a 5-column layout,
followed by seeded relabeling of each predicted interval using up to five
uniformly sampled frames from it and its neighboring predicted intervals.
Reference labels and end times are not given to the generation stage. The
public WGO rubric uses Gemini 3.5 Flash to judge temporally eligible captions;
joint F1 is averaged equally across HomER, DROID, and Galaxea.

Install the WGO dependencies with `pip install -e '.[wgo]'` and download the
dataset outside the repository, then run the resumable stages:

```bash
curl -fL --continue-at - -o ~/.cache/shotwell-bench/wgo-annotations.parquet \
  'https://huggingface.co/datasets/macrodata/WGO-Bench/resolve/main/data/annotations.parquet?download=true'
python scripts/run_wgo_comparison.py --stage prepare
python scripts/run_wgo_comparison.py --stage segment --workers 32 --env .env
python scripts/run_wgo_comparison.py --stage caption --workers 24 --env .env
python scripts/score_wgo_comparison.py --model-workers 6 --workers 8 --env .env
```

The scripts default to `benchmark-results/wgo-ranking-2026-10-30-v3` and save
raw segmentation, caption, judgment, and score files there. Repeating any
stage skips completed tasks. The WGO scores are not directly comparable with
Shotwell's selected 11 episodes and different scoring rule.

## Scoring

**Segmentation.** Predictions are matched one-to-one to reviewed boundary windows (inclusive minimum/maximum) using the same minimum-cost assignment as Job 690's boundary scorer. Major boundaries contribute to recall; minor boundaries are optional valid splits and contribute to precision when matched. Unmatched predictions are false positives; missed major boundaries are false negatives. Start/end markers are structural, not scored. Predictions within 0.08 s of each other are deduplicated. Segmentation F1 is the micro F1 across selected episodes.

**Descriptions.** A blinded, text-only GPT-6 Astra judge sees a model's output plus that interval's required and optional reference details. Each distinct required action must be present with the correct core verb, object, and hand; bracketed alternatives are acceptable. The judge allows compatible extra specificity (for example, “water” for “liquid”) and slight generalizations that leave the core action clear. It still rejects contradictions, separate actions absent from the reference, and unsupported outcomes or intentions. Each matched required detail is a true positive, each missing required detail is a false negative, and each unsupported action/factual claim or format violation is a false positive. Optional details may be mentioned but need not be. The judge has no video access. Description F1 is the micro F1 over required details and unsupported claims. **Overall F1 = segmentation F1 × description F1.** The result JSON includes counts and per-episode diagnostics, not only rounded scores. Judgment checkpoints include a rubric version in their key, so changes to this policy trigger fresh judgments.

If a provider refuses a visual input under its content policy, the run records the refusal and scores that window as producing no annotation. It does not alter the 8 fps input to evade the block. The aggregate results report refused-task counts so model scores can be interpreted with that caveat.

This judge is itself a model and uses Astra, one of the candidates. Its decisions should be audited before making strong comparative claims. The reference can also be incomplete or ambiguous. These 11 selected episodes are not a population estimate for all of WGO-Bench. Contact sheets preserve 8 fps sampling but are not the same input format as a native video API.

## Maintainer reference export

The runner never connects to Shotwell's database. Maintainers can refresh the public JSON with `pip install -e '.[export]'` and `python scripts/export_references.py --env /path/to/private.env`. The export includes only visible episode IDs, timestamps, tolerances, golden/optional boundary status, and human decisions marked `required` or `optional`; it excludes model suggestions, review identities, and credentials. Review the diff before publishing an updated reference snapshot.

Run `python -m unittest discover -s tests -v` for the reference and scoring checks.
