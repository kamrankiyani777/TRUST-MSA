# TrustMSA

Code for the paper *[title withheld for review]*.

Multimodal sentiment models are usually tested with human transcripts. This repository tests what happens when the
transcript is wrong, and whether a model uses the audio to recover. A listening test gives every test clip 13
conditions: a transcript (human, Whisper `asr`, `swap` with sentiment words replaced by their opposites, `swap_new`
with held-out word pairs only) × an input (text only, text + the clip's own audio, text + the audio of another
video), plus audio only. On the *broken* clips (the wrong transcript turns a right text-only answer into a wrong one),
**Δlisten** = accuracy with the own audio − accuracy with another video's audio. It is computed for audio LLMs and
for TrustMSA, a model with a word-level trust gate that compares each transcript word with the audio and reads the
sentence again with untrusted words masked.

```
trustmsa/model.py        TrustMSA: encoders, trust gate, second reading, fusion
trustmsa/train.py        training (corruption, loss, --variant) and the test
listening/conditions.py  asr / swap / swap_new transcripts, split, fixed other-audio mapping
listening/run_llm.py     one audio LLM on the 13 conditions
listening/dlisten.py     broken clips, Δlisten, whole-video bootstrap (2,000, seed 0), one-sided p, Holm
config.yaml              every setting of the paper's runs
wordlists/               words_zh.csv, words_en.csv (sentiment word pairs; held_out = 1: test only)
tests/test_smoke.py      CPU smoke test
```

## Install

Python 3.11, a CUDA GPU (16 GB was enough for every step), and `ffmpeg` on the PATH.

```
pip install -r requirements.txt     # torch/torchvision: from the PyTorch index for your CUDA version
python -m tests.test_smoke          # CPU, about a minute, no data needed
```

MiniCPM-o 2.6 needs a separate environment (Python 3.10, torch 2.7.1, transformers 4.44.2, librosa 0.9.0,
vector-quantize-pytorch 1.18.5, bitsandbytes, and flash-attn 2.7.4, which the model code imports but is not used;
attention runs with sdpa).

## Data

The datasets are **not included** and not redistributed. Request them from their authors:
CH-SIMS v2 (github.com/thuiar/ch-sims-v2) and CMU-MOSI / CMU-MOSEI (e.g. through github.com/thuiar/MMSA).
Put each in `$DATA_ROOT/<SIMS2|MOSI|MOSEI>/` with `label.csv` (video_id, clip_id, text, label, mode; CH-SIMS v2 also
label_A, label_T) and the clips in `Raw/<video_id>/<clip_id>.mp4`, then `export DATA_ROOT=/path/to/datasets`.

Splits: MOSI, MOSEI and CH-SIMS v2 `official` use the `mode` column. The paper's main CH-SIMS v2 split is **by
video**, so that no video is in two splits: the video ids are sorted, shuffled with `random.Random(0)`, and the
first 70% go to train, the next 10% to valid, the last 20% to test (3,124 / 342 / 937 clips).

The word lists were built by fixed rules from common sentiment words. They were **not reviewed by native speakers**.

## Run

All outputs go to `work/` (`work_dir` in config.yaml). Datasets: `chsims2_byvideo`, `chsims2_official`, `mosi`,
`mosei`. Variants: `full`, `one_pass`, `no_gate`, `no_corrupt`, `no_audio_aux`, `no_video`, `plain`, `plain_asr`,
`text_only`, `audio_only`. Audio LLMs: `qwen25omni`, `qwen2audio`, `phi4mm`, `minicpm`.

```
python -m listening.conditions --dataset mosi                       # 1. clips, transcripts, split, other audio
python -m trustmsa.train --dataset mosi --variant full --seed 1     # 2. train + test (seeds 1, 2, 3 in the paper)
python -m listening.run_llm --model qwen2audio --dataset mosi       # 3. one audio LLM, 13 conditions
python -m listening.dlisten work/results_en/llm/* --holm --out dlisten_llm.csv     # 4. Δlisten
python -m listening.dlisten work/results_en/*/seed* --out dlisten_trustmsa.csv
```

In the paper, Holm runs over the 36 audio-LLM cells (4 models × 3 datasets × 3 transcripts): pass the LLM folders of
all three datasets in one `dlisten` call. Notes: the Qwen2.5-Omni loader does not pass the revision to Hugging Face
(as in the paper's runs), so have that revision in your cache; Phi-4-multimodal is the community transformers
conversion (`refs/pr/70`).

## Citation

```
@misc{trustmsa,
  title  = {[withheld for review]},
  author = {Anonymous},
  year   = {[to be added]}
}
```

## License

See LICENSE (placeholder; to be chosen).

