# NVIDIA Nemotron Challenge - Project Brief

This document is a handoff note for future Codex sessions. It summarizes what is currently understood about the Kaggle competition, this baseline repository, the Kaggle notebook, and the local/Kaggle workflow we should use.

## Competition Context

This repository is a strong baseline for Kaggle's NVIDIA Nemotron Model Reasoning Challenge.

The goal is to improve a NVIDIA Nemotron base model by training a LoRA adapter. The final competition submission is not a full model; it is a LoRA adapter archive, apparently with rank limited to 32. The baseline uses LoRA rank 32.

The tasks are mostly few-shot rule induction problems rather than standard math benchmark problems. Each problem gives several input/output examples, and the model must infer the hidden transformation rule and apply it to a new query.

## Problem Categories

The main categories in `problems.jsonl` are:

- `bit_manipulation`: infer 8-bit transformations from bit columns, NOT, constants, AND/OR/XOR, and `*-NOT` style rules.
- `cipher`: solve substitution ciphers, using a Wonderland word list for unresolved words.
- `numeral`: convert Arabic numerals to Roman numerals.
- `unit_conversion`: infer a multiplicative conversion factor from examples.
- `gravity`: infer the parameter `k` in `d = k * t^2`.
- `equation_numeric_deduce`, `equation_numeric_guess`: infer numeric transformations involving symbolic operators.
- `cryptarithm_deduce`, `cryptarithm_guess`: infer symbol/operator rules, currently often concatenation-like.

Current local state observed so far:

- `problems.jsonl`: 9,500 problems
- Status counts: `rule_found` 8,333, `hypothesis_formed` 249, `rule_unknown` 918
- `reasoning/`: 9,500 files
- `investigations/`: 1,667 files
- `augmentations/`: 8,463 files
- `corpus.jsonl`: 17,963 training entries

## Repository Role

The core value of this repository is not only the training script. The more important pieces are:

1. Deterministic solvers/reasoners that generate correct answers and reasoning traces.
2. Synthetic augmentation tasks that train low-level transformation skills.
3. Tokenized SFT corpus construction with loss masking.
4. A way to train a rank-32 LoRA adapter either through Tinker/Modal or through Kaggle's GPU notebook environment.

## Important Files And Directories

### `problems/`

Contains one detailed JSONL file per competition problem.

### `problems.jsonl`

Index file containing problem id, category, status, and submission. `reasoning.py` updates `status` and `submission`.

### `investigators/`

Experimental rule discovery and analysis scripts.

- `bit_manipulation.py`: brute-forces rotate/shift/NOT/AND/OR/XOR combinations for bit tasks. If it finds a correct rule, it writes `investigations/<id>.txt`.
- `cryptarithm_deduce.py`: backtracking solver for symbol-to-digit and operator mappings. This file appears to have a path bug in its `main()`: it looks for `investigators/problems.jsonl` instead of the repo-root `problems.jsonl`.
- `bit_manipulation_analysis.py`: analyzes bit reasoner accuracy by the number of rule sections.
- `get_examples.py`: extracts hard examples from training logprob indexes.
- `calc_accuracy.py`: computes category-level accuracy from prediction CSVs.
- `augment_data.py`: older/alternate spelling-style augmentation script using tokenizer coverage.

### `reasoners/`

Category-specific deterministic reasoning generators. These do not call an LLM. They use heuristics/search to solve problems and produce long reasoning traces for SFT.

- `bit_manipulation.py`: the most complex reasoner. It compares output bit columns to candidate input-derived columns: Identity, NOT, Constant, AND, OR, XOR, `AND-NOT`, `OR-NOT`, and `XOR-NOT`. It finds stride-consistent left/right runs, builds an 8-bit rule vector, then applies it to the query.
- `cipher.py`: builds a cipher-to-plain mapping from examples. Unknown letters are resolved using `wonderland.txt` word candidates and pattern matching.
- `equation_numeric.py`: tries concatenation, addition, subtraction, multiplication, digit-wise operations, reversed operands, reversed results, and prefix/suffix formats.
- `cryptarithm.py`: currently mainly handles forward/reverse concatenation forms.
- `gravity.py`, `unit_conversion.py`: infer median factor or `k` and emit long arithmetic traces.
- `numeral.py`: deterministic Arabic-to-Roman conversion.
- `store_types.py`: shared `Problem`/`Example` types plus long multiplication/division helpers.

### `reasoning.py`

The reasoning generation orchestrator.

It:

1. Reads `problems.jsonl`.
2. Runs the category-specific generator from `reasoners/`.
3. Extracts the final answer from the last `\boxed{...}` in the reasoning trace.
4. Compares it to the stored answer.
5. Sets `status = rule_found` when correct, otherwise `rule_unknown`.
6. Writes `reasoning/<problem_id>.txt`.
7. Marks problems with an investigation file but no successful reasoning as `hypothesis_formed`.

### `augmenters/` and `augmentation.py`

Synthetic task generators for extra SFT data.

- `spelling`: breaks tokenizer vocabulary words into character-level output.
- `concatenation`: turns `【a】【b】` into `【ab】`.
- `splitting`: turns `【ab】` into `【a】【b】`.
- `lstrip`: strips a leading space inside brackets.
- `matching`: extracts intermediate bit-manipulation matching sections from `reasoning/*.txt` and turns them into standalone training tasks.

`augmentation.py` runs all augmenter modules and writes `augmentations/<id>.txt`.

### `corpus.py`

Builds the tokenized SFT corpus from `reasoning/` and `augmentations/`.

Outputs:

- `corpus.jsonl`: metadata index
- `corpus/<problem_id>/synthetic.jsonl`: masked/unmasked segment files

Mask semantics:

- prompt tokens: mask 0
- completion/reasoning tokens: mask 1

For original competition problems, the completion is roughly:

```text
(reasoning text)
</think>
\boxed{answer}<|im_end|>
```

For augmentations, the completion is roughly:

```text
(completion)
</think><|im_end|>
```

Important: `corpus.py` output is not the exact format read by `kaggle.ipynb`. The notebook reads flat JSON files at `training/sft/<run>/tokens/<id>/synthetic.json`, each containing:

```json
{"tokens": [...], "mask": [...]}
```

### `train_sft.py`

Tinker/Modal-based LoRA SFT script.

Notable settings:

- Base model: `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`
- LoRA rank: 32
- Max length: 8192
- Reads `corpus.jsonl` and `corpus/`
- Saves logprobs and token/mask snapshots under `training/sft/<log_path>/`
- The saved `training/sft/<run>/tokens/<id>/synthetic.json` files are later reused by `kaggle.ipynb`

Important: the current `filter_training_examples()` in `train_sft.py` filters to only the `spelling` category. If run as-is, it will not train on the full corpus. Check this before any new full training run.

## Kaggle Notebook Path

`kaggle.ipynb` appears to be the actual submission notebook used by the baseline author.

Notebook structure:

- Shared config cell: LoRA rank, batch size, LR, number of steps, etc.
- Kaggle-only package install cell.
- `run_training()` contains the full training loop.
- On Kaggle, the final cell calls `run_training()` directly.
- Outside Kaggle, it can launch a Modal `RTX-PRO-6000` worker.

Important hard-coded Kaggle paths:

```python
CORPUS_PATH = "/kaggle/input/datasets/huikang/huikang-nemotron-repository-snapshot/nemotron-master/training/sft/04-08-16-14/tokens"
TRAIN_ORDER_PATH = "/kaggle/input/datasets/huikang/huikang-nemotron-repository-snapshot/nemotron-master/training/sft/04-08-16-14/logprobs/index.jsonl"
TRAIN_CSV_PATH = "/kaggle/input/competitions/nvidia-nemotron-model-reasoning-challenge/train.csv"
```

This means the notebook attaches a Kaggle Dataset containing a repository snapshot, then reads the token files and training order from a specific prior Tinker run: `training/sft/04-08-16-14`.

The string `huikang/nemotron-data` also appears in the notebook, but in the Kaggle branch the actual corpus input is the repository snapshot path above. `huikang/nemotron-data` is mainly relevant to the non-Kaggle/Modal upload path.

Notebook training details:

- Loads the competition base model with `kagglehub.model_download("metric/nemotron-3-nano-30b-a3b-bf16/transformers/default")`.
- Uses Unsloth/PEFT LoRA.
- Manually adds LoRA to `lm_head`.
- Patches the Nemotron Mamba fast path and uses Cut Cross Entropy to avoid materializing logits.
- Trains with weighted token loss using the `mask` array.
- Saves adapter files, renames `lm_head` keys for submission compatibility, and creates `submission.zip`.

The `submission.zip` created by the notebook is the Kaggle competition submission artifact.

## Local vs Kaggle Responsibilities

Recommended split:

### Local

Use local compute for algorithmic/data work:

```sh
python3 reasoning.py
python3 augmentation.py
python3 corpus.py
```

Also local:

- Analyze `rule_unknown` and `hypothesis_formed` problems.
- Inspect and improve `reasoners/*.py`.
- Add or modify `augmenters/*.py`.
- Build/check tokenized corpus.
- Generate the flat token format needed by the Kaggle notebook.
- Package or upload a Kaggle Dataset snapshot.

### Kaggle

Use Kaggle for large-model LoRA training and submission generation:

- Run `kaggle.ipynb`.
- Use Kaggle's NVIDIA Blackwell Pro RTX 6000 GPU.
- Load the 30B Nemotron base model.
- Train the LoRA adapter.
- Produce `submission.zip`.

## Local Machine Notes

The user's local machine has an NVIDIA RTX 5070 Ti.

Operational assumption:

- Local GPU can be useful for light PyTorch checks, tokenizer/corpus validation, smaller debugging runs, and maybe limited small-model experiments.
- Local GPU should not be treated as the primary training environment for the 30B Nemotron LoRA baseline. The Kaggle notebook uses a Blackwell Pro RTX 6000-class environment and specialized package wheels/kernels.
- Main local workload should remain CPU/GPU-light: deterministic reasoner execution, augmentation generation, corpus generation, format conversion, and analysis.
- If we later add local GPU smoke tests, keep them small and optional. Do not design the core workflow around reproducing Kaggle 30B training locally.

Python environment notes from this workspace:

- The repo has `.python-version` set to `3.11`.
- In the current container shell, `python` was blocked by missing pyenv `3.11`, but `python3` worked and reported Python 3.12.3.
- The user plans to use conda locally.
- Local environment requirements should be separated from Kaggle training requirements.

Suggested local requirements scope:

- `tokenizers`
- `transformers`
- `jinja2`
- lightweight analysis dependencies

Keep heavy Kaggle training dependencies out of the default local requirements if possible:

- `torch`
- `unsloth`
- `trl`
- `peft`
- `accelerate`
- `bitsandbytes`
- `mamba_ssm`
- `causal_conv1d`
- `cut-cross-entropy`

The Kaggle notebook installs heavy dependencies from Kaggle input wheel caches. Mixing all of that into a local requirements file may make local setup unnecessarily fragile.

## Current Gap For Our Work

Improving `reasoning.py`, `augmenters/`, or `corpus.py` does not automatically change what `kaggle.ipynb` trains on.

The notebook currently reads:

```text
training/sft/04-08-16-14/tokens/<problem_id>/synthetic.json
```

where each file has:

```json
{"tokens": [...], "mask": [...]}
```

But `corpus.py` currently writes segment JSONL:

```text
corpus/<problem_id>/synthetic.jsonl
```

Therefore, to connect local improvements to Kaggle training, we need one of these:

1. Add a script or modify `corpus.py` to emit Kaggle-notebook-compatible flat token files:
   - output: `training/sft/<new-run>/tokens/<id>/synthetic.json`
   - each file: `{"tokens": [...], "mask": [...]}`
   - also create a training-order file compatible with `TRAIN_ORDER_PATH`, or update the notebook to use a simpler order file

2. Modify `kaggle.ipynb` so it reads `corpus.jsonl` plus `corpus/<id>/synthetic.jsonl` directly.

The first option is likely safer because it changes the notebook less.

## Improvement Workflow

Recommended development loop:

1. Analyze failures locally.
   - Look at `rule_unknown` and `hypothesis_formed` entries in `problems.jsonl`.
   - Inspect `investigations/`, `reasoning/`, and training logprob files.
   - Group failures by category and failure type.

2. Modify code.
   - Rule/reasoning improvements: `reasoners/*.py`
   - Discovery or diagnostics: `investigators/*.py`
   - Extra synthetic skills: `augmenters/*.py`

3. Regenerate local artifacts.
   - `reasoning.py`
   - `augmentation.py`
   - `corpus.py`
   - flat token generation for Kaggle notebook input

4. Update Kaggle Dataset input.
   - Upload a repository snapshot or minimal generated artifacts.
   - Change `CORPUS_PATH` and `TRAIN_ORDER_PATH` in `kaggle.ipynb` to the new run.

5. Run the Kaggle notebook.
   - `RESET_WEIGHTS=True`: train from fresh LoRA initialization.
   - `RESET_WEIGHTS=False`: continue from an existing adapter zip.

6. Submit `submission.zip`.

## Immediate Next Tasks

1. Define a local conda environment for data/reasoning work.
2. Create a converter from `corpus.py` segment output to Kaggle notebook flat token format.
3. Decide how to generate or replace the training-order file currently provided by `training/sft/<run>/logprobs/index.jsonl`.
4. Validate baseline reproduction on Kaggle using the existing `04-08-16-14` artifacts.
5. Start improvement work on `reasoners/` and `augmenters/` after the submission pipeline is reproducible.
