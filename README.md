# Loop count, task type and Turkish multi-hop reasoning

Code for a study of how the number of loops in a looped transformer affects performance by task type, with a focus on Turkish multi-hop questions, and of training-free early exit. Inference only, on a single GPU.

Model: `thinkingmachines/TML-d24-varloop-research`. The released Inkling 2 Mini has its loop count fixed at 3, so it cannot be used for these experiments.

## Files

| File | Purpose |
|---|---|
| `trhop.py` | Generates the Turkish and English multi-hop questions |
| `data.py` | Builds the full question file |
| `run.py` | Runs the model at each loop count |
| `readout.py` | Reads the answers after every loop (Transformers path) |
| `hidden.cpp` | Reads the hidden state after every loop inside llama.cpp |
| `colab.py` | Installs and drives llama.cpp on Google Colab |
| `analyze.py` | Writes the tables and the figure of accuracy by hops |
| `figures.py` | Draws the other three figures from those tables |

## Which path?

| GPU memory | Path | What it measures |
|---|---|---|
| About 60 GB or more | `hf` | Loops 1-5 in one run, plus the hidden-state exit rule |
| 24-32 GB | `server` (llama.cpp, 17.6 GB 4-bit file) | One run per loop count; the hidden-state rule needs `hidden.cpp` as well (`colab.measure_hidden`, 1.5 s per question on an L4) |
| 8 GB | `server` with experts in system RAM (`--cpu-moe`) | The same, much more slowly |

The experiments ran on an L4 (24 GB). The 8 GB setup was not tested.

## Running

    pip install -r requirements.txt
    python -m pytest -q tests
    python data.py --out items.jsonl          # TurkishMMLU may need access approval: --tasks lookup,reading

    # Large GPU
    python run.py hf --out runs/hf.jsonl --limit 50      # short trial first
    python run.py hf --out runs/hf.jsonl

    # 24-32 GB GPU: repeat for T = 1, 2, 3, 4, 5
    llama serve -hf ggml-org/TML-d24-varloop-research-GGUF:IQ4_NL --port 8000 --override-kv inkling2_loop.loop.count=int:1
    # on an 8 GB card add: -ngl 99 --cpu-moe --parallel 1 --ctx-size 8192
    python run.py server --passes 1 --out runs/t1.jsonl

    mkdir -p out && python analyze.py runs/*.jsonl --out out
    python figures.py out

An interrupted run resumes with the same command. Do not mix `hf` and `server` outputs in one analysis, because their quantisation differs.

## What was run

The experiments ran on 26 December 2026 on a Colab L4 GPU with llama.cpp b12939 and the 4-bit IQ4_NL file: 7456 questions at 1-5 loops, 37,280 results, plus the hidden-state measurement on the same questions. The `hf` path was not run with the real weights; the tests cover it on CPU with a small randomly initialised model.
