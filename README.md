# ES-MemEval

This repository contains the dataset and code for our paper: "ES-MemEval: Benchmarking Conversational Agents on Personalized Long-Term Emotional Support".

## Enviroment Setup

### Dependency Installation

To execute the code in this repository, please install the required dependencies using Anaconda with the following commands:

```sh
conda create -n ES_MemEval python=3.13.5
conda activate ES_MemEval
pip install -r requirements.txt
```

The experiments were conducted on the following environments and have been verified to run successfully on various configurations:

- Operating System: Ubuntu 18.04.5 LTS (also tested on Ubuntu 24.04.3 LTS)

- GPU: NVIDIA TITAN RTX / GeForce RTX 3080 / A100

- CUDA Version: 12.4 (also verified with CUDA 13.0)

### Python Configuration

The `PYTHONPATH` environment variable should be configured to point to the `src` directory to ensure correct module imports :

```sh
export PYTHONPATH="./src"    # Should be replaced with an absolute path, unless the working directory is fixed to the repository root. (In VSCode, this will be automatically configured.)
```

### Project Configuration

All project-level configurations are defined in `src/exe/common_configurations.py`, which specifies key parameters such as API endpoints for large language models (LLMs), data and output paths, and other global settings.

#### LLM Configuation

By default,  the OpenAI API key is loaded from
 `./secrets/open_ai_api_key.txt` (a relative path).
 To modify this behavior, locate and update the following expression in `common_configurations.py`:

```python
_csfile.read_all_text("./secrets/open_ai_api_key.txt")
```

Likewise, the default configuration defines other LLM endpoints as locally hosted on `_vllm_host`, exposed through OpenAI-compatible APIs on ports `8911`–`8913`. 

These parameters can be modified in `common_configurations.py` if alternative hosts or ports are required. 

To deploy equivalent services locally, the models can be launched using **vLLM** as illustrated below:

```sh
# Create a vLLM environment
conda create -n ES_MemEval_vLLM python=3.12
conda activate ES_MemEval_vLLM
pip install uv
uv pip install vllm --torch-backend=auto

# Some models may require the signing of agreements
hf auth login

# Download and serve the models
vllm serve mistralai/Mistral-Small-3.1-24B-Instruct-2503 --port 8911
vllm serve mistralai/Ministral-8B-Instruct-2410 --port 8912
vllm serve microsoft/Phi-3-medium-128k-instruct --port 8913
```

#### Multiprocessing

All experimental scripts support multiprocessing. Setting `multiprocessing_workers` to a value greater than zero enables parallel execution. However, during the first run, model downloads may occur; therefore, it is recommended to first run with `multiprocessing_workers = 0` to verify correctness, and then restart the experiment with multiprocessing enabled. 

To avoid console clutter caused by simultaneous process outputs, the standard output is suppressed during execution. Only summary messages are displayed before and after the experiment. Some models may print progress logs during their initial download phase, which can temporarily dominate the console output. If the model download has completed but no new logs appear, the experiment is likely already in progress.

## Dataset Access

The EvoEmo dataset is provided in this repository at `data/evo_emo.json`.  

For external Python projects, data loading utilities are available in `src/lib/shared/data_provider`.

## Running the Code

After completing the environment setup, experiments can be executed by running the corresponding scripts located in the exe directory. For example, to evaluate the question-answering task using the Mistral-8B model with full dialogue history, run:

```sh
python ./src/exe/qa/qa_mistral8b_full.py
```

By default, a directory named by current datetime will be created in `./outputs/qa_mistral8b_full`. Result of each seeker will be saved as a `csv` file in a sub-directory named with the seeker's id. The contents of this file will be updated in real time to show the current progress. After running, you can check `exception.csv` to see if any exceptions occurred in each process; the final results of all seekers are merged into `result.csv`.

### QA scoring for new runs

New QA runners pass a condition label to `QaExperiment.start(seekers, workers, condition=...)`.
`QaExperimentParameters` takes the output directory and a history-to-context function; the answer and judge
models come from `src/exe/common_configurations.py`. The paper-reproduction scripts
below are historical and do not use this interface.

The benchmark seeker IDs are saved in `data/qa_seeker_ids.txt` in sample order.
Run a condition from the repository root:

```sh
PYTHONPATH=src python -m exe.qa.run_qa no_memory p12 --limit 3
PYTHONPATH=src python -m exe.qa.run_qa full_history p12 --limit 3
```

Omit `--limit` to run all questions for the seeker. `no_memory` sends no history;
`full_history` sends every dialogue turn before the question, without truncation.
Register new context functions or memory backends in `src/lib/qa/qa_context.py`.

Each condition writes `result.csv`. A question ID combines the dataset group ID and
question index. Latency is wall-clock seconds for answer generation; token counts
are provider-reported for the answer call and blank if unavailable. An `unknown`
answer counts as an abstention. `score` is the median of `judge_score_1`,
`judge_score_2`, and `judge_score_3`. Each grade gets up to three retries;
if fewer than three grades succeed, `judge_failed` rows retain any successful
grades and have a blank score. Failed or empty answers still score zero.

To fill missing grades without generating new answers, run
`PYTHONPATH=src python -m exe.qa.regrade_qa path/to/result.csv`. For two older,
single-grading CSVs, pass the second one with `--second-pass path/to/regraded.csv`.
This writes a separate `*_median.csv`.

Call `summarize_results(path)` from `lib.qa.qa_experiment` on a single condition's
CSV. Score means exclude blank scores but include zeros; abstention rate uses
all rows. The offline QA tests run with `PYTHONPATH=src python -m unittest discover -s tests`.

To compare conditions offline, run `python src/exe/qa/analyze_qa.py first.csv second.csv ...`.
Pass `--eligible CONDITION` for each condition allowed to win; all inputs still
appear in the summaries. The comparison requires identical seeker/question
pairs for the top two eligible conditions and stops if any input has
`judge_failed` rows. Means for timing and token fields skip blank values.

### Mem0

Use a dedicated Python 3.12 environment with Emobot's `requirements-memory-mem0.txt`
installed from its repository root. With that environment active, launch the
service from the ES-MemEval root:

```sh
(
  set +x
  set -eu
  umask 077
  unset RENDER MEMORY_PRIVATE_SERVICE
  DEEPSEEK_API_KEY="$(cat secrets/deepseek_api_key.txt)"
  EMOBOT_MEMORY_EMBEDDING_API_KEY="$(cat secrets/open_ai_api_key.txt)"
  export DEEPSEEK_API_KEY EMOBOT_MEMORY_EMBEDDING_API_KEY
  export PYTHONDONTWRITEBYTECODE=1
  mkdir -p memory_store/mem0
  run_dir="$PWD/memory_store/mem0/$(date -u +%Y-%m-%d_%H-%M-%S)"
  mkdir "$run_dir"
  exec python3.12 ../emobot-main/emobot/run_memory_engine.py mem0 --data "$run_dir"
)
```

Once the service is listening on loopback, run from a second terminal with the
QA Python 3.13 environment:

```sh
PYTHONPATH=src python3.13 -m exe.qa.run_qa mem0 p17
```

Start the service with a **new** storage folder for a rerun, and keep old
folders. The runner checks for existing scoped memories before ingesting and
never purges. The logical `bench_mem0_p17` scope maps to `prod_mem0_u0_c17` in
the HTTP payload because the Emobot service requires that format. `--limit`
limits questions only; ingestion still uses all of the seeker's user turns.

Mem0, ReMe and Cognee add `memory_text` and `recall_latency` (seconds) to each result row.
`ingestion_time` (seconds, excluding the empty-scope check) and `failed_writes`
are recorded once per seeker, on the first row. Writes that still fail after
three retries are logged and counted. Recall errors are kept as zero-score
rows without calling the answer model. Regrading preserves these fields.

### ReMe

Use a dedicated Python 3.12 environment with Emobot's `requirements-memory-reme.txt`
installed. From the ES-MemEval root:

```sh
(
  set +x
  set -eu
  umask 077
  unset RENDER MEMORY_PRIVATE_SERVICE
  DEEPSEEK_API_KEY="$(cat secrets/deepseek_api_key.txt)"
  EMOBOT_MEMORY_EMBEDDING_API_KEY="$(cat secrets/open_ai_api_key.txt)"
  export DEEPSEEK_API_KEY EMOBOT_MEMORY_EMBEDDING_API_KEY
  export PYTHONDONTWRITEBYTECODE=1 LOGURU_DIAGNOSE=false
  mkdir -p memory_store/reme
  run_dir="$PWD/memory_store/reme/$(date -u +%Y-%m-%d_%H-%M-%S)"
  mkdir "$run_dir"
  printf 'ReMe run folder: %s\n' "$run_dir"
  exec python3.12 ../emobot-main/emobot/run_memory_engine.py reme --data "$run_dir" >"$run_dir/service.log" 2>&1
)
```

From a second terminal, use the printed `--data` folder:

```sh
PYTHONPATH=src python3.13 -m exe.qa.run_qa reme p17 --reme-run-dir "memory_store/reme/REPLACE_WITH_RUN_DATE_TIME"
```

ReMe runs on `127.0.0.1:18762`. Its request shapes are copied from Emobot's lab
adapter; `bench_reme_p17` maps to `prod_reme_u0_c17`. The runner checks the local
workspace file before writing because ranked recall can omit stored items. Pass
the exact folder used by the running service. Always create a fresh run folder
for a rerun and keep the old one; the runner never calls the purge endpoint.

### Cognee

Use a dedicated Python 3.12 environment with Emobot's `requirements-memory-cognee.txt`
installed. The unchanged launcher requires a dedicated mount point. On macOS,
create a sparse disk image and mount it inside a fresh run folder. From the
ES-MemEval root:

```sh
(
  set +x
  set -eu
  umask 077
  mkdir -p memory_store/cognee
  run_dir="$PWD/memory_store/cognee/$(date -u +%Y-%m-%d_%H-%M-%S)"
  mkdir "$run_dir" "$run_dir/disk"
  hdiutil create -quiet -size 2g -type SPARSE -fs APFS -volname 'Cognee benchmark' "$run_dir/store.sparseimage"
  hdiutil attach -quiet -nobrowse -noautoopen -mountpoint "$run_dir/disk" "$run_dir/store.sparseimage"
  python3.12 -c 'from secrets import token_urlsafe; print(token_urlsafe(32))' >"$run_dir/local-api-key"
  EMOBOT_COGNEE_API_KEY="$(cat "$run_dir/local-api-key")"
  DEEPSEEK_API_KEY="$(cat secrets/deepseek_api_key.txt)"
  EMOBOT_MEMORY_EMBEDDING_API_KEY="$(cat secrets/open_ai_api_key.txt)"
  export EMOBOT_COGNEE_API_KEY DEEPSEEK_API_KEY EMOBOT_MEMORY_EMBEDDING_API_KEY
  export MEMORY_ENGINE=cognee MEMORY_DISK="$run_dir/disk"
  export PYTHONDONTWRITEBYTECODE=1 LITELLM_LOCAL_MODEL_COST_MAP=True
  unset DB_PROVIDER DB_PATH DB_NAME GRAPH_DATABASE_PROVIDER VECTOR_DB_PROVIDER
  app_dir="$PWD/../emobot-main/emobot"
  printf 'Cognee run folder: %s\n' "$run_dir"
  cd "$MEMORY_DISK"
  exec python3.12 -m uvicorn --app-dir "$app_dir" run_graph_memory:app \
    --host 127.0.0.1 --port 18763 --no-access-log >"$run_dir/service.log" 2>&1
)
```

From a second terminal, use the printed run folder:

```sh
set +x
run_dir="memory_store/cognee/REPLACE_WITH_RUN_DATE_TIME"
EMOBOT_COGNEE_API_KEY="$(cat "$run_dir/local-api-key")" \
  PYTHONPATH=src python3.13 -m exe.qa.run_qa cognee p17 --cognee-disk "$run_dir/disk"
```

Cognee uses the lab's `/write` and `/recall` payloads. For example,
`bench_cognee_p17` maps to `prod_cognee_u0_c17`. The session date is sent at
midnight UTC; each seeker turn gets a positive, sequential ID reused on retries.
The runner checks the local SQLite dataset index in read-only mode before writing.
Use the exact disk passed to the service. After stopping the service, detach
with `hdiutil detach "$run_dir/disk"` and keep the disk image. Never reuse a
populated scope for a rerun.

### Relaxed recall

Use `cognee_relaxed`, `mem0_relaxed`, or `reme_relaxed` in `run_qa` to
query an existing completed store. Do not mount the original writable:
run the local service on a copy or filesystem snapshot, and allow only its
recall endpoint (`/recall`, `/search`, or `/retrieve_personal_memory`).
The QA runner neither checks for an empty scope nor ingests anything in
these conditions. Cognee relaxed needs `EMOBOT_COGNEE_API_KEY` but no
`--cognee-disk`; ReMe relaxed needs no `--reme-run-dir`.
Cognee stores absolute vector database paths. With the original image
detached, mount its snapshot at the original mount point so those paths
resolve to the snapshot only.

Relaxed recall keeps the 2,000-token cap but removes the 400-character
per-item cap. Mem0 and ReMe accept at most 20 requested items; ReMe's
reranker returns at most 5. Cognee fixes `top_k=5` on the server.
New memory result CSVs include the number of items returned by the service
and the token count of the text actually sent to the answer model.

### Graphiti checkpoint

Graphiti uses the graph service's `/write` and `/recall` payloads and
timestamps user turns at midnight UTC. Before ingesting a scope, check
the local Relate episode index: an empty recall does not prove that the
scope is empty. Run QA with the completed ingestion times and failed-write
counts passed to `QaExperiment.start(preingested=...)`; this avoids
ingesting any seeker twice. An empty successful recall is answered without
memory text and is still graded. In relaxed Graphiti, the service's
five-result cap stays fixed; only the per-item character limit is removed.

### Script Configuration

Besides `common_configurations.py`, to ensure that configuration can be modified independently of other scripts, there will be a `Config` class in any executable script. Its scope is limited to this script.

### Experiment List

Here is a list showing the execute scripts, and its relationship to our manuscript.

#### Table 3

<table>
    <tr>
        <th rowspan="2">Category</th>
        <th rowspan="2">Model</th>
        <th colspan="6">F1 Score (%) ↑</th>
        <th colspan="6">BERTScore (%) ↑</th>
        <th colspan="6">LLM-as-Judge (0-2) ↑</th>
    </tr>
    <tr>
        <th>IE</th>
        <th>TR</th>
        <th>CD</th>
        <th>Abs</th>
        <th>UM</th>
        <th>All</th>
        <th>IE</th>
        <th>TR</th>
        <th>CD</th>
        <th>Abs</th>
        <th>UM</th>
        <th>All</th>
        <th>IE</th>
        <th>TR</th>
        <th>CD</th>
        <th>Abs</th>
        <th>UM</th>
        <th>All</th>
    </tr>
    <tr>
        <td rowspan="3">Base</td>
        <td>Mistral-8B</td>
        <td colspan="18"><code>exe/qa/qa_mistral8b_full.py</code></td>
    </tr>
    <tr>
        <td>Phi-3-Medium</td>
        <td colspan="18"><code>exe/qa/qa_phi3_full.py</code></td>
    </tr>
    <tr>
        <td>Mistral-24B</td>
        <td colspan="18"><code>exe/qa/qa_mistral24b_full.py</code></td>
    </tr>
    <tr>
        <td rowspan="3">Base + RAG</td>
        <td>Mistral-8B + RAG</td>
        <td colspan="18"><code>exe/qa/qa_mistral8b_rag.py</code></td>
    </tr>
    <tr>
        <td>Phi-3-Medium + RAG</td>
        <td colspan="18"><code>exe/qa/qa_phi3_rag.py</code></td>
    </tr>
    <tr>
        <td>Mistral-24B + RAG</td>
        <td colspan="18"><code>exe/qa/qa_mistral24b_rag.py</code></td>
    </tr>
    <tr>
        <td rowspan="2">Commercial</td>
        <td>GPT-3.5-turbo(4K)</td>
        <td colspan="18"><code>exe/qa/qa_gpt35turbo_full.py</code></td>
    </tr>
    <tr>
        <td>GPT-4o(16K)</td>
        <td colspan="18"><code>exe/qa/qa_gpt4o_full.py</code></td>
    </tr>
    <tr>
        <td rowspan="2">Commercial + RAG</td>
        <td>GPT-3.5-turbo + RAG</td>
        <td colspan="18"><code>exe/qa/qa_gpt35turbo_rag.py</code></td>
    </tr>
    <tr>
        <td>GPT-4o + RAG</td>
        <td colspan="18"><code>exe/qa/qa_gpt4o_rag.py</code></td>
    </tr>
</table>

#### Table 4

<table>
    <tr>
        <th rowspan="2">Retrieval Granularity</th>
        <th rowspan="2">Top-k</th>
        <th colspan="3">Answer Prediction</th>
        <th colspan="2">Retrieval Accuracy</th>
    </tr>
    <tr>
        <th>F1 Score (%) ↑</th>
        <th>BERTScore (%) ↑</th>
        <th>LLM-as-Judge (0-2) ↑</th>
        <th>R@k (%) ↑</th>
        <th>NDCG@k (0-2) ↑</th>
    </tr>
    <tr>
        <td rowspan="3">Turn-level</td>
        <td>10</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_rag_turn_10.py</code></td>
        <td rowspan="3" colspan="2"><code>exe/qa_retrieval/qa_retrieval_turn.py</code></td>
    </tr>
    <tr>
        <td>20</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_rag_turn_20.py</code></td>
    </tr>
    <tr>
        <td>30</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_rag_turn_30.py</code></td>
    </tr>
    <tr>
        <td rowspan="3">Round-level</td>
        <td>5</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_rag_round_5.py</code></td>
        <td rowspan="3" colspan="2"><code>exe/qa_retrieval/qa_retrieval_round.py</code></td>
    </tr>
    <tr>
        <td>10</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_rag_round_10.py</code></td>
    </tr>
    <tr>
        <td>15</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_rag_round_15.py</code></td>
    </tr>
    <tr>
        <td rowspan="3">session-level</td>
        <td>2</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_rag_session_2.py</code></td>
        <td rowspan="3" colspan="2"><code>exe/qa_retrieval/qa_retrieval_session.py</code></td>
    </tr>
    <tr>
        <td>4</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_rag.py</code></td>
    </tr>
    <tr>
        <td>8</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_rag_session_8.py</code></td>
    </tr>
</table>

#### Table 5

<table>
    <tr>
        <th>Model</th>
        <th>Context</th>
        <th>F1 Score ↑</th>
        <th>BERTScore ↑</th>
        <th>LLM-as-Judge ↑</th>
    </tr>
    <tr>
        <td rowspan="4">Mistral-8B</td>
        <td>2K</td>
        <td colspan="3"><code>exe/qa/qa_mistral8b_full_2k.py</code></td>
    </tr>
    <tr>
        <td>4K</td>
        <td colspan="3"><code>exe/qa/qa_mistral8b_full_4k.py</code></td>
    </tr>
    <tr>
        <td>8K</td>
        <td colspan="3"><code>exe/qa/qa_mistral8b_full_8k.py</code></td>
    </tr>
    <tr>
        <td>20K</td>
        <td colspan="3"><code>exe/qa/qa_mistral8b_full.py</code></td>
    </tr>
    <tr>
        <td rowspan="4">Mistral-24B</td>
        <td>2K</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_full_2k.py</code></td>
    </tr>
    <tr>
        <td>4K</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_full_4k.py</code></td>
    </tr>
    <tr>
        <td>8K</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_full_8k.py</code></td>
    </tr>
    <tr>
        <td>20K</td>
        <td colspan="3"><code>exe/qa/qa_mistral24b_full.py</code></td>
    </tr>
</table>

#### Table 6

<table>
    <tr>
        <th rowspan="2">Category</th>
        <th rowspan="2">Model</th>
        <th colspan="3">ROUGE (%) ↑</th>
        <th colspan="3">Event-based Metrics (%) ↑</th>
        <th rowspan="2">LLM Score (0-5) ↑</th>
    </tr>
    <tr>
        <th>ROUGE-1</th>
        <th>ROUGE-2</th>
        <th>ROUGE-L</th>
        <th>Precision</th>
        <th>Recall</th>
        <th>F1</th>
    </tr>
    <tr>
        <td rowspan="3">Base</td>
        <td>Mistral-8B</td>
        <td colspan="7"><code>exe/sum/sum_mistral8b_full.py</code></td>
    </tr>
    <tr>
        <td>Phi-3-Medium</td>
        <td colspan="7"><code>exe/sum/sum_phi3_full.py</code></td>
    </tr>
    <tr>
        <td>Mistral-24B</td>
        <td colspan="7"><code>exe/sum/sum_mistral24b_full.py</code></td>
    </tr>
    <tr>
        <td rowspan="3">Base + RAG</td>
        <td>Mistral-8B + RAG</td>
        <td colspan="7"><code>exe/sum/sum_mistral8b_rag.py</code></td>
    </tr>
    <tr>
        <td>Phi-3-Medium + RAG</td>
        <td colspan="7"><code>exe/sum/sum_phi3_rag.py</code></td>
    </tr>
    <tr>
        <td>Mistral-24B + RAG</td>
        <td colspan="7"><code>exe/sum/sum_mistral24b_rag.py</code></td>
    </tr>
    <tr>
        <td rowspan="2">Commercial</td>
        <td>GPT-3.5-turbo(4K)</td>
        <td colspan="7"><code>exe/sum/sum_gpt35turbo_full.py</code></td>
    </tr>
    <tr>
        <td>GPT-4o(16K)</td>
        <td colspan="7"><code>exe/sum/sum_gpt4o_full.py</code></td>
    </tr>
    <tr>
        <td rowspan="2">Commercial + RAG</td>
        <td>GPT-3.5-turbo + RAG</td>
        <td colspan="7"><code>exe/sum/sum_gpt35turbo_rag.py</code></td>
    </tr>
    <tr>
        <td>GPT-4o + RAG</td>
        <td colspan="7"><code>exe/sum/sum_gpt4o_rag.py</code></td>
    </tr>
</table>

#### Table 7

<table>
    <tr>
        <th>Memory Setting</th>
        <th>Model</th>
        <th>Recall ↑</th>
        <th>Weighted Score ↑</th>
    </tr>
    <tr>
        <td rowspan="5">No-Mem.</td>
        <td>Mistral-8B</td>
        <td colspan="2"><code>exe/dg/dg_mistral8b.py</code></td>
    </tr>
    <tr>
        <td>Phi-3-Medium</td>
        <td colspan="2"><code>exe/dg/dg_phi3.py</code></td>
    </tr>
    <tr>
        <td>Mistral-24B</td>
        <td colspan="2"><code>exe/dg/dg_mistral24b.py</code></td>
    </tr>
    <tr>
        <td>GPT-3.5-turbo</td>
        <td colspan="2"><code>exe/dg/dg_gpt35turbo.py</code></td>
    </tr>
    <tr>
        <td>GPT-4o</td>
        <td colspan="2"><code>exe/dg/dg_gpt4o.py</code></td>
    </tr>
    <tr>
        <td rowspan="5">Full-Hist.</td>
        <td>Mistral-8B</td>
        <td colspan="2"><code>exe/dg/dg_mistral8b_full.py</code></td>
    </tr>
    <tr>
        <td>Phi-3-Medium</td>
        <td colspan="2"><code>exe/dg/dg_phi3_full.py</code></td>
    </tr>
    <tr>
        <td>Mistral-24B</td>
        <td colspan="2"><code>exe/dg/dg_mistral24b_full.py</code></td>
    </tr>
    <tr>
        <td>GPT-3.5-turbo</td>
        <td colspan="2"><code>exe/dg/dg_gpt35turbo_full.py</code></td>
    </tr>
    <tr>
        <td>GPT-4o</td>
        <td colspan="2"><code>exe/dg/dg_gpt4o_full.py</code></td>
    </tr>
    <tr>
        <td rowspan="5">RAG</td>
        <td>Mistral-8B</td>
        <td colspan="2"><code>exe/dg/dg_mistral8b_rag.py</code></td>
    </tr>
    <tr>
        <td>Phi-3-Medium</td>
        <td colspan="2"><code>exe/dg/dg_phi3_rag.py</code></td>
    </tr>
    <tr>
        <td>Mistral-24B</td>
        <td colspan="2"><code>exe/dg/dg_mistral24b_rag.py</code></td>
    </tr>
    <tr>
        <td>GPT-3.5-turbo</td>
        <td colspan="2"><code>exe/dg/dg_gpt35turbo_rag.py</code></td>
    </tr>
    <tr>
        <td>GPT-4o</td>
        <td colspan="2"><code>exe/dg/dg_gpt4o_rag.py</code></td>
    </tr>
</table>

#### Table 8

<table>
    <tr>
        <th>Memory Setting</th>
        <th>Model</th>
        <th>LT-Mem. ↑</th>
        <th>Pers. ↑</th>
        <th>ES ↑</th>
    </tr>
    <tr>
        <td rowspan="5">No-Mem.</td>
        <td>Mistral-8B</td>
        <td colspan="3"><code>exe/dg/dg_mistral8b.py</code></td>
    </tr>
    <tr>
        <td>Phi-3-Medium</td>
        <td colspan="3"><code>exe/dg/dg_phi3.py</code></td>
    </tr>
    <tr>
        <td>Mistral-24B</td>
        <td colspan="3"><code>exe/dg/dg_mistral24b.py</code></td>
    </tr>
    <tr>
        <td>GPT-3.5-turbo</td>
        <td colspan="3"><code>exe/dg/dg_gpt35turbo.py</code></td>
    </tr>
    <tr>
        <td>GPT-4o</td>
        <td colspan="3"><code>exe/dg/dg_gpt4o.py</code></td>
    </tr>
    <tr>
        <td rowspan="5">Full-Hist.</td>
        <td>Mistral-8B</td>
        <td colspan="3"><code>exe/dg/dg_mistral8b_full.py</code></td>
    </tr>
    <tr>
        <td>Phi-3-Medium</td>
        <td colspan="3"><code>exe/dg/dg_phi3_full.py</code></td>
    </tr>
    <tr>
        <td>Mistral-24B</td>
        <td colspan="3"><code>exe/dg/dg_mistral24b_full.py</code></td>
    </tr>
    <tr>
        <td>GPT-3.5-turbo</td>
        <td colspan="3"><code>exe/dg/dg_gpt35turbo_full.py</code></td>
    </tr>
    <tr>
        <td>GPT-4o</td>
        <td colspan="3"><code>exe/dg/dg_gpt4o_full.py</code></td>
    </tr>
    <tr>
        <td rowspan="5">RAG</td>
        <td>Mistral-8B</td>
        <td colspan="3"><code>exe/dg/dg_mistral8b_rag.py</code></td>
    </tr>
    <tr>
        <td>Phi-3-Medium</td>
        <td colspan="3"><code>exe/dg/dg_phi3_rag.py</code></td>
    </tr>
    <tr>
        <td>Mistral-24B</td>
        <td colspan="3"><code>exe/dg/dg_mistral24b_rag.py</code></td>
    </tr>
    <tr>
        <td>GPT-3.5-turbo</td>
        <td colspan="3"><code>exe/dg/dg_gpt35turbo_rag.py</code></td>
    </tr>
    <tr>
        <td>GPT-4o</td>
        <td colspan="3"><code>exe/dg/dg_gpt4o_rag.py</code></td>
    </tr>
</table>