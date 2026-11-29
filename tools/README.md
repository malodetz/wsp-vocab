# tools/saving_potential.py

Estimate how many **input and output tokens** a set of new vocabulary entries could save on *your own* chat
logs — without any model, without weights, without mlx. It applies the token-selection procedure of the
project spec (§5.3) to your data and measures the saving by actual re-tokenisation on a held-out time slice.

## Requirements

```
pip install tokenizers            # required
pip install transformers          # optional: enables the tokenizer's chat template for message inputs
```

## Input

A JSONL file, one chat request per line, OpenAI-style, with a timestamp. Recognised fields (first match wins):

| field | where |
|---|---|
| timestamp | `timestamp` / `ts` / `time` / `created` / `date` / `created_at` (ISO-8601 string or epoch seconds/ms) |
| input | `request.messages` or `messages` (list of `{role, content}`; chat template if available, else contents joined by `\n`), or `request.prompt` / `prompt` (string) |
| output | `response.choices[0].message.content`, `response.choices[0].text`, `response.content`, `response.output_text`, or a top-level string `response` / `completion` / `output` / `answer` / `result` |

Malformed lines are skipped and counted (`rows.bad_lines`). Requests are sorted by timestamp.

## Usage

```
python tools/saving_potential.py --logs chats.jsonl --tokenizer Qwen/Qwen3.5-4B --out potential.json
python tools/saving_potential.py --logs chats.jsonl --tokenizer /path/to/tokenizer_dir --no-strings
python tools/saving_potential.py --logs chats.jsonl --tokenizer <name> --w-in 0.25 --min-df 3 --max-m 2048 --top 50
```

`--tokenizer` is a Hugging Face name or a local directory containing `tokenizer.json`.
`--no-strings` suppresses the decoded text of the candidates (token IDs and counts only).

## Procedure

1. **Time split**: first 80 % of the requests (by timestamp) = SELECT, last 20 % = HELD-OUT.
2. **Candidates** on SELECT: all sequences of 2–4 old token IDs, counted separately over input streams
   (`f_in`) and output streams (`f_out`); a candidate must occur in at least `--min-df` distinct requests on a
   side to count there. Leading-space variants are different candidates. Excluded: sequences containing
   added/special tokens, or a newline token followed by whitespace tokens (variable indentation).
3. **Score** `G = w_in·f_in·(k−1) + w_out·f_out·(k−1)` with `w_out = 1`, `w_in = --w-in` (default 0.25).
4. **Overlap-aware greedy selection**: take the best candidate, mark its (unconsumed) occurrences as consumed in
   both streams, recount the others, repeat — up to `--max-m`.
5. **Saving by actual re-tokenisation** (greedy left-to-right longest match with the chosen set) on the
   HELD-OUT (and, for reference, SELECT) streams at m = 32, 128, 512, 2048 (or the largest m available):
   `saving = 1 − new_tokens / old_tokens`, reported separately for input and output tokens.

## Output

One JSON: parameters, row/token counts of both splits, `heldout_saving` and `select_saving` per m for input
and output, and the `top_candidates` (new_id, old-ID sequence, k, f_in, f_out, G, and the decoded text unless
`--no-strings`). **No raw log text is ever printed or written** (the test checks this). The new IDs are
0..m−1 in the output; real IDs start at the model's vocabulary size.

## Reading the numbers

* The output saving is the ceiling for *this tokenizer and this data*: a model can only realise it if the new
  tokens are actually emitted (and read) correctly — that is the hard part (see docs/v1/REPORT_v1.md).
* Input tokens are counted per message; if the tokenizer has no chat template (or `transformers` is not
  installed), template tokens are not counted and `chat_template_used` is `false`.
* Greedy replacement is within 1 % of the optimal (DP) replacement on the data measured in this project.

## Test

```
python tools/test_saving_potential.py        # synthetic 60-request file, local tokenizer if present else gpt2
```
