# NOTES (editor final message; no notes file was submitted)

Submitted **`FINAL_INPUT_ROLE`**.

## Notes

### Mechanism and final changes

The last-subtoken initialization loses prefix information, and the hidden-state mismatch grows through the stack. A partial repair was possible by treating **input direction and norm separately**:

- Used hand-selected combinations of subtoken and lexical embeddings, usually retaining a dominant last-subtoken component.
- For ` in range(`, the plain lexical embedding **`range`** worked better than the original subtoken **` range`**.
- Added a small, weight-derived recurrent-gate correction to the `range` input row. It increased the layer-0 mean write-gate activation from approximately **0.664 to 0.777**, while leaving the mean decay projection nearly unchanged. This improved continuation fidelity beyond the semantic blend alone.

The final patch changes **input rows only**. It retains the starting **output rows and zero biases**, and contains **no body edits**. No gradients, optimizers, or solver-based fitting were used.

### Final DEV-EDIT probe

| Metric | Starting patch | Final patch |
|---|---:|---:|
| First-token KL | 0.7113 | **0.4874** |
| Next-eight-token KL | 0.3829 | **0.2952** |
| First-token top-1 agreement | 82.88% | **88.72%** |
| Next-eight top-1 agreement | 88.62% | **90.81%** |
| Emission recall | 0.3755 | **0.3130** |
| Emission false-positive rate | 0.000327 | **0.000244** |

Final CONTROL NLL change: **+0.00430**, below the **+0.05** limit; **no side effects flagged**. Final `drift_old_KL_mean`: **0.00692**.

Important per-token results:

| Token | First KL: start → final | Next-eight KL: start → final |
|---|---:|---:|
| ` = int(next` | 0.0837 → **0.0746** | 0.3807 → **0.3247** |
| ` in range(` | 1.3143 → **0.5294** | 0.4092 → **0.1757** |
| ` = int(input` | 0.2210 → **0.1930** | 0.2887 → **0.2564** |
| ` = iter(input` | 0.1406 → 0.2095 | 0.5387 → **0.4241** |
| `        print("` | 1.1774 → **0.4032** | 0.2317 → **0.1297** |
| ` = max(max` | 0.2861 → **0.2116** | 0.0147 → **0.0119** |

`iter(input` preserves **100% first-token top-1 agreement**, despite its higher first-token KL.

The probe still force-tests disabled IDs, so its aggregate input metrics include their remaining errors. Their masked-output calibration values are not meaningful.

### Disabled tokens

- **248323 — ` = set()\n`**: persistently poor input interpretation; baseline first-token KL was 4.47. Input-row experiments did not repair it reliably.
- **248325 — ` max(0,`**: poor first-token and continuation behavior, with very few supporting examples.

The principal emitting tokens, **`range` and `iter(input`**, remain enabled.

### Checks run

Ran **14 successful probes and both permitted minis**. Probe progression included:

| Candidate | First KL | Next-eight KL | Recall |
|---|---:|---:|---:|
| Initial blend | .7320 | .3786 | .313 |
| Norm/semantic v2 | .6025 | .3488 | .313 |
| Norm/semantic v3 | .5359 | .3212 | .313 |
| v4 with emission boost | .4881 | .3171 | .524 |
| Safe-route, bias .20 | .4772 | .3053 | .337 |
| Output contrast | .4775 | .3063 | .411 |
| Safe-route, bias .25 | .4774 | .3053 | .337 |
| Safe-route, bias .35 | .4777 | .3069 | .480 |
| Input v5 | .5550 | .2991 | .313 |
| Input v6 | .4944 | .2984 | .313 |
| Query-preserving v7 | .4874 | .3032 | .313 |
| Recurrent-gate v9 | .4818 | .2996 | .313 |
| **Final** | **.4874** | **.2952** | **.313** |

The additional successful probe was a one-coordinate final-normalization S2 diagnostic.

**Generation checks exposed substantial remaining limitations:**

| Mini candidate | Pass@1 | Use rate | Syntax OK |
|---|---:|---:|---:|
| Input-only v3 | 7/15 | 47.9% | 60.0% |
| Emission-boosted safe-route | 5/15 | 65.5% | 66.7% |

The original model passed **13/15**. The emission boost introduced spurious `int(next` emissions and was rejected. **The final patch was not mini-tested**, because both permitted minis had been used.

### What did not work

- Small prefix blends gave little improvement; keyword-dominant blends often caused large errors.
- Stronger emission biases and output-row contrasts increased recall but harmed free-running generation.
- MLP-key orthogonalization and query-nullspace input constructions did not outperform the final continuation-oriented choice.
- A 753,697-coordinate S2 routing experiment greatly improved construction examples, but its `range` improvement did not generalize well to separate SELECT examples. Moreover, the checker raised an exception for layer-body edits—even a one-coordinate layer diagnostic—before producing metrics. I did **not** ship that unvalidated body patch.

### Expectation on unseen data

I expect **partial, not exact, sequence-reading repair**, particularly for `range`, and continued emission through the unchanged output rows. Separate SELECT examples reduced `range` first-token KL from **0.700 to 0.313** and `print` from **1.074 to 0.439**.

Missing per-layer sequence history remains unresolved. The final DEV-EDIT recall clears the required recall threshold, but **final generation quality and the unseen use-rate threshold remain unverified**.
