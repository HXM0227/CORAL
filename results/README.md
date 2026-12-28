# Aggregate evidence

Run `python tests/test_results.py` from the repository root. These checks compare the archived summaries and recompute selected ratios. The CSVs are derived from completed runs. No individual vehicle records are needed to inspect them.

| Files | Interpretation |
|---|---|
| `paired.csv` | Paired comparisons of CORAL against RF on A, MLP on B and Transformer on C with 20,000 resamples. A and B use nMAE and C uses NDCG. |
| `seeds.csv` | CORAL validation scores for seeds 17, 29 and 43, their mean and standard deviation. |
| `task_d.csv`, `task_e.csv` | Probe ranking and net energy prediction. The reported CORAL readouts are the linear head on D and the probe on E. |
| `outages.csv`, `stability.csv` | Recovery, downsampling and consistency across windows. The robustness sample uses up to 48 windows per vehicle, or 256 for dual-motor vehicles. |
| `reindexing.csv`, `configuration.csv` | Full permutation run and Task B by component configuration. Vehicles with changes can also be in the seen or unseen groups. |
| `coldstart.csv`, `paired_coldstart.csv` | Full cold-start run. The curve uses each method's eligible vehicles. The paired comparison intersects CORAL and RF at 168 hours, yielding 121 vehicles on A and 123 on B. |
| `consistency.csv` | Output agreement between execution plans, including task-specific differences and exact top-k matches. |
| `latency.csv`, `stream_latency.csv` | Per-request assigned batch execution time by width group and separate end-to-end streaming latency including queueing. Both use milliseconds. |
| `burst.csv`, `streaming.csv` | Burst completion time over three runs and sustained replay with a batch limit of 64. Vehicles served per interval equal completed requests divided by full replay duration, multiplied by ten seconds. |

The sustained replay at 1,800 simulated vehicles completed 1,800 requests and 3,583 task queries in about 13.079 seconds. This gives an average of 1,376 vehicles and 2,740 task queries per ten seconds.
