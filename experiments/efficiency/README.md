# Query efficiency

The implementation is shared with the scalability replay in [the serving engine](../../coral/serving/serving_engine.py).

    python run.py --profile efficiency --help

The profile uses 12 requests per vehicle, 1,488 requests and 2,997 task queries in the reported replay. Table 5 uses a batch size of 32 without caching and 16 or 32 with cached inputs. Profile options select the reported settings. Execution times exclude cache construction. The streaming latency comparison uses 80 arrivals/s, a maximum batch size of 32 and a 200 ms timeout.

Use the separate scalability profile for the burst and sustained workloads of §4.6. It uses a batch limit of 64 and a 50 ms timeout for the sustained replay.
