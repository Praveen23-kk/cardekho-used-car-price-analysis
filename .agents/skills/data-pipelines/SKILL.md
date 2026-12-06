---
name: data-pipelines
description: 'Design data and ML pipelines: storage choice, file formats and schema evolution, batch and stream processing, joins, reproducibility, serving and monitoring. Use when data is large, recurring, or going to production.'
---

# Data pipelines

Goal: data flows that are reliable, scalable and maintainable, sized for the load you actually have.

## Three goals

- **Reliability:** works correctly despite hardware faults, software bugs and human mistakes. Human error is the common one: make rollback fast, test in a safe copy, monitor.
- **Scalability:** describe load in numbers (rows per day, requests per second, read/write ratio, size of the largest key) and performance in numbers before choosing an architecture.
- **Maintainability:** easy to operate, simple to understand, easy to change.

Do not build for scale you do not have. One machine with a columnar file and a fast dataframe library handles more than most people expect. Distribute when the numbers demand it.

## Measure with percentiles

Report p50, p95 and p99, not the mean. The slowest requests are what users notice, and one slow backend call makes the whole request slow.

## Storage

| Workload | Pattern | Fit |
|---|---|---|
| Serving and transactions | Look up a few rows by key, many small reads and writes | Row-oriented indexed store |
| Analytics and training data | Scan millions of rows over a few columns | Column-oriented, compressed files or a warehouse |

- Do not run analytics on the production database. Extract into a separate store.
- Column storage reads only the needed columns and compresses well; sort order affects both speed and compression.
- Precomputed aggregates speed up fixed queries at the cost of flexibility.

## Formats and schema evolution

- Text formats (CSV, JSON) are vague about types: numbers, dates and missing values need care.
- Prefer formats that carry a schema. They are compact, typed, and define how old and new versions read each other.
- **Backward compatible:** new code reads old data. **Forward compatible:** old code reads new data. During a gradual rollout both are needed.
- Safe changes: add optional fields with defaults. Risky: rename, change type, remove a required field.
- Write the schema of every training table down and validate incoming data against it.

## Batch processing

- Inputs are immutable. Outputs are derived and can be deleted and rebuilt. This makes reruns safe and bugs recoverable.
- Compose small steps with clear inputs and outputs. Each step can be tested and rerun alone.
- Joins at scale:
  - **Sort-merge:** both sides large; bring matching keys together by sorting.
  - **Broadcast hash:** one side small enough to load into memory everywhere.
  - **Partitioned hash:** both sides already partitioned the same way.
- **Skew:** a few very frequent keys overload one worker. Detect them and handle them separately.
- Deterministic steps make recovery cheap: recompute only what was lost.

## Stream processing

- A stream is an unbounded sequence of events. Log-based brokers keep an ordered, replayable history per partition; consumers track their position.
- Derived stores (feature tables, search indexes, caches) can be rebuilt by replaying the log from the start.
- Change data capture turns database writes into a stream so other systems stay in sync.
- **Time.** Window by when the event happened, not when it was processed. Otherwise a delay or a backlog replay looks like a spike or a drop. Decide how to treat late events.
- **Joins:** stream with stream (within a window), stream with table (enrichment), table with table (maintained view).
- **Exactly-once effects** come from idempotent writes plus checkpoints, not from assuming each message arrives once.

## Distribution basics

- **Replication** keeps copies for availability and read scale. Copies can lag; a reader may see stale data.
- **Partitioning** spreads data across machines. Partition by hash of key for even load, by key range for range scans. Watch for hot keys.
- Networks and clocks are unreliable. Design for timeouts, retries and duplicates.

## For machine learning specifically

- **Features and models are derived data.** Version the input snapshot, code and settings so any result can be regenerated.
- **One definition of each feature** used for both training and serving. Two implementations drift apart.
- **Point-in-time correctness:** a training row may use only what was known at its prediction moment.
- **Batch or online learning:** retrain on a schedule when the world changes slowly; update incrementally when it changes fast or data cannot fit in memory. With online updates, guard against bad data and keep a rollback.
- **Serving:** batch scoring when predictions can wait; a prediction service when they cannot. Set a latency target in percentiles.
- **Monitoring:** input distributions, missing rates, prediction distribution, and live performance when labels arrive. Models decay as the world changes; alert on drops, keep previous versions ready to restore.
- **Automate** fetch, validate, train, evaluate, deploy. Manual steps get skipped.

## Output: pipeline design

```
Load:                 (volume, rate, growth, latency need)
Sources and formats:
Storage choice:       (and why)
Steps:                (name: input -> output, batch/stream, rerunnable?)
Schema and validation:
Failure handling:     (retries, idempotence, replay)
Reproducibility:      (what is versioned)
Monitoring and alerts:
Trade-offs accepted:
```
