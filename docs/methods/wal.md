# Write-ahead log

`include/vs/wal.hpp`, `vsearch walbench`. Every insert and delete is appended as
`[magic][op][length][payload][CRC-32]` before it is applied. Recovery loads the last saved index and
replays the log with `replay_wal`. Replay stops at the first incomplete or corrupt record, which is
what a crash in the middle of a write leaves behind.

Durability modes:

- `none`: only `write()`. Survives a process crash.
- `fsync`: survives an OS crash. On macOS it does not flush the drive's cache.
- `fullfsync`: `F_FULLFSYNC`. Survives a power loss.

A group size of G syncs once every G records (group commit).

Results are for 1,000 single-vector inserts (128-d, 548-byte records) on the internal SSD.

| Mode | Group | Inserts/s | p50 | p99 |
|---|---|---|---|---|
| none | – | 396,000 | 2 µs | 5 µs |
| fsync | 1 | 48,000 | 19 µs | 34 µs |
| fsync | 100 | 345,000 | 2 µs | 13 µs |
| fullfsync | 1 | 251 | 4.0 ms | 6.0 ms |
| fullfsync | 10 | 2,300 | 17 µs | 4.7 ms |
| fullfsync | 100 | 18,600 | 11 µs | 2.0 ms |

## Guidance

- If writes must survive a power loss on macOS, `fsync` is not enough. Use `F_FULLFSYNC`, which
  costs about 4 ms per flush on this machine.
- Group commit amortizes that cost: 100 writes per flush is 74 times faster. Acknowledge each write
  only after its group has been flushed.
- The tests truncate the log at many points and corrupt a byte. Replay always applies exactly the
  intact prefix and reports the torn tail.

Details are in [Phase 6](../phase6.md). The data is in `results/n10000-qall/phase6-wal.csv`.
