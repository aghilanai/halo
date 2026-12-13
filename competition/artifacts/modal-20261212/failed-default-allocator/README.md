# Incomplete default-allocator comparison

This attempt used the unchanged stock GPT-OSS EP1 row on eight B200 GPUs. It was stopped after all three baseline launches at 2048×32 fit while all three candidate launches ran out of memory in the stock loss calculation. It produced no qualifying complete-matrix result block.

The archives preserve capacity probes, warmups, measured launches, errors, and the partially running launch stopped with the allocation. `index.json` binds every archive and extracted file by SHA256 and marks the attempt failed/incomplete. The point audit JSON files apply the unchanged stock judge to completed points; they are not a replacement for a full report.

This evidence remains separate from any later comparison under a different allocator setting. No timings or failure outcomes were rewritten.
