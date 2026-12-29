# G64 v1 versus v2

**Keep v1 as the general default for now.** On the expanded single-request mix, v2 gained 1.1% on each RTX backend and lost 1.4% on Arc. On the original eleven prompts it gained 0.6% on CUDA and lost 0.7% on RTX Vulkan and 3.0% on Arc. The ranking depends on the workload. The largest consistent v2 loss was the short factual answer, down 11.0–18.5%. The discount calculation also lost 2.8–6.2%. The Python prompt improved 3.8–7.2% and the long story improved 4.4–7.7%. These are individual prompts. They do not establish a general advantage for one language or task category.

Long-prompt prefill was much closer. For 2,263 input tokens, the time to first token on CUDA was about 1.23 seconds for either assistant. On Arc both averaged 3.36 seconds, and on RTX Vulkan v1 averaged 1.20 seconds against 1.22 seconds for v2.

For batches, compare elapsed time for all requests to finish. At eight requests, end-to-end throughput differed by less than 1% between assistants on each backend. CUDA without a drafter was fastest in that case. Both Vulkan devices favored drafting. The target-only measurement is a single pass.

The CUDA eight-request generation rates look much farther apart because the first v2 token arrived while other requests were still prefilling. V1 first tokens arrived around 0.5 seconds into each burst. V2 started at 0.19 and 0.11 seconds. The generation timer therefore included more prefill for v2. Total burst time stayed near 2.4 seconds for both.

All 480 drafted outputs matched their device’s target-only single-request reference through the measured token budget. One four-request **target-only** Arc story differed at output index 55. It selected ID 12139 instead of 16791, the same change seen on RTX Vulkan with v2 in commit `5d7de54`. This shows that the divergence can happen without a drafter. We did not isolate its numerical cause.

[Method and reproduction](method.md) · [Throughput and timing](performance.csv) · [Per-position comparison](prediction.csv)

## Single requests

Generation in tokens/sec after the first token. Each cell shows **v1 / v2**. Pooled rates divide all subsequent tokens by total decode time. The original eleven tasks also appear in the main benchmark suite. The expanded mix adds five tasks.

| Task | RTX CUDA | RTX Vulkan | Arc Vulkan |
|---|---:|---:|---:|
| JSON | 338.2 / 339.2 | 403.9 / 406.2 | 219.6 / 218.3 |
| Copy | 426.6 / 427.2 | 486.5 / 487.6 | 255.0 / 253.2 |
| Python | 176.2 / 186.3 | 169.2 / 181.4 | 97.5 / 101.3 |
| Translation | 270.8 / 244.9 | 225.1 / 223.8 | 128.4 / 129.2 |
| SQL | 187.0 / 194.6 | 177.2 / 173.2 | 99.6 / 97.8 |
| Math | 224.7 / 210.7 | 200.7 / 195.0 | 114.1 / 108.8 |
| Fact | 211.8 / 188.4 | 195.2 / 165.5 | 110.9 / 90.4 |
| Explanation | 127.3 / 128.1 | 111.2 / 111.4 | 64.1 / 61.8 |
| Description | 120.5 / 118.5 | 100.2 / 97.2 | 57.8 / 54.3 |
| Story | 107.2 / 112.9 | 93.6 / 95.5 | 54.2 / 53.7 |
| Extraction | 333.3 / 352.2 | 380.0 / 385.6 | 201.2 / 203.3 |
| CSharp | 135.8 / 132.0 | 120.0 / 119.4 | 70.6 / 66.8 |
| Hungarian | 152.4 / 154.8 | 125.7 / 130.2 | 72.2 / 74.6 |
| Table | 233.3 / 242.4 | 227.3 / 237.6 | 122.2 / 124.2 |
| Reasoning | 250.1 / 260.2 | 234.7 / 250.4 | 127.7 / 130.6 |
| Long | 115.2 / 120.3 | 100.5 / 108.2 | 54.4 / 56.8 |
| Original eleven | 183.9 / 185.0 | 168.3 / 167.1 | 95.7 / 92.8 |
| **All sixteen** | 175.6 / 177.6 | 158.7 / 160.5 | 89.7 / 88.4 |

## Parallel requests

Aggregate output in tokens/sec. End-to-end rates cover the entire burst. The generation timer starts at the earliest first token, so it can include prefill for the other requests. Use the end-to-end columns to compare how quickly complete batches finished.

| Device | Requests | Target end-to-end | End-to-end v1 / v2 | Generation v1 / v2 |
|---|---:|---:|---:|---:|
| RTX CUDA | 2 | 133.0 | 185.1 / 183.8 | 218.9 / 215.3 |
| RTX CUDA | 4 | 232.7 | 263.1 / 257.4 | 329.0 / 287.1 |
| RTX CUDA | 8 | 375.3 | 323.7 / 321.7 | 407.8 / 339.5 |
| RTX Vulkan | 2 | 102.5 | 188.9 / 187.8 | 228.6 / 229.9 |
| RTX Vulkan | 4 | 186.0 | 277.4 / 280.8 | 352.4 / 379.9 |
| RTX Vulkan | 8 | 309.9 | 352.2 / 353.4 | 431.2 / 444.9 |
| Arc Vulkan | 2 | 59.3 | 95.5 / 91.6 | 125.5 / 119.5 |
| Arc Vulkan | 4 | 102.2 | 132.1 / 129.1 | 191.2 / 179.9 |
| Arc Vulkan | 8 | 159.9 | 165.8 / 164.2 | 215.4 / 255.9 |

## Same-position prediction quality

Each test gives both drafters the same target prefix at every eligible position. Mean match counts consecutive correct proposals. A win means that version matched more tokens than the other one. Round counts estimate the number of verification steps needed to traverse the reference at a fixed width.

| Device | Width | Positions | Mean match v1 / v2 | V1 wins | Ties | V2 wins | Estimated rounds v1 / v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX CUDA | 3 | 1814 | 1.955 / 1.967 | 53 | 1699 | 62 | 688 / 683 |
| RTX CUDA | 6 | 1766 | 3.213 / 3.229 | 87 | 1597 | 82 | 553 / 555 |
| RTX CUDA | 15 | 1622 | 5.356 / 5.411 | 81 | 1437 | 104 | 484 / 477 |
| RTX Vulkan | 3 | 1814 | 1.960 / 1.961 | 54 | 1707 | 53 | 688 / 687 |
| RTX Vulkan | 7 | 1750 | 3.543 / 3.549 | 85 | 1585 | 80 | 542 / 543 |
| RTX Vulkan | 15 | 1622 | 5.362 / 5.399 | 75 | 1450 | 97 | 484 / 479 |
| Arc Vulkan | 3 | 1814 | 1.958 / 1.961 | 52 | 1709 | 53 | 689 / 687 |
| Arc Vulkan | 7 | 1750 | 3.545 / 3.549 | 87 | 1582 | 81 | 541 / 543 |
| Arc Vulkan | 15 | 1622 | 5.361 / 5.396 | 75 | 1451 | 96 | 484 / 479 |

V2 matched slightly more proposals on average at every tested width. At the starting widths of six on CUDA and seven on Vulkan, about 90% of positions tied. V2 needed one or two extra rounds in the fixed-width replay. At width 15, v2 saved seven rounds on CUDA and five on each Vulkan device. Where a miss occurs determines which position the drafter sees next. A higher mean match length alone does not guarantee faster generation.
