# 公开的半成品稿件

## A sharp higher-moment extension of the MFPT log-response bound

| PDF | OpenTimestamps evidence |
| --- | --- |
| [Ruicheng Bao byline edition](papers/high-order-fpt-response/01-higher-moment-fpt-bound-ruicheng-bao.pdf) | [Receipt for this edition](papers/high-order-fpt-response/01-higher-moment-fpt-bound-ruicheng-bao.pdf.ots) · Bitcoin confirmation pending |
| [Original watermarked snapshot (OpenAI byline)](papers/high-order-fpt-response/02-higher-moment-fpt-bound-archived.pdf) | [Bitcoin-anchored proof](papers/high-order-fpt-response/02-higher-moment-fpt-bound-archived.pdf.ots) · [Initial receipt](timestamps/initial/high-order-fpt-response/02-higher-moment-fpt-bound-archived.pdf.ots) |

Both five-page editions were posted here on December 4, 2026. The only visible difference is the first-page byline. The original snapshot is anchored in [Bitcoin block 976993](https://blockstream.info/block/0000000000000000000115eb8f6d8a27f6f4e1431be1a934d4d427316bc6f3b9) dated November 22, 2026 at 04:40:45 UTC.

## Typicality transitions in open quantum relaxation

The archived manuscript asks when random initial states reproducibly excite a relaxation mode. Page 4, **“Operational meaning and outlook,”** proposes estimating the observable-weighted mode amplification from fluctuations in late-time measurements and scanning the ancilla dimension to locate the typicality transition. [Read the manuscript, p. 4](papers/main.pdf#page=4).

| Document | OpenTimestamps evidence |
| --- | --- |
| [Preparation-Tuned Typicality Transitions in Open Quantum Relaxation](papers/main.pdf) | [Bitcoin-anchored proof](papers/main.pdf.ots) · [Initial receipt](timestamps/initial/main.pdf.ots) |
| [Supplemental Material](papers/supplemental.pdf) | SHA-256 in the November 22 snapshot. No separate historical OTS receipt. |
| [Locality and Detailed Balance Do Not Forbid Initial-State Typicality Transitions](papers/locality-counterexample.pdf) | [Bitcoin-anchored proof](papers/locality-counterexample.pdf.ots) · [Initial receipt](timestamps/initial/locality-counterexample.pdf.ots) |

### Dates and verification

Ruicheng Bao archived the manuscripts on **November 22, 2026**. Both Bitcoin proofs commit to the exact PDF files linked above, including the outlook in the main manuscript. Bitcoin block **976993** carries the timestamp **2026-11-22 04:40:45 UTC** (13:40:45 in Tokyo). This GitHub repository was made public on **December 1, 2026**. [Bitcoin block](https://blockstream.info/block/0000000000000000000115eb8f6d8a27f6f4e1431be1a934d4d427316bc6f3b9) · [Block header and file hashes](timestamps/record.json).

From the repository root, check the published files against the [checksum list](SHA256SUMS).

```sh
shasum -a 256 -c SHA256SUMS
```

With the [OpenTimestamps client](https://github.com/opentimestamps/opentimestamps-client) and a synced Bitcoin Core node, verify the two proofs. Each command reads the PDF beside its proof.

```sh
ots verify papers/main.pdf.ots
ots verify papers/locality-counterexample.pdf.ots
```
