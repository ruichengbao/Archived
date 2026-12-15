# 公开的半成品稿件

## Fourier Thermodynamic Uncertainty Relations

Ruicheng Bao · [Working manuscript v2.2 (PDF)](papers/fourier-tur/fourier-thermodynamic-uncertainty-relations-v2.2.pdf) · December 15, 2026 · [Guide to Figs. 1–3](papers/fourier-tur/README.md) · [OpenTimestamps receipt](papers/fourier-tur/fourier-thermodynamic-uncertainty-relations-v2.2.pdf.ots)

Can a current reveal dissipation even when its distribution is symmetric? The first Fourier thermodynamic uncertainty relation (TUR) uses the sine and cosine averages that make up the Fourier transform of the current distribution at one observation time. The second also uses how these averages change with the observation time. At low Fourier frequency, their sine branches recover the conventional steady-state TUR and the TUR for time-dependent driving, respectively.

The results reveal a hierarchy of three ways a current can hide dissipation in Markov jump processes.

1. **Zero mean.** Even at zero mean, any asymmetry under current reversal gives a nonzero sine average at some frequency.
2. **Symmetric distribution.** A negative cosine average can reveal dissipation even when the entire observed position record is statistically reversible.
3. **Separate equilibrium fits.** At lower spatial resolution, an equilibrium model can reproduce the distribution at either of two observation times. No single equilibrium model fits both. Comparing the two distributions gives a positive lower bound on dissipation.

A revised version of this manuscript will be posted on arXiv soon. A companion paper in preparation treats more general settings, including Langevin dynamics.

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
