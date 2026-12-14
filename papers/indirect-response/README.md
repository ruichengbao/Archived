# Indirect Response without Correlation

Ruicheng Bao · First posted here on **December 8, 2026**.

A perturbation of one subsystem can change the steady state of another even when the two are statistically independent in a snapshot. For the diffusions studied here, a response must show up in a time-lagged correlation. In a nine-state jump process, the target responds even though the source and target are independent at every pair of observation times.

| Version | Manuscript | Supplemental Material |
| --- | --- | --- |
| **December 14 revision** | [Main text and End Matter](main.pdf) | [Supplement](supplement.pdf) |
| December 8 working draft | [Main text and End Matter](2026-12-08/main.pdf) | [Supplement](2026-12-08/supplement.pdf) |
| November 22 archive | [Watermarked manuscript](archived-main.pdf) | [Archived supplement](archived-supplement.pdf) |

The [December 14 revision, p. 5](main.pdf#page=5), establishes that the response bound is optimal at every fixed value of the snapshot mutual information, entropy production rate and target correlation time. [Section S7](supplement.pdf#page=6) gives the construction and a sharper bound when the initial slope of the field autocovariance is known. [Section S8](supplement.pdf#page=7) compares the nine-state process with its time reverse. They agree on every pair of single-subsystem observations and on dissipation, yet only one responds. The same example illustrates a dissipation bound with a term linear in the response magnitude.

The November archive contains the original response bound and the nine-state construction. See [pp. 3–4](archived-main.pdf#page=3) for the linear example, feedback, suppression by correlations and the dissipation bound, [p. 8](archived-main.pdf#page=8) for the contrast between diffusions and jumps, and [Sec. S4](archived-supplement.pdf#page=4) for the construction. The [December 8 draft](2026-12-08/main.pdf#page=5) highlights this contrast in the Discussion.

The [OpenTimestamps proof](archived-main.pdf.ots) links the exact watermarked manuscript to [Bitcoin block 976979](https://blockstream.info/block/00000000000000000000ac83ca18e24308cff44eb4e3b12d38330510ff094610), dated **November 22, 2026 at 02:56:26 UTC**. The archived supplement has a recorded SHA-256 digest and no separate timestamp proof. [Initial receipt](../../timestamps/initial/indirect-response/archived-main.pdf.ots) · [Block header and hashes](../../timestamps/indirect-response/record.json) · [Checksums](SHA256SUMS).

To verify the archived manuscript from the repository root, run `ots verify papers/indirect-response/archived-main.pdf.ots` with the [OpenTimestamps client](https://github.com/opentimestamps/opentimestamps-client) and a synced Bitcoin Core node.

To check all files in this release, run `shasum -a 256 -c papers/indirect-response/SHA256SUMS` from the repository root.
