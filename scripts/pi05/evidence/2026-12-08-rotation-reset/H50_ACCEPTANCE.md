# Rotation H50 model acceptance

Independent runtime review passed for all 36 cells / 1,800 episodes and 1,944
artifact hashes. The accepted routes retain 35 successful cells and use only
206477_454 as the selected replacement. All original failed attempts remain.

All 150 seeds have exactly paired initial states across the 12 H50 conditions
and the nine H30 conditions. The reviewer independently recomputed all 12 rows,
including per-seed statistics, Wilson intervals and successful completion time
at 25 Hz. `rotation-h50-summary.json` preserves those rows; total success count
is 968 / 1,800 across the configured conditions.

`rotation-h50-review.json` is the exact independently written review, SHA-256
`e02a07326d1777410c33bc8654dd794e2f0919413f2c6f7da27d94e5c0667188`.
The summary subset SHA-256 is
`dce48fb943b1b22602a454b5e5b3d5e3bb379a7b3479ea683a34c163487687a6`.

Cell 454 uses the disclosed startup-replacement-v2 supplement: three raw
submissions, at most two effective evaluation attempts. This is an explicit
exception to the original two-submission budget, with its profile, review and
actual receipt preserved in the sibling startup-replacement evidence archive.
The original twelve memory-guard failures and separate native-stall partial
outputs were verified unchanged. Neither indicates a legitimate episode timeout.

At this stage strict acceptance covers 12 models / 17,550 episodes. The three
whack-a-mole models remain in progress; this is not final 15-model acceptance.
