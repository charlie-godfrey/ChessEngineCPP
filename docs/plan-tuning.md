# The big tuning run

Written 22 December 2026. For the search settings, once the 1536/12 network is trained.

**In short:** tune 44 settings in one run of 30,000 game pairs at 40,000 nodes a move
(about 30 hours), then measure every feature on against off in a second run (about 10
hours), remove what does not help, and confirm with matches.

## What the plan is based on

- **The last run found nothing.** 15 settings, 11,700 pairs at 20,000 nodes, rate 0.35:
  +2.4 Elo [-4.6, 9.5]. Those settings had been tuned before, so little was left to find.
  Most of today's have never been tuned here.
- **One run for everything beats several small ones.** In a simulation of the tuner with
  made-up settings whose best values are known (`build/tuning7/spsa_sim.cpp`), a run of a
  given length recovers about the same share of the available Elo with 50 settings as with
  15, so splitting them up only multiplies the time.
- **30,000 pairs is the sensible length.** Share of the available Elo recovered with 50
  settings that start about 2 steps from their best, at rate 0.35: 59% after 12,000
  pairs, 66% after 30,000 and 72% after 60,000. Rates from 0.2 to 0.35 do best; 1.4 is
  so noisy that it can lose Elo.
- The simulation is kinder than reality: its settings do not affect each other. Use it to
  choose between runs, not to predict the gain.
- **Speed** (8 threads, 20,000 nodes): 2,560 pairs an hour with the current network and
  2,020 at 1536/12. Time grows in proportion to the nodes.

## "Tune it, then remove what tunes to off" does not work

A full run moves a setting about 5 steps if every step is worth 1 Elo, and less if it is
worth less. So:

- **Out of reach:** `q_futility_margin` (76 steps from off), `hindsight_margin` (72),
  `se_double_margin` (60), `se_triple_margin` (44), `fifty_scale` (36),
  `nmp_verify_depth` (25). These would never reach off, however useless they were.
- **Yes-or-no settings** (`tt_eval`, `history_threats` and others): the tuner nudges
  numbers, and there is nothing between 0 and 1 to nudge towards.
- **The rest** are 1 to 8 steps from off and could end up there by chance.

Tuning therefore only finds values. A separate run, step 3 below, decides what stays.

## Steps

### 0. Before the network is ready

1. **Tuner: exact saving. Done.** `spsa` saves its full state every minute and when it is
   stopped, and the same command continues. An interrupted run ends exactly like an
   uninterrupted one (checked with one thread, where that can be compared).
2. **Tuner: on/off mode. Done**: `spsa --screen`. With two features made harmful on
   purpose, it found both among 34, and agreed with testing just those two.
3. **Two starting values corrected. Done.** Real history scores are far smaller than the
   limit these were set by: in a depth 14 bench, 98% of the scores of late quiet moves are
   between -4,700 and 9,600, and half are between -1,600 and 0. So neither did anything in
   the +28.9 and +20.6 matches.
   - `lmp_history` 5 → **40**, range 0–400, step 16. It now changes about 0.3% of the
     decisions about late quiet moves; before, none.
   - `hist_prune_margin` 3000 → **1000**, step 100. It now prunes a further 0.2%; before,
     almost none.

   No match for this: the old values were as good as off, so the rehearsal measures both
   corrections directly.
4. **Rehearse** the on/off mode for one night with the current network:
   `build/tuning7/rehearse.sh`. It pauses while Cute Chess plays, and continues when
   started again.

   **Result, 22 December 2026:** stopped by choice after 13,394 of 20,000 pairs. Figures at
   13,000 pairs, 20,000 nodes, Elo from having the feature on, ±2.9:
   - Harmful: `q_evasion_limit` −10.3, `tt_eval` −6.3. Suspects: `lmr_ttpv` −4.1, `q_futility` −4.1.
   - Helpful: `double_extensions` +8.2, `rfp_blend` +7.3, `history_threats` +6.8,
     `hindsight_extension` +4.9, `lmr_cutoffs` +4.9, `negative_extensions` +3.5,
     `material_scale` +3.2, `q_evasion_history` +3.1.
   - The other 20 are within the margin, among them `lmp_history` 0.0 and `history_pruning` +0.2.
   - Nothing is removed on this run alone: check the harmful ones again on the new network.

### 1. When the network arrives

1. Build at 1536/12, run all the tests, and check speed and active inputs.
2. **Match against the current network with today's settings.** Tuning starts only from a
   network that is at least as strong.
3. **Compare the size of the two networks' evaluations** on the same positions. Margins are
   in centipawns, so if the new scale differs by more than about 5%, scale them first
   instead of making the tuner find it.

   **Early check, 23 December 2026:** the unfinished network (superbatch 280 of 500), engine at
   commit 33dc6b8, 8s+0.08, both matches stopped by hand:
   - All 12 suites pass; NPS 11% below the current network.
   - Scores are about 30-45% larger than the current network's below 4 pawns.
   - Scores unchanged: 26.7 Elo [2.5, 51.2] over 300 games.
   - Scores divided by 1.4: -1.7 Elo [-32.1, 28.6] over 200 games, so no sign that scaling helps.
   - Repeat the scale check on the finished network, and test any scaling before using it.

### 2. Tune the values: about 30 hours

- **48 settings**, everything tunable except the 15 below (44 and 12 before the third
  group of features was added). 30,000 pairs, 40,000 nodes,
  8 threads, rate 0.35, `8moves_v3` openings, average of the last quarter.
- **Why 40,000 nodes:** twice the last run, for depths nearer to real games. 60,000 would
  take about 45 hours and 20,000 about 15.
- **Left at their present values:** the yes-or-no settings `hindsight_extension`,
  `tt_eval`, `nmp_tt_guard`, `history_threats`, `q_evasion_history`; the small counts
  `se_max_double`, `se_negative`, `se_cut_negative`, `hist_prune_depth`, `q_move_limit`,
  `q_evasion_limit`, `alpha_raise_reduction`, `asp_max_reduction`; the yes-or-no
  `improving_past_check`; and `nmp_verify_depth`, which is hardly reached at this node count.
- **Check halfway:** a setting pressed against its limit needs a wider range.

Then a match, tuned against untuned: 8s+0.08, SPRT [0, 5].

### 3. Find what to remove: about 10 hours

- In every pair, one side gets each feature at random, on or off, and the other side gets
  the opposite. Every game then tells us something about every feature at once.
- 20,000 pairs at 20,000 nodes measure each of about 30 features to **±2.3 Elo** (95%).
  Testing them one by one that accurately would take about 30 times as long.
- The features and their "off" values are listed in `tools/spsa.cpp`. Two will measure as
  about zero whatever they are worth: `nmp_verification`, which needs depth 14, and
  `nmp_tt_guard`, which can only act when `tt_eval` is off, because `tt_eval` already
  covers it. The guard can probably just be removed.
- **Removal candidates** are features measured at or below zero. With 30 features, one or
  so will look bad by chance, so nothing goes on this run alone.
- **Blind spot:** at fixed nodes, a feature that slows the engine down looks better than it
  is. Check the speed of the ones near zero.

### 4. Confirm

1. All candidates removed against all kept: 8s+0.08, SPRT [-5, 0]. If it fails, put back
   the most doubtful half and test again.
2. The final version against the untuned one at **30s+0.3**, overnight, since settings
   tuned in short games can fail in long ones.
3. Remove the losing code, check that the bench is unchanged by the removal, and measure
   the rating again.

## Time

| Step | Computer time |
|---|---|
| Rehearsal, current network | 1 night |
| Network match and scale check | a few hours |
| Tuning | about 30 hours: 3–4 nights |
| On/off run | about 10 hours: 1 night |
| Confirmation matches | 2–3 nights |

About 7 to 9 nights in all, or roughly 4 days if the computer is left to it. The engine
cannot be used for reliable Cute Chess games while a run is going, unless the run pauses.

**Expected gain:** the plan's +15 to +40 Elo still stands as a guess. The last run is the
reason to expect the lower half.

## The run on the finished 1536 network (24 December 2026)

**Score sizes** on 40,000 positions of the network's own training data: 39% larger than the
1024 network's where the search score is 25 to 150 centipawns, and 23 to 33% smaller above 300.

**Checks before tuning**, on the clock at 4s+0.04 against today's settings, SPRT [0, 10]. All
failed, so nothing was changed and no further feature was removed. A test that stops as a fail
overstates the loss.

| Change | Elo |
|---|---|
| `q_evasion_limit` and `tt_eval` off | -9.8 [-23.5, 3.8], 566 games |
| `lmr_ttpv` and `q_futility` off | -7.0 [-19.3, 5.3], 796 games |
| 16 centipawn margins set for scores 1.35 times as large | -8.2 [-21.4, 4.9], 676 games |

So the harm the rehearsal found in those four (1024 network, 20,000 nodes) does not show here.
They were switched off in pairs, so one of a pair could still be harmful: the on/off run, step 3,
is to look at each one again, at 40,000 nodes.

`q_evasion_limit` was removed on 25 December 2026 (`plan-3750.md`, section 13).

**Tuning**: 45 settings, 30,000 pairs at 40,000 nodes, rate 0.35, started 24 December 15:33
(`build/tune1536/tune.sh`; the same command continues it). Left out: the yes-or-no settings and
small counts in `except.txt`. The upper limits of `rfp_margin`, `razor_margin` and
`delta_margin` were raised first, to 320, 900 and 900.

Shortened to 15,000 pairs at pair 5,640 (24 December, 23:09), to finish overnight. From there on
a game also counts as a draw once the score has been within 10 centipawns of level for 10 plies
in a row, after the first 50; in 14 sample games that saved about a fifth of the moves and
changed no result. The engine that tunes has the lone-king endings fix since then too. The long
run's state, tuner and script are in `build/tune1536/long_run_backup`.

**Extrapolating the values does not work.** On the snapshots up to pair 5,250, a setting's last
move over 750 pairs said nothing about its next (correlation 0.00), and a fitted exponential
approach predicted later values no better than leaving them where they were.

**Finished** 25 December 2026, 11:49, at 15,000 pairs. No setting ended on a limit. `optimism` ended
near 0 (4), so it does little. The largest moves: `rfp_margin` 140 to 90,
`futility_margin_per_depth` 118 to 53, `lmr_tt_capture` 512 to 141, `fifty_scale` 200 to 359,
`history_bonus` 87 to 157. Values: `build/tune1536/tuned.json`. Against the old values on the clock,
8s+0.08, SPRT [0, 5] (`build/tuned/match.sh`): **passed, +29.7 [16.4, 43.2] after 644 games**, which
overstates it a little as the match stopped early. Built in: `src/params.h`.

**The lone-king endings fix on the clock** (`build/tuned/endings`), won for Aurora, against Stockfish 12:

| Endings | Clock | Without the fix | With it |
|---|---|---|---|
| 56 trivially won | 1s+0.02 | 54 won, 2 drawn | 56 won |
| 56 trivially won | 4s+0.04 | 56 won | 56 won |
| 51 from games, three times | 1.5s to 2s +0.03 | 152 of 153 won | 151 of 153 won |

It helps when time is very short and harms nothing: it stays in. An ordinary match cannot test it,
as games are scored as wins before they get that far.

**The on/off run**, step 3, on the tuned engine: `build/screen/screen.sh`, 12,000 pairs at 40,000 nodes.
