# duet-calib

Calibration and sync engine for Duet stereo headsets. It does three jobs.

1. **Calibrate** each headset's two cameras with a printed ChArUco board (lens model for each camera plus where the right camera sits relative to the left).
2. **Check for drift** in about 20 seconds at the start and end of every shift, so a bumped headset gets caught the same day.
3. **Sync two headsets** worn by a pair of workers to within half a frame, using a phone screen both of them look at.

The UX sits on top. Everything here is a Python library plus a CLI that writes JSON reports and exits with 0 on pass and 2 on fail.

## Dashboard (the app)

```bash
pip install -e .
duetcal demo-fleet --inbox duet_data/inbox     # optional: two days of synthetic uploads, ~1 min
duetcal serve --data duet_data                 # open http://127.0.0.1:8765
```

Run it on the dock PC. The dock uploads clips into the inbox folder (`--inbox`, default `<data>/inbox`). The dashboard picks up each finished upload, runs the right job (full calibration, drift check or pair sync) and files the report under `<data>/`. Add `--host 0.0.0.0` to open it to the local network.

| Page | What it answers |
|---|---|
| Fleet | Can each headset record right now? Ready, Check due, Recalibrate, Not calibrated |
| Headset | Which recorded hours are purchasable, the calibration in use against its limits, and drift over time |
| Inbox | What the dock uploaded, what is processing, and what failed and why |
| Pairs | Clock offset and drift between the two headsets of a pair |
| Setup | Measured square size, expected baseline, board PDF, phone sync page, file naming |

**Worker screen.** Open `/kiosk` full screen on a tablet or TV at the dock: one colour and one instruction per headset, with no numbers or jargon. Use `/kiosk?serials=HB-0041,HB-0042&station=Line%202` for one screen per station. Tap *Sound off* once to turn on chimes.

| Worker sees | When |
|---|---|
| Green, **Ready**: go record | last check passed and is recent |
| Blue, **Checking…** | an upload is being processed |
| Amber, **Do the board check again** | the cameras barely saw the board, so nothing was measured |
| Amber, **Do the sync again** / **Do the board check** | sync failed, or a check is due |
| Red, **Don't use**: take a spare, give this one to *supervisor* | the cameras moved, calibration failed, two retries failed, the headset was never calibrated, or one of its report files is unreadable |
| Red, **Upload problem**: dock it again | an upload stopped arriving for over 10 minutes, or could not be processed |

Failures are split by who fixes them. A check that never saw the board is a **retry**: the worker redoes it, and it does not mark any hours as affected, because it measured nothing. A check that measured movement means **swap**: the headset leaves the floor for recalibration. After two retries in a row, the screen tells the worker to get the supervisor. Set the supervisor's name in Setup.

**Upload names.** `<SERIAL>_<calib|check|sync>[_<tag>]_<L|R|SBS>.mp4`, each with a `.ts.csv` sidecar. Example: `HB-0042_check_d2start_L.mp4`. A tag cannot contain underscores. Two headsets whose sync clips share a tag are treated as a pair. If two pairs use the same tag, the dashboard separates them using pairs with a passing sync and the `pairs` setting (`[["HB-0041", "HB-0042"], ...]`), then by recording time; if it still cannot tell, the inbox says which tag is ambiguous. The fix is to give each pair its own tag (`d2start-1`, `d2start-2`) on every clip of that pair. Sync offsets are only compared (for clock drift) between syncs in the same boot of both headsets; after a restart the Pairs page shows no drift until two syncs exist in the new boot.

**Purchasability.** Every passing check or calibration is a point where the headset is known to be good. The time between two consecutive points is a window:

| Window | Meaning | Sell? |
|---|---|---|
| Certified | good at the start, a passing check at the end, same calibration | yes, with the calibration listed |
| Affected | the end check failed, or the window started with a failure | no, the cameras may have moved at any time inside it |
| Unverified | recalibrated before anyone checked the old calibration | review |
| Open | no end check yet | after the end-of-shift check |
| Uncalibrated | no passing calibration yet | no |

*Download certificate* on a headset page gives the buyer-facing JSON: the windows, the hours in each status, and the calibration to use for each certified window. Recordings are matched to windows by wall-clock time, so the sidecar's `wall_clock_at_start_ns` line matters. Without it, the file date is used and the UI flags it.

Code: `fleet.py` (inbox parsing, store, window rules, no OpenCV), `jobs.py` (runs the engine, queue and inbox watcher), `server.py` (standard-library HTTP and JSON API), `web/` (UI, no build step), `demo_fleet.py`.

## Install

```bash
pip install -e .          # gives you the `duetcal` command
python -m pytest -q       # 25 tests (engine ground truth + dashboard), about 1 min
```

## Field routine

| When | What | Time | Command |
|---|---|---|---|
| At the factory, and after any drop or failed check | Full calibration, six guided board poses, then dock | 2 min | `duetcal calibrate` |
| Every shift start and end, per pair | Sync screen 10 s, board in front of each headset 20 s, dock both | 2 min | `duetcal sync` + `duetcal check` |
| End of shift | Clock drift from the start and end syncs | instant | `duetcal drift`  (both syncs must pass and come from the same boot of both headsets; syncs made without `--*-timestamps` are refused) |
| Once per new hardware batch | Confirm L/R cameras fire together | 10 s | `duetcal lr-sync` |

The headsets record to microSD with no live preview, and the charging dock uploads over Ethernet. So every check is record first, dock, then result (about a minute, because the short start clips upload before the long ones).

Running the routine at both ends of the shift means every recording has a measured calibration and a measured clock offset on each side of it. If a buyer complains later, you can show exactly which hours are affected.

## One-time setup

```bash
duetcal board --out duet_board.pdf --page A3   # also writes duet_board.json
duetcal sync-page --out duet_sync.html         # open this on any phone
```

- Print at **100% / Actual size**. The PDF has a 100 mm check line.
- **Measure a square with calipers** and pass it as `--measured-square-mm`. Printers scale by 1 to 3 percent, and a wrong square size silently scales the baseline by the same amount.
- Mount the board **flat** on foam board with a matte finish. A curled or glossy print ruins calibration.
- For a 120 degree lens, hold the board **25 to 55 cm** from the headset. Farther than that, the markers get too small to decode.

## Commands

```bash
# Full calibration from the production headset: two files plus a timestamp sidecar each
duetcal calibrate --board duet_board.json --measured-square-mm 29.9 --serial HB-0042 \
    --left HB-0042_calib_L.mp4 --left-timestamps HB-0042_calib_L.ts.csv \
    --right HB-0042_calib_R.mp4 --right-timestamps HB-0042_calib_R.ts.csv \
    --expected-baseline-mm 60 --out HB-0042.calib.json

# Quick drift check against the saved calibration (same input flags)
duetcal check --calib HB-0042.calib.json --left ... --left-timestamps ... --right ... --right-timestamps ... --out check.json

# Clock offset between the two headsets of a pair (uses each headset's left camera)
duetcal sync --a HB-0041_L.mp4 --a-timestamps HB-0041_L.ts.csv \
             --b HB-0042_L.mp4 --b-timestamps HB-0042_L.ts.csv --out sync_start.json

# Drift across the shift, from a start and an end sync
duetcal drift --start sync_start.json --end sync_end.json \
              --start-time-a-s 0 --end-time-a-s 28800

# Try everything on synthetic data in the production format
duetcal demo --out demo_data
```

Side-by-side videos (`--sbs`) and image folders still work, for the ZED Mini and for testing.

## File format we need from the headset

Left and right are encoded as separate files, so an encoder can drop a frame in one file and not the other. If that happens and frames are paired by number, every pair after the drop is wrong. In the demo, one dropped frame turned a 60 mm baseline into about 400 mm. The engine catches this either way, but it can only **fix** it with timestamps.

One sidecar per video file, named like the video with `.ts.csv`:

```
# wall_clock_at_start_ns=1796500000000000000
frame,t_host_ns
0,1000000000
1,1016666666
...
```

- `t_host_ns` is the exposure time of that frame on the **shared host clock** (the same clock for both cameras).
- The `#` line maps the host clock to wall-clock time at recording start.
- The serial number goes in every filename and in the sidecar name.

With sidecars, frames are paired by time, a dropped frame is skipped and counted, and the left/right skew is measured on every frame (hardware spec is 1 ms or less).

## Hooks for the UI

| Need | Call | Returns |
|---|---|---|
| Corner overlay (on uploaded frames, or live if a preview stream is ever added) | `BoardDetector(spec).detect(frame)` | corner ids, pixels, sharpness (or None) |
| "Move the board here" guidance | `CoverageTracker.add(det)`, `.fraction`, `.hint()` | coverage grid plus a plain-language next move |
| Run the solve | `collect_views(...)` then `calibrate_stereo(...)` | `CalibResult` with `passed` and plain-language `reasons` |
| Shift-start check | `quick_check(calib, views, size)` | dict with `passed`, `action`, `reasons`, drift numbers |
| Pair sync | `read_codes(frames)` then `estimate_offset(...)` | `offset_ms`, `std_err_ms`, `bound_ms`, notes |

The `reasons` strings are written for an ops person, for example "coverage 52% < 60%; move the board into the corners". You can show them directly. Every report also carries a `pairing` block with dropped frames and left/right skew.

## How the sync works

The phone shows a big ArUco marker whose number counts up every 70 ms. Each headset frame reads the number it saw. The moment the number changes is one physical event that both headsets recorded, so lining up those moments gives the offset between the two headset clocks. The phone's own timing errors cancel because both headsets watch the same screen. The 70 ms step is deliberately not a multiple of a 60 fps frame, so the errors average out instead of stacking.

This replaces the start-of-shift clap in the headband spec, since the production headband has no microphone.

## What has been verified (synthetic only)

Tests render a fake 1920x1080 stereo headset (107 and 120 degree HFOV, real lens distortion, 60 mm baseline, 0.3 to 0.5 degree mounting error) and check that the code recovers the known answers.

| Check | Truth | Recovered |
|---|---|---|
| Baseline | 60.00 mm | 60.05 mm |
| Relative rotation | known | within 0.005 degree |
| Drift check, 0.05 degree bump | 0.050 degree | 0.050 degree (pass, correctly) |
| Drift check, 0.15 degree bump | 0.150 degree | 0.152 degree (fail, correctly) |
| Drift check, 2 mm baseline change | 2.0 mm | 1.99 mm (fail, correctly) |
| Headset sync | 2500.0 ms | 2496.5 ms (typical error 1 to 4 ms, worst case half a frame) |
| Printed PDF square | 30.00 mm | 30.06 mm at 150 dpi raster |
| Full 120 degree lens (SC235 FOV) | 60.00 mm | 59.97 mm, rotation within 0.015 degree |
| Two files, one dropped frame, mp4 compression | 60.00 mm | 59.98 mm, drop skipped and reported |
| Same, without timestamp sidecars | 60.00 mm | fails loudly and says frames are mismatched |

## Not done yet (needs real hardware)

- **Validate on a real SC235 headset and the ZED Mini.** Synthetic tests prove the math, not the hardware. Compare the calibrated baseline to a caliper measurement of the lens spacing.
- **Per-frame host-clock timestamps** are still to be confirmed by the hardware team. They are required, see the file format above.
- **ABS camera mount.** ABS moves with heat and drops, which is the exact failure the drift check catches. A metal bracket under both cameras would mean far fewer recalibrations.
- **Tune the thresholds** in `Thresholds` and `CheckThresholds` using real units, ideally after the factory drop and heat test.
- **Rolling shutter.** Keep the sync screen near the center of the view for both headsets.
- **IMU-to-camera time alignment** is not covered here.
- **Clock wrap.** The marker number repeats every 70 s, so `--coarse-offset-s` (from the device clocks) has to be right to within about 35 s. The headset RTC drifts under 1 s per day, so setting time over NTP at the dock is more than enough.
