# duet-calib

Calibration and sync engine for Duet stereo headsets. It does four jobs.

1. **Calibrate** each headset's two cameras with a printed ChArUco board (lens model for each camera plus where the right camera sits relative to the left).
2. **Check for drift** in about 20 seconds at the start and end of every shift, so a bumped headset gets caught the same day.
3. **Sync two headsets** worn by a pair of workers to within half a frame, using a phone screen both of them look at.
4. **Locate the two workers relative to each other**, using an AprilTag on each headband that the partner's cameras can see.

Every marker is an AprilTag from one family (tag36h11): the squares inside the board, the phone sync code and the headband tags. See [Markers](#markers-one-family-three-id-ranges).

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
| Pairs | Clock offset and drift between the two headsets of a pair, where each head is as seen by the other, and any sync or pose report file that could not be read |
| Setup | Measured square size, expected baseline, board PDF, phone sync page, headband tag sheet and tag ids, file naming |

**Worker screen.** Open `/kiosk` full screen on a tablet or TV at the dock: one colour and one instruction per headset, with no numbers or jargon. Use `/kiosk?serials=HB-0041,HB-0042&station=Line%202` for one screen per station. Tap *Sound off* once to turn on chimes.

| Worker sees | When |
|---|---|
| Green, **Ready**: go record | last check passed and is recent |
| Blue, **Checking…** | an upload is being processed |
| Amber, **Do the board check again** | the cameras barely saw the board, so nothing was measured |
| Amber, **Do the sync again** / **Do the board check** | sync failed, or a check is due |
| Amber, **Look at your partner again** | the pose check did not see the partner's headband tag |
| Red, **Don't use**: take a spare, give this one to *supervisor* | the cameras moved, calibration failed, two retries failed, the headset was never calibrated, or one of its report files is unreadable |
| Red, **Upload problem**: dock it again | an upload stopped arriving for over 10 minutes, or could not be processed |

An upload that could not be processed stays on the worker screen until a later report of the same kind replaces it: a calibration or board check by that headset's next one, a sync or pose check by that pair's next sync or pose check. A board check recorded after a failed pose upload does not clear it.

Failures are split by who fixes them. A check that never saw the board is a **retry**: the worker redoes it, and it does not mark any hours as affected, because it measured nothing. A check that measured movement means **swap**: the headset leaves the floor for recalibration. After two retries in a row, the screen tells the worker to get the supervisor. Set the supervisor's name in Setup.

The pose check splits the same way. The partner's tag was not in view for long enough: a **retry** (amber on the worker screen). Something a retry cannot fix goes to the **supervisor** on the Pairs page, and the worker screen stays as it is: a different tag where the partner's should be, a tag that is not the size Setup says, or a tag that is not flat. A different tag only counts when the partner's own tag was never seen at all and the other tag was where a partner stands (in view for at least half the clip, within about 30 degrees of straight ahead), because people from other pairs stand and walk in the picture. Any other tag leaves it a retry, and the reason names the tag that was seen. When one clip needs a retry and the other shows a fault, the supervisor gets it.

**Upload names.** `<SERIAL>_<calib|check|sync|pose>[_<tag>]_<L|R|SBS>.mp4`, each with a `.ts.csv` sidecar. Example: `HB-0042_check_d2start_L.mp4`. A tag cannot contain underscores (this "tag" is the label in the file name, not the AprilTag on the headband). Two headsets whose sync clips share a tag are treated as a pair, and pose clips pair up the same way. A pose clip needs both cameras (`_L` and `_R`). If two pairs use the same tag, the dashboard separates them using pairs with a passing sync and the `pairs` setting (`[["HB-0041", "HB-0042"], ...]`), then by recording time; if it still cannot tell, the inbox says which tag is ambiguous. The fix is to give each pair its own tag (`d2start-1`, `d2start-2`) on every clip of that pair. Sync offsets are only compared (for clock drift) between syncs in the same boot of both headsets; after a restart the Pairs page shows no drift until two syncs exist in the new boot.

**Purchasability.** Every passing check or calibration is a point where the headset is known to be good. The time between two consecutive points is a window:

| Window | Meaning | Sell? |
|---|---|---|
| Certified | good at the start, a passing check at the end, same calibration | yes, with the calibration listed |
| Affected | the end check failed, or the window started with a failure | no, the cameras may have moved at any time inside it |
| Unverified | recalibrated before anyone checked the old calibration | review |
| Open | no end check yet | after the end-of-shift check |
| Uncalibrated | no passing calibration yet | no |

*Download certificate* on a headset page gives the buyer-facing JSON: the windows, the hours in each status, and the calibration to use for each certified window. Recordings are matched to windows by wall-clock time, so the sidecar's `wall_clock_at_start_ns` line matters. Without it, the file date is used and the UI flags it.

Code: `fleet.py` (inbox parsing, store, window rules, no OpenCV), `jobs.py` (runs the engine, queue and inbox watcher), `server.py` (standard-library HTTP and JSON API), `web/` (UI, no build step), `tagplan.py` (the tag family and its id ranges), `tags.py` (headband tag sheet, detection, pose), `demo_fleet.py`.

## Install

```bash
pip install -e .          # gives you the `duetcal` command
python -m pytest -q       # 182 tests (engine ground truth, tags, dashboard, footage, factory faults), about 5 min
```

## At a factory

[docs/site-setup.md](docs/site-setup.md) is the one-page setup and daily routine for the site.

| Need | Command |
|---|---|
| A USB installer that needs no internet at the site | `duetcal site-kit --out kit --platform windows --python 3.12` |
| Is this computer ready? | `duetcal doctor --data <folder>` |
| Copy clips and reports to another disk, reading every copy back | `duetcal backup --data <folder> --to E:\duet-backup` |
| Check one recorded part by hand | `duetcal footage --left ... --right ... --left-timestamps ... --right-timestamps ... --imu ...` |

**Work footage.** Recorded parts go in the same inbox, named `HB-0041_work_<part>_L.mp4` and `_R.mp4`, each with its `.ts.csv`, plus `HB-0041_work_<part>.imu.csv` for the motion sensor (first column `t_host_ns`, on the cameras' clock). The Footage page shows, for each part, how many minutes are usable (not dark, covered, lying still, or missing) and, for each pair and day, how many hours survive each test in turn: both recorded, both usable, both calibrated, clocks matched. Clocks count as matched only between two good syncs with neither headset restarted in between, so a battery swap in the middle of a shift needs a sync on each side of it. Limits are in `footage.FootageThresholds`; those for covered lenses, stillness and hands are guesses until real footage has been through. Footage has its own queue, so it never delays a worker waiting for a board check.

**What it survives.** Power cuts (files reach the disk before they replace the old ones, and a damaged list of processed clips is rebuilt from the reports), half-copied uploads, timestamp files that arrive late, a headset whose clock was reset, a full or unplugged disk (said on every page), and two copies started at once (the second refuses). Other computers can open the screens but cannot change settings.

**Sync clips: record at 29 or 59 fps, not 30 or 60.** A phone redraws 60 or 120 times a second, so a camera at exactly 30 fps meets the code changes at the same few points of its frame and the error does not average out: in simulation 95% of syncs are within about 7 ms at 30 fps and about 2 ms at 29 fps. The goal is 5 ms. Each sync report carries `expected_error_ms` and `within_target`. A sync over the goal still passes, because the workers cannot fix a frame rate by looking again.

## Field routine

| When | What | Time | Command |
|---|---|---|---|
| At the factory, and after any drop or failed check | Full calibration, six guided board poses, then dock | 2 min | `duetcal calibrate` |
| Every shift start and end, per pair | Sync screen 10 s, look at each other's headsets 5 s, board in front of each headset 20 s, dock both | 2 min | `duetcal sync` + `duetcal pose` + `duetcal check` |
| End of shift | Clock drift from the start and end syncs | instant | `duetcal drift`  (both syncs must pass and come from the same boot of both headsets; syncs made without `--*-timestamps` are refused) |
| Once per new hardware batch | Confirm L/R cameras fire together | 10 s | `duetcal lr-sync` |

The headsets record to microSD with no live preview, and the charging dock uploads over Ethernet. So every check is record first, dock, then result (about a minute, because the short start clips upload before the long ones).

Running the routine at both ends of the shift means every recording has a measured calibration and a measured clock offset on each side of it. If a buyer complains later, you can show exactly which hours are affected.

## One-time setup

```bash
duetcal board --out duet_board.pdf --page A3   # also writes duet_board.json
duetcal sync-page --out duet_sync.html         # open this on any phone
duetcal tags --serials HB-0041 HB-0042 --out duet_tags.pdf   # one 80 mm headband tag per headset, also writes duet_tags.json
```

The dashboard's Setup page has the same three downloads, and it keeps the list of which tag id each headset wears.

- Print at **100% / Actual size**. Every PDF has a 100 mm check line.
- **Headband tags:** cut on the dashed line and keep the white border. Glue the tag flat on the front of the headband with the label at the bottom. Measure the black square with calipers and enter it in Setup (*Measured headband tag size*). An 80 mm tag reads out to 2 m through the 120 degree lens; 60 mm reads to about 1.5 m, 40 mm to about 1 m.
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

# Clock offset between the two headsets of a pair (uses each headset's left camera).
# The wall-clock lines of the two sidecars say which cycle of the code is right; --coarse-offset-s overrides them.
duetcal sync --a HB-0041_L.mp4 --a-timestamps HB-0041_L.ts.csv \
             --b HB-0042_L.mp4 --b-timestamps HB-0042_L.ts.csv --out sync_start.json

# Drift across the shift, from a start and an end sync
duetcal drift --start sync_start.json --end sync_end.json \
              --start-time-a-s 0 --end-time-a-s 28800

# Where is the partner's headband tag? Each headset's clip is searched for the tag the OTHER one wears.
# Give one side only (--a-* and --b-tag) to locate a tag from a single headset.
duetcal pose --a-calib HB-0041.calib.json --a-tag 50 --a-left HB-0041_pose_L.mp4 --a-right HB-0041_pose_R.mp4 \
             --b-calib HB-0042.calib.json --b-tag 51 --b-left HB-0042_pose_L.mp4 --b-right HB-0042_pose_R.mp4 \
             --tag-size-mm 80 --out pose.json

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
| Pair sync | `read_codes(frames)` then `estimate_offset(...)` | `offset_ms`, `std_err_ms`, `bound_ms`, notes, `n_alignments`. Trust `offset_ms` only if `n_alignments` is 1 or `coarse_offset_s` was a real measurement, and with a real one check the offset lies within half a cycle of it; `jobs.build_sync_report` applies both rules |
| Headband tag overlay | `TagDetector().detect(frame)` | `{tag id: 4 corners}` in print order |
| Pair pose | `measure_tags(stereo_frames, calib, size_m)` then `pose_report(...)` | per view: `position_m`, `range_m`, direction, `measured_tag_mm`; per frame: `t_m`, `rvec` |

The `reasons` strings are written for an ops person, for example "coverage 52% < 60%; move the board into the corners". You can show them directly. Every report also carries a `pairing` block with dropped frames and left/right skew.

## How the sync works

The phone shows a big AprilTag whose id counts up every 70 ms (ids 150 to 586, so 437 codes). Each headset frame reads the number it saw. The moment the number changes is one physical event that both headsets recorded, so lining up those moments gives the offset between the two headset clocks. The phone's own timing errors cancel because both headsets watch the same screen. The 70 ms step is deliberately not a multiple of a 60 fps frame, so the errors average out instead of stacking.

This replaces the start-of-shift clap in the headband spec, since the production headband has no microphone.

## Markers: one family, three id ranges

Everything is AprilTag **tag36h11** (587 tags, ids 0 to 586), the same family the duetv0 pipeline reads. Each use has its own id range (`tagplan.py`), so one detector reads everything and an id can never mean two things. The sync reader ignores a headband tag in view, and the pose check ignores the board.

| Ids | Used for |
|---|---|
| 0 to 43 | the markers inside the 11 x 8 ChArUco calibration board |
| 50 to 149 | headband tags, one per headset (100 headsets per dashboard) |
| 150 to 586 | the phone sync code |

Headband tags are printed in the official AprilRobotics orientation (OpenCV's bitmaps for this family are those rotated 180 degrees; checked against the AprilTag 3 detector). Tag size is the edge of the black square. The tag frame has its origin at the tag centre, X right, Y down and Z into the tag face, for a tag upright with its label at the bottom. These match duetv0, so a pose from either code base means the same thing.

A calibration saved before the swap keeps working: every calibration file carries its own board spec, and checks use that. The two boards cannot read each other, so a site uses one or the other:

- **Stay on the old board** (ArUco `DICT_5X5_250`): point *Board spec file* at `assets/duet_board_aruco5x5.json`. Nothing else changes.
- **Move to the new board:** print it and recalibrate every headset on it. A headset still on an old calibration looks for the old board in its checks, so a check done with the new board never sees a board and asks for a retry every time.

A phone still showing the old sync page must be reloaded with the new one.

Recordings made before the swap can be processed again without losing their result. A calibration that passed is re-run on the board named in its own report, whatever *Board spec file* says now. If a re-run sees no markers at all (an old sync clip, which this version cannot read) and the same recording passed before, the passing report is kept and the Inbox shows an error saying so.

The dashboard keeps the list of which headset wears which tag (Setup, *Headband tags*). A headset gets the lowest free id the first time the dock uploads anything from it, and that id never changes by itself. Saving the form changes only the rows that were edited, and it refuses an id another headset already has. Clearing a row frees the id, and that headset gets no id again until one is typed for it (the cleared serials are kept in `settings.json` as `headband_tags_cleared`); a pose clip from it stops with an error until then. If the list in `settings.json` is not valid (two headsets with one id, an id out of range), or all 100 ids are used, the Setup page says so in red and pose checks stop with that message instead of guessing ids. No save erases such a list: saving a setting rewrites only that setting, and saving tag rows merges them into the ids on file, so typing the right id for the headset the message names repairs it. If `settings.json` cannot be read at all (a stray comma after a hand edit), every save is refused until the file is corrected by hand. `duetcal tags` on the command line numbers from 50 on its own, so with a dashboard print the sheet from Setup.

## How the pose check works

Both workers stand 0.5 to 1.5 m apart and look at each other's headsets for 5 seconds. Each headset's two calibrated cameras see the four corners of the partner's tag. A flat square of known size seen from two cameras pins down where the tag is, so the report gives the partner's tag position in the viewer's left camera frame (x right, y down, z forward, metres), per frame and as a clip median.

Three details matter.

- **Corners are found by fitting each edge.** Ordinary corner refinement pulls the corners of a small blurred tag inwards, which made tags read about 1% too far. The edge fit removes that. It runs on a small cut-out around each tag, enlarged up to four times, so it stays fast (about 8 ms per image). Enlarging also enlarges blur, so on a soft picture the fit is tried again at each smaller enlargement before the tag is given up; the rough corners of the first pass are never used.
- **Tilt is the weak part.** A small flat tag looks almost the same tilted either way. Both tilts are tried in both cameras and the best joint fit wins, but past about 2 m single frames can still flip. Use position first; treat tilt as a clip median.
- **The tag's printed size is checked for free.** One camera only knows distance per unit of tag size; two cameras measure distance outright from the calibrated baseline. The ratio is the tag's real size, so a tag printed at 95% shows up as "measures 76.0 mm but Setup says 80 mm".

The report says where the partner's **tag** is. Turning that into where the partner's **cameras** are needs the offset from a headset's tag to its own cameras, which comes from the headband CAD and is not in here yet.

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
| Headband tag (80 mm) at 1.0 m, 120 degree lens | known pose | position within 0.4 mm (median), 3.4 mm (worst of 16); tilt within 0.3 degree (median) |
| Headband tag at 0.5 m / 1.5 m / 2.0 m | known pose | position within 0.1 mm / 1.3 mm / 4.0 mm (median) |
| Same tag held level (rolled under 1 degree, tilted under 4; the rows above roll it up to 8 degrees) at 1.0 m / 1.5 m | known pose | less precise, because the tag's edges run along the pixel rows: position within 2.0 mm / 2.3 mm (median), 4.1 mm / 10.2 mm (worst of 20); measured tag size off by up to 1.3% / 2.3% (the limit is 3%). Not in the test suite |
| Tag corner drawn at an exactly known whole pixel, 160 px tag | known | within 0.15 px (OpenCV's AprilTag refinement is half a pixel off; corrected). In the 3-D pictures above a level tag's corners read up to 0.35 px off at 1.0 m and 0.48 px at 1.5 m; rolled 5 degrees or more, 0.05 px (median) at 1.0 m |
| 45 s sync clips, clocks 500 s apart, no wall-clock time | 500 000 ms | refused (three offsets fit); 500 000 ms within 5 ms once the wall-clock time is known, or with a 12 s clip |
| Headband tag through mp4 compression (`duetcal demo`) | 0.900 m | 0.900 m; tag size measured 80.0 mm |
| Tag printed 5% small (76 mm), Setup says 80 mm | 76.0 mm | measured 76.0 mm, flagged for the supervisor |
| Printed tag sheet, rasterized at 300 dpi | 80.00 mm | 80.09 mm (one pixel), every id reads back upright |
| Board and sync marker moved from ArUco to tag36h11 | same answers on sharp pictures | baseline 60.02 mm vs 60.04 mm before; sync 2496.5 ms both. On soft pictures the new markers give out sooner, because the same marker has more, smaller cells (board 8 across instead of 7, sync page 10 instead of 8). Board at 0.55 m, blur sigma 1.44 px: 21 of 70 corners per view, 41 before. Sync page 32 px wide, blur sigma 1.70 px: 9 of 40 codes read, 21 before. Not in the test suite |

## Not done yet (needs real hardware)

- **Validate on a real SC235 headset and the ZED Mini.** Synthetic tests prove the math, not the hardware. Compare the calibrated baseline to a caliper measurement of the lens spacing.
- **Per-frame host-clock timestamps** are still to be confirmed by the hardware team. They are required, see the file format above.
- **ABS camera mount.** ABS moves with heat and drops, which is the exact failure the drift check catches. A metal bracket under both cameras would mean far fewer recalibrations.
- **Tune the thresholds** in `Thresholds` and `CheckThresholds` using real units, ideally after the factory drop and heat test.
- **Rolling shutter.** Keep the sync screen near the center of the view for both headsets.
- **IMU-to-camera time alignment** is not covered here.
- **Clock wrap.** The sync code repeats every 30.6 s (437 codes of 70 ms; it was 70 s with the old ArUco marker). No clock is needed only when the two looks at the screen together, from the first one starting to the last one stopping, fit inside one cycle, which is the 10 s routine done at the same time. It is not about how long each clip is. When the two looks together cover more than one cycle, several offsets fit, a cycle apart. When they do not overlap at all (one worker looked after the other), either no offset fits, which is a retry, or only a wrong one fits, a whole cycle or more out, and nothing in the codes shows it. The wall-clock times in the sidecars (or `--coarse-offset-s`) settle both, if they are right to within about 15 s: they pick the repeat, and a measured offset more than half a cycle away from them is refused as a retry. The headset RTC drifts under 1 s per day, so setting time over NTP at the dock is more than enough. With no wall-clock time, looks that cover more than one cycle are refused as a retry, but two looks one after the other can pass with an offset 30.6 s wrong, because they look the same as a good sync, so the sidecars need the wall-clock line. Keep the sync to the 10 s in the routine, both looking at the same time.
- **Headband tags on a real headset.** Nothing here has seen a real printed tag. Check that an 80 mm tag fits the headband and stays flat, and that hair or a cap does not cover it.
- **Tag-to-camera offset.** The pose check locates the partner's tag, not yet the partner's cameras (see above).
- **Tune the pose limits** in `PoseThresholds` (frames needed, fit error, tag size tolerance) on real clips. The tag size check compares the two-camera distance with the one-camera distance, so cameras that have toed in look the same as a tag of the wrong size: 0.10 degree, the drift check's own limit, reads as 3% at 1 m, which is also the size limit. The message names both causes; the two limits need setting together on real headsets.
- **Clip resolution.** The pose check refuses a clip that is not at the calibrated resolution. The board check does not look yet.
