# duet-calib

Calibration, sync and quality checks for Duet stereo headsets. It runs on one computer at the dock, needs no internet at the site, and tells workers and supervisors whether each headset and each recording is good.

> **Status:** 218 automated tests, all on made-up clips. It has not been tried yet on a real headset, real factory footage or a Windows computer. See [what is left](docs/reference.md#not-done-yet-needs-real-hardware).

## What it does

| Job | How | When |
|---|---|---|
| **Calibrate** a headset's two cameras | Six poses of a printed board | Once, and after any drop or failed check |
| **Check for drift**, so a bumped headset is caught the same day | Hold the board in view for 20 seconds | Start and end of every shift |
| **Sync two headsets** worn by a pair | Both workers look at a code on a phone for 10 seconds | Start and end of every shift, and before and after any restart or battery swap |
| **Locate the two workers** relative to each other | They look at the AprilTag (a printed square code) on each other's headsets for 5 seconds | Start and end of every shift |
| **Check work footage** | Finds dark, covered, still or missing parts, then counts the hours that are usable, calibrated and synced | Every recorded part |
| **Send footage to Duet** | Uploads to S3, or copies to a drive where the internet is slow | End of every shift |
| **Back up** clips and reports | Copies to another disk and reads every copy back | End of every shift |

## Quick start

Needs Python 3.10 or newer. The `python3` that comes with a Mac is often older. [uv](https://docs.astral.sh/uv/) fetches the right one:

```bash
uv venv --python 3.12
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
uv pip install -e .
```

With a new enough Python of your own, `pip install -e .` in a virtual environment does the same. Then:

```bash
duetcal demo-fleet --inbox duet_data/inbox     # optional: two days of made-up uploads, about 1 minute
duetcal serve --data duet_data                 # then open http://127.0.0.1:8765
```

The dock uploads clips into the inbox folder. The dashboard picks up each finished upload, runs the right check and saves a report.

| Page | What it answers |
|---|---|
| Fleet | Can each headset record right now? |
| Inbox | What was uploaded, what is processing, and what failed and why |
| Pairs | Are the two headsets of a pair synced, and where is each worker? |
| Footage | How many paired hours are usable, and what is backed up? |
| Setup | Board size, tag list, supervisor name and printable downloads |
| `/kiosk` | The worker screen, with one colour and one instruction per headset |

Click a headset on the Fleet page to see which of its hours can be sold. Add `--host 0.0.0.0` to open the screens from other computers on the site's network. Those computers can look but cannot change settings.

## Taking it to a factory

Start with [the site setup and daily routine](docs/site-setup.md). It is one page, written for whoever runs the site.

| Need | Command |
|---|---|
| Make a USB installer that needs no internet | `duetcal site-kit --out kit --platform windows --python 3.12` |
| Check that a computer is ready | `duetcal doctor --data <folder>` |
| Open the upload app ([how it works and how to set it up](docs/uploader.md)) | `duetcal uploader`, or `duetcal uploader --demo` to try it with made-up headsets |
| Back up clips and reports | `duetcal backup --data <folder> --to E:\duet-backup` |

**Two things to get right**

- **Record sync clips at 29 or 59 fps, not 30 or 60.** In simulation, 95% of syncs land within about 2 ms at 29 fps and about 7 ms at 30 fps. The goal is 5 ms.
- **Sync on both sides of a battery swap.** Hours only count as synced between two good syncs with no headset restart in between.

## Files the headset must write

Every video needs a timestamp file with the same name.

| Clip | Name |
|---|---|
| Calibration, check, sync or pose | `HB-0042_check_d2start_L.mp4` and `_R.mp4` (use `calib`, `check`, `sync` or `pose`) |
| Work footage | `HB-0042_work_<part>_L.mp4` and `_R.mp4` |
| Timestamps, one per video | `HB-0042_check_d2start_L.ts.csv` |
| Motion sensor, for work footage | `HB-0042_work_<part>.imu.csv` |

The timestamp file gives the exposure time of every frame on one clock shared by both cameras, plus the wall-clock time at the start. Without it, one dropped frame can ruin a calibration. See the [full format](docs/reference.md#file-format-we-need-from-the-headset).

## Command line

Every check also runs on its own, writes a JSON report, and exits with 0 on pass and 2 on fail. Run `duetcal <command> --help` for the options, or see [worked examples](docs/reference.md#commands).

| Group | Commands |
|---|---|
| Print and set up | `board`, `sync-page`, `tags` |
| Check headsets | `calibrate`, `check`, `sync`, `drift`, `pose`, `lr-sync` |
| Check recordings | `footage` |
| Send footage | `uploader`, `uploader-setup`, `uploader-pairs` |
| Run a site | `serve`, `doctor`, `backup`, `site-kit` |
| Made-up test data | `demo`, `demo-fleet` |

## Working on the code

```bash
pip install -e . pytest "moto[server,s3]"
python -m pytest -q       # 247 tests, about 5 minutes
```

| File in `duet_calib/` | What it holds |
|---|---|
| `calibrate.py`, `check.py`, `detect.py`, `board.py` | Camera calibration and the drift check |
| `sync.py` | Headset-to-headset sync |
| `tags.py`, `tagplan.py` | Headband tags, the pose check and the tag id ranges |
| `footage.py` | Work footage checks and paired hours |
| `fleet.py`, `jobs.py` | Inbox rules, which hours count, and the job queue |
| `server.py`, `web/` | The dashboard and worker screen |
| `site.py` | Disk warnings, `doctor`, backup and the installer |
| `uploader.py`, `courier.py`, `recordings.py`, `cards.py`, `cloud.py`, `web/upload.html` | The upload app: its page, its job, what there is to send, memory cards, and S3 |
| `synth.py`, `demo_fleet.py` | Made-up clips for tests and demos |

[docs/reference.md](docs/reference.md) has the details: what each worker screen means, how hours are certified, how the sync and pose checks work, the test results, and what is still to do.
