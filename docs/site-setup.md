# Factory setup and daily routine

One page for whoever runs the site. The program runs on one computer at the dock and needs no internet.

## Before you travel

1. Make the installer on a computer with internet: `duetcal site-kit --out kit --platform windows --python 3.12`. Copy the `kit` folder and the Python 3.12 (64-bit) installer to a USB stick.
2. Print `duet_board.pdf` from the kit at **100%, matte paper, A3**. Glue it flat on foam board. Bring a spare.
3. Print the headband tags from the dashboard's Setup page and glue one flat on the front of each headset.
4. Pack calipers, a phone for the sync page (save `duet_sync.html` on it, brightness full, screen timeout 10 minutes), a power strip with battery backup, and **two** external drives of 2 TB or more, and a card reader with a slot for every headset.
5. Ask for the sync clip to record at **29 frames a second**, not 30. At 30 the two headsets can be about 7 ms apart instead of 2.

## First hour at the site (about 45 minutes)

1. Install Python, then run `install.bat` from the kit. It ends with a list. Fix every line marked **FIX**.
2. Set the computer's date and time against a phone, then set every headset's clock to match.
3. Open the dashboard at `http://localhost:8765`. In **Setup**, enter the caliper reading of one black square, the reading of a headband tag, and the supervisor's name.
4. Put the board where the light is even, out of direct sun.
5. Calibrate every headset (6 board poses, 2 minutes each) and dock them. Each must show green **Ready**.
6. Do one full practice run with one pair: start checks, 5 minutes of work, end checks, dock. Look at the **Footage** page before the real shift starts.

## Every shift

| When | Who | What |
|---|---|---|
| Start | Both workers | Look at the phone together 10 s, look at each other's headset 5 s, hold the board 20 s each, dock |
| Start | Both workers | Wait for the green screen, then record. A 20-second board check takes about 10 seconds to score once it has copied |
| Before and after any restart or battery swap | Both workers | Look at the phone together 10 s. Hours without a sync on both sides do not count |
| End | Both workers | The same three checks, then dock |
| End | Supervisor | Open **Footage**. Read every red line. Compare "Recorded" with "Synced" |
| End | Supervisor | Put the headsets' memory cards in the card reader. If Windows offers to format one, press **Cancel**. Double-click **Upload footage** on the desktop and press **Upload**. Leave the laptop open and plugged in |
| End | Supervisor | Run the backup (below). Wipe a card only when every part on it shows **Backed up: Yes**. Keep a headset's own card until Duet says its footage arrived |

Backup, to a drive that is not the one the clips are on: run `backup.bat E:\duet-backup` in the `duet` folder.

## What the worker screen means

| Screen | Do this |
|---|---|
| Green, Ready | Record |
| Yellow | Do that one check again |
| Red, Don't use | Take a spare. The cameras moved or were never calibrated |
| Red, Clock is wrong | Take a spare. Set that headset's clock, then do its board check again |
| Red, Upload problem | Dock again. If it stays, the clip did not copy whole |
| "Screen not connected" | Stop recording. Look at the dock computer |

## If something goes wrong

- **Power cut.** Switch the computer on. The program starts by itself after login and carries on where it stopped.
- **A headset was dropped.** Do a board check before using it again.
- **"The disk is full".** Stop docking. Run the backup, then remove clips that show Backed up.
- **Nothing on screen.** Run `start.bat` in the `duet` folder.
