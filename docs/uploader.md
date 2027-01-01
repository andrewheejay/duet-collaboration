# The upload app

Sends headset recordings to Duet from the site's laptop. The person puts the headsets' memory cards in a card reader, presses **Upload** and waits for the green check. Where the internet is too slow, the app offers to copy the recordings to a drive.

> **Status:** tested with made-up files against a stand-in for S3. It has not been tried with a real headset, a real S3 bucket or a Windows computer.

## Try it

Install it as in the [quick start](../README.md#quick-start), then:

```bash
duetcal uploader --demo            # also: --demo slow, --demo missing, --demo offline
```

Press **Choose a folder instead** to "put in" the made-up cards. Nothing is read or sent, and the transfer runs about a thousand times faster than life.

## Set up S3 (once)

1. Make a private bucket in a region near the sites. Turn on **Block all public access**.
2. Add a lifecycle rule that deletes incomplete multipart uploads after 30 days. Without it, abandoned pieces are stored, and paid for, for good.
3. Make one IAM user per site with only this policy. The key can add files. It cannot read, list or delete any.

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": "s3:PutObject",
    "Resource": ["arn:aws:s3:::BUCKET/SITE/*", "arn:aws:s3:::BUCKET/_speedtest/SITE/*"]
  }]
}
```

`PutObject` also allows replacing a file, and the app itself never does. Turn on bucket **versioning** if a stolen key must not be able to replace footage either.

4. On the laptop, run this and paste the key when it asks. It then uploads a small test and says how fast the internet is.

```bash
duetcal uploader-setup --data <folder> --bucket BUCKET --region ap-south-1 --site SITE
```

The key goes in `~/.aws/credentials` under `duet-upload`, not in the data folder, because the data folder gets backed up to drives.

## Say who works with whom

A card says which headset it came from, but not which headset that one worked with. Until you set the pairs, the app uploads each headset by itself and cannot tell that one is missing. Give all pairs at once, and again when they change:

```bash
duetcal uploader-pairs --data <folder> A12+A13 A14+A15
```

The app shows each headset's name next to its recordings. Write it the same way, capitals included.

## What to bring

- A card reader with a slot for every headset, or several readers on a USB hub. With one slot the app works, but only one card at a time.
- Cards formatted as exFAT or FAT32. Windows cannot read ext4. **If Windows offers to format a card, press Cancel.** Formatting erases it.

## What it does

| Question | Answer |
|---|---|
| Where does it look? | Every memory card in a reader, a folder picked by hand, and the dashboard's inbox |
| Which files? | On a card, everything in the `duocam/stereo…` and `duocam/calibration…` folders, apart from scratch files. In the inbox, every file named the way [the README](../README.md#files-the-headset-must-write) says |
| Which headset? | The `device_id` in each recording, so one card can hold several headsets. A recording without one is sent as `unknown` |
| What did a power cut leave? | The unfinished minute ends in `.part`. It is sent too, under that name |
| Who is a pair? | For inbox files, two headsets whose sync or pose clips share a tag. Then the pairs you set, the dashboard's pairs, and pairs it has seen before |
| What if one is missing? | It names the headset and holds its partner back. **Send everything anyway** is there for a headset that is broken or lost |
| When is the internet "slow"? | When the upload would take over 14 hours, so it would not be done before the next shift. Change it with `"slow_hours"` in `<data>/uploader/config.json` |
| What if the internet or the power goes? | Files go in 16 MB pieces and each finished piece is written down. It goes on by itself, also after a restart |
| Is the card itself all right? | Every video frame is compared with the checksum the headset wrote. A damaged video is still sent, and the app says which card to keep |
| How do we know it arrived whole? | S3 checks a SHA-256 of every piece before it accepts it. A copy on a drive is read back and compared |
| Can it overwrite or delete? | No. A second file with the same name goes in a folder of its own. Nothing is ever deleted from a card or the laptop |

Files from a card land in `SITE/<day>/<headset>/stereo-<recording id>/mipi0/000000.h264` and so on, and files from the inbox in `SITE/<day>/<headset>/<file name>`. It is the same in the bucket and in `duet-footage` on a drive. Each job also leaves a list with sizes, checksums and the result of the video check in `SITE/_lists/`.

The recording id comes from the recording itself, because the numbers on a card start again when it is wiped. The day comes from the file dates on the card. Use it to find files, not to line up two headsets: it can be a day off, and it is `no-date` when the headset's clock was never set.

**An upload does not count as a backup** on the dashboard's Footage page. The dashboard does not see what is on a headset's card at all, so do not wipe one until Duet has confirmed the footage arrived.

**A drive got lost?** Close the app and run `duetcal uploader --data <folder> --send-drive-again`. This only works while the recordings are still on the laptop or the cards, so keep them until the drive has arrived.

## Not done yet

- A run with a real card. The layout comes from the headset's code. To check first: the card's format, the `device_id`, and the dates.
- Dashboard checks for card recordings. The dashboard only reads the file names in the README.
- A run on Windows, including the desktop icon, the drive detection and the restart after a power cut.
- Nepali and Bengali text.
- Anything that reads the files out of the bucket on Duet's side.
