# The upload app

Sends headset recordings to Duet from the site's laptop. The person plugs in the headsets, presses **Upload** and waits for the green check. Where the internet is too slow, the app offers to copy the recordings to a drive.

> **Status:** tested with made-up files against a stand-in for S3. It has not been tried with a real headset, a real S3 bucket or a Windows computer.

## Try it

Install it as in the [quick start](../README.md#quick-start), then:

```bash
duetcal uploader --demo            # also: --demo slow, --demo missing, --demo offline
```

Press **Choose a folder instead** to "plug in" the made-up headsets. Nothing is read or sent, and the transfer runs about a thousand times faster than life.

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

## What it does

| Question | Answer |
|---|---|
| Where does it look? | The dashboard's inbox, every memory card or headset that shows up as a disk, and a folder picked by hand |
| Which files? | Every file named the way [the README](../README.md#files-the-headset-must-write) says. Anything else is ignored |
| Who is a pair? | Two headsets whose sync or pose clips share a tag, then the dashboard's pairs, then pairs it has seen before |
| What if one is missing? | It names the headset and holds its partner back. **Send everything anyway** is there for a headset that is broken or lost |
| When is the internet "slow"? | When the upload would take over 14 hours, so it would not be done before the next shift. Change it with `"slow_hours"` in `<data>/uploader/config.json` |
| What if the internet or the power goes? | Files go in 16 MB pieces and each finished piece is written down. It goes on by itself, also after a restart |
| How do we know it arrived whole? | S3 checks a SHA-256 of every piece before it accepts it. A copy on a drive is read back and compared |
| Can it overwrite or delete? | No. A second file with the same name goes in a folder of its own. Nothing is ever deleted from a headset or the laptop |

Files land in `SITE/<recording day, UTC>/<headset>/<file name>`, the same in the bucket and in `duet-footage` on a drive. Each job also leaves a list with sizes and checksums in `SITE/_lists/`.

**An upload does not count as a backup** on the dashboard's Footage page. Keep running the backup before wiping a card.

**A drive got lost?** Close the app and run `duetcal uploader --data <folder> --send-drive-again`. This only works while the recordings are still on the laptop or the headsets, so keep them until the drive has arrived.

## Not done yet

- A run with real headsets. The app expects the dock to fill the inbox, or the headset to show up as a disk.
- A run on Windows, including the desktop icon, the drive detection and the restart after a power cut.
- Nepali and Bengali text.
- Anything that reads the files out of the bucket on Duet's side.
