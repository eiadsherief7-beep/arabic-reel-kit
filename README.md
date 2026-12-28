# Arabic Reel Kit

Turns construction site photos and phone clips into finished vertical reels (1080x1920, with sound), with Arabic lettering and small English under it. It runs on your own computer and needs no paid service.

![Preview made with plain test pictures](preview.jpg)

*Preview of the "house in 10 seconds" format. The photos in it are plain test pictures.*

## What is inside

- **21 ready formats**: doors, site lift, endless zoom, phone chat, checklist, dominoes, before and after slider, four visits and more. `SKILL.md` lists them all.
- **About 670 Arabic sentences** already drawn as lettering (`kit/letters.txt`).
- **Sound made in code**: drums, strings, a Gulf beat and site sounds.
- **A first-second check** that warns when an opening is too still.

## What you need

- Python 3 and ffmpeg
- `pip install opencv-python numpy scipy pillow`
- Pillow must have RAQM support for Arabic sentences that are not in `letters.txt`
- The DejaVu Sans Bold font. Montserrat is used for English if it is installed.

To use other fonts, set `REEL_FONT_AR` and `REEL_FONT_EN` to the font files. It has been tested on Linux only.

## Make a reel

1. Replace `kit/logo.png` with your logo and edit `kit/brand.json`.
2. Copy an example from `kit/plans` and put in your own photos and words. The photos named in the examples are not included.
3. From the folder that holds your photos, run:

```
REEL_DIR=/work python3 /path/to/kit/doors.py plan.json sheet   # still pictures, look at these first
REEL_DIR=/work python3 /path/to/kit/doors.py plan.json all     # the full video, in /work/out
```

## Use it as a Claude skill

`SKILL.md` tells Claude how to choose a format and make the reel. Zip this folder and add it as a skill.

## Please keep it honest

Use your own photos. Label drawn or AI pictures. Never show two different buildings as one.

## Credits

Made by Iyad with Claude (Anthropic) for a family construction company. It began as an add-on to [instagram-agent-skill](https://github.com/Jakeschincariol/instagram-agent-skill) by Jake Schincariol (MIT). His guides are not included here, so get them from his page.

## Licence

MIT. See `LICENSE`.
