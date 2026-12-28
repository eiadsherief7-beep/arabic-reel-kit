---
name: arabic-reel-kit
description: Makes finished vertical reels (1080x1920, with sound) for builders and contractors from their own site photos and clips, with Arabic lettering and small English under it. Use when someone wants a construction reel made from their photos.
---

# Arabic reel kit

The `kit` folder builds finished 1080x1920 reels with sound, using the user's own photos and clips. It needs Python with OpenCV, NumPy, SciPy, Pillow (with RAQM) and ffmpeg. It works offline and costs no credits.

## Start

1. Copy `kit` to a working folder. Put the company logo in `kit/logo.png` (264x224, white background) and the closing words and phone in `kit/brand.json`. Set `REEL_DIR` to a folder for output.
2. Look at every photo before choosing.
3. Pick a ready format, or write a new one with `reelkit.py`.
4. **Always make stills first and look at them.** Render the full video only when the stills are right.
5. Run `kit/first_second.py` on it. If it says WEAK or ALMOST STILL, add an `"opening"` line to the plan and render again. `"opening_label":"رسم توضيحي"` changes the small label when the opening shows a drawn part.
6. Check the finished file: real length, sound, no sudden jump, no signs, plates or phone numbers of other people.
7. Send each reel as soon as it is done.

## Ready formats

| Format | File | Good for |
| --- | --- | --- |
| Doors | `doors.py` | Each door opens onto the next stage. The last one is home. 2 to 5 stages. |
| Site lift | `lift.py` | One ride from under the ground to the front door. 4 to 9 floors. |
| Endless zoom | `zoom.py` | Through a door or window of each picture into the next, and back to the first. 3 to 7 pictures. Best for comments and rewatching. |
| Phone chat | `chat.py` | A chat everybody has had, then the real site, loud. The relatable one. |
| Money counter | `counter.py` | A money question, a counter that lands on question marks, three reasons, "send your plan". Best for messages. |
| Checklist loop | `checklist.py` | 6 to 10 short lines, each with its own real shot, ends where it starts. Best for saves. The number in the hook must match the number of lines. |
| Comment smash | `comment.py` | Something people say about contractors, broken by the real work. Best for comments and shares. |
| Dominoes | `dominoes.py` | One mistake knocks down seven real stages, a gold stop holds them. Best for a warning people like to watch. |
| Count game | `count.py` | Five seconds to count people or things in one wide real photo, the last one hides. Best for comments. Count twice before making it. |
| Wall of work | `wall.py` | A hard question, silence, fast cuts, then a wall of 20 to 70 real photos. Best for trust and new clients. |
| Phone window | `window.py` | Empty land, a phone comes up, the real finished building stands there. Best for people who own land. Needs a building photo with a blue sky. |
| House in 10 seconds | `house.py` | A model house builds itself against a stopwatch, then three real photos. Best for watch time. |
| Differences | `differences.py` | One real photo twice, three changes, seven seconds. Best for people watching again. |
| Pause game | `pause.py` | Eight cards flash, people stop the video to see theirs. Best for comments and replays. |
| Four visits | `visits.py` | One building on four real days, lined up from matching points, it grows block by block. Use it first whenever the photos exist. |
| Stacked floors | `floors.py` | Three real clips, one on top of the other, read from the bottom up. Best use for clips filmed sideways. |
| Raw clips | `raw.py` | Untouched phone clips with a record sign and real sound. The quickest one to make after a site visit. |
| Before and after slider | `slider.py` | Two true pairs of the same place, lined up from matching points, a line pulled across. The most honest reel, and the best for clients. |
| Name quiz | `names.py` | A light finds a real thing, a ring counts down, the name lands. Three times. Good for comments. |
| Sunlight | `sunlight.py` | Four quiet photos, the sun comes in and draws its lines. Soft piano. People save it. |
| Series of 6 | `series.py` | "From sand to a home". One stage each, a model house that gets a new part every episode, next episode named at the end. Best for followers. Post on six days in a row. |

```
REEL_DIR=/work python3 kit/doors.py plan.json sheet     # stills in /work/w
REEL_DIR=/work python3 kit/doors.py plan.json all       # video in /work/out
```

Copy an example from `kit/plans` and change the photos and words. The first lines of each file explain its settings.

- `horizon`: height of the horizon in the photo, 0 top to 1 bottom. `far`: where the ground ends in the distance, a little below the horizon.
- `x`, `y`: where the door stands on the ground. Keep `x` between 0.45 and 0.55, because the sides are cut off. `y` about 0.15 below the horizon. `width` about 0.8.
- `site_sound`: one of the user's clips with real machine noise and no talking.

In the three newest formats a shot is `{"photo":"a.jpg","x":0.5,"y":0.5,"zoom":1.1,"turn":2}` or `{"clip":"b.mp4","at":3.5,"speed":0.8}`. `x` and `y` are the point to look at, from 0 to 1.

Do not use the same format twice within two weeks. A series is the only exception.

## Writing your own scene

`from reelkit import *` gives:

- `tt(fr,t,'نص {ذهبي}',y,t0,t1,en='SMALL ENGLISH')`: Arabic line with English under it. Words in { } are gold.
- `end(fr,t,t0)`: closing card with the logo and the words and phone from `brand.json`.
- `ground(photo,horizon,far)` with `Move(...)`: walks the camera into a flat photo. Straight columns that cross from floor to wall will bend, so use `cover(...)` for those photos.
- `look(...)`: colour. Keep contrast near 1.1. Stronger looks fake.
- `shake`, `jolt`, `flash`, `glow`, `dust`, `blurmove`, `clip`, `run`.
- `sound.py`: drums, strings, brass, choir, Gulf beat (`khaleeji`), whooshes, water, clangs, and `real(...)` for site sound.

## Effects that worked, and how

- **One thing in colour**: make the photo grey and dark, keep one object bright (mask by colour inside a hand-drawn area). Run a light along its path.
- **Remove something**: fill the gap from both sides of the photo, then bend the picture with a smooth map, add cracks and falling dust, cut to black, and play it backwards.
- **Draw on real ground**: work out the camera from two sets of parallel lines in the photo, then draw glowing lines on that ground.
- **Toy look**: blur the top and bottom, raise the colour, show 10 pictures a second, then cut to the real clip with real sound.
- **Lights at night**: darken the photo to blue, add warm light in the windows one by one, one piano note for each.
- **Sand**: about 200,000 small squares fly from one photo to the next, from the ground up. Written in C, because Python is too slow for it.
- **Sketch to real**: find the edges of the photo, draw them as orange light on black, then show the photo on the drum.
- **Storm**: darken and cool the photo, change the sky, mirror the building in the ground, add three layers of rain and thunder.
- **Day to night**: cut out the sky, then change the colour of the sky and the ground slowly. Works best on photos taken at sunset, because their shadows are soft.
- **Silence**: half a second of nothing before the biggest hit makes it feel twice as big.

- **Late message**: the site at night in blue with a few warm lamps, a phone in front, messages arriving with a buzz, black, then the same picture at sunrise.
- **Broken glass**: cut a flat card into about 100 triangles around one point, throw them at the camera, and put the real picture behind on the same drum.
- **Counting on the picture**: small numbers land on real things one by one, each with a metal sound. The eye has to follow.
- **Music that grows**: use the same four notes in every episode and add instruments each time.
- **Trailer**: black bars above and below, a 3 2 1 film leader, one title card per act, a red act for the villain, twelve quick pictures, half a second of black, then the title.
- **Ages on a wall**: a plain real wall, a moving window light with leaf shadows, a soft shadow of a person, and pencil lines that build up. Works for any story about time.
- **Cut through**: draw the inside of a slab or wall with real looking soil, concrete and steel. Tell the bad story, play it backwards fast, then tell the good one.
- **Ten years**: water runs down from every ledge, then cracks, then stones that fall. Only on the drawn half, always with the label.
- **Fast pan in a clip**: if the best thing is on screen for only a moment, hold that one frame and push in slowly.

Mistakes to avoid: orange light added on top of a photo turns yellow, so use a deeper orange. Do not stretch a texture. Do not make fake solid buildings, they look cheap: keep them as glowing lines and cut to the real photo. Move the mouse away before capturing lettering from the browser. Make the music before the video, so a mistake shows early.

## Arabic writing

`kit/letters.txt` lists sentences already drawn in the brand lettering. Use these when they fit. Any other sentence is drawn in a plain backup font and the kit prints "BACKUP FONT". That is fine for small labels, not for a main hook. To add brand lettering, show the sentence in Cairo weight 900, 100 px, white on black, gold words in red, in a browser, and capture it.

## Style

- Dark, serious, cinematic. One strong idea per reel. Dry humour that adults share is fine. No stickers, emoji or cartoon jokes.
- Main hook 120 to 132 px near the top, gold on the key words, small English under it.
- A hit on every reveal: picture, sound and a small shake at the same moment.
- Dramatic film drums and strings, real site sound, or a Gulf beat. Change it from reel to reel.
- Show how the work is done, step by step.
- 12 to 15 seconds, last 2 seconds for the closing card.

## Honesty

- Drawn water, moving steel and similar effects need the small label رسم توضيحي when they could be taken as filmed.
- AI scenes need مشهد بالذكاء الاصطناعي, and should end on the real photo.
- Photos from different projects: write مراحل حقيقية من مشاريعنا. Never say it is the same house.
