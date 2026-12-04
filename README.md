# turtle-ai

Tell your turtles apart. Photograph a shell from above, and the tool answers **"this is Dazhuang,
0.9"** or **"unknown"** — no training, no GPU, no cloud.

Built for a tank with two turtles and extended to a multi-tenant HTTP API, because the same
question comes up in breeding farms, rescue centres and any study that needs to follow individual
animals rather than species.

```mermaid
flowchart TD
    A["Photo or video frame"] --> B["Detector<br/>YOLO-World, text prompt 'turtle'<br/>zero-shot, no fine-tuning"]
    B --> C["Crop the shell region"]
    C --> D["Embedder<br/>CLIP → 512-dim vector"]
    D --> E{"Registered?"}
    E -->|"yes"| F["Matcher<br/>cosine, best-of-N"]
    F --> G["'Dazhuang 0.90'<br/>or unknown"]
    E -->|"no — new animal"| H["Cluster<br/>HDBSCAN over unlabeled observations"]
    H --> I["'turtle #1', '#2' …"]
    I --> J["Name it later"]
    J --> K["Backfill history<br/>past observations get the new name"]
```

## What it looks like

Two neighbouring frames of the same tank. **Green** = an enrolled turtle, labelled with its id
and cosine score. **Red** = `unknown` — either not registered yet, or at an angle where the
shell isn't readable.

![recognition across two frames](docs/demo-group.jpg)

Notice `#11` scores 0.88 in one frame and 0.78 in the other. That drift is normal and worth
showing: a 0.51 is not the same claim as a 0.88, and the tool doesn't pretend otherwise by
rounding them all to "identified".

The gap between enrolment and reality is the whole accuracy story:

![enrolment photos versus field photo](docs/demo-reference.jpg)

The two photos in the middle are what enrolment looks like — top-down, out of the water, whole
carapace, decent light. The panels either side are the same turtles in a tank: oblique, through
water, partly occluded by each other. Same animals, much harder images. This is why the README
says top-down carapace shots work and snapshots from the water's edge don't.

![labelling pass](docs/labeling.jpg)

Data preparation was the least glamorous part and took the longest: a labelling pass over the
frames to establish which box is which animal, before any of the matching could be evaluated.

## The interesting part: naming comes last

Most re-identification systems assume every animal is already enrolled. That's backwards for the
situation people are actually in — you picked up a turtle, photographed it, and *then* decided
what to call it.

So `discover` runs HDBSCAN over unregistered observations and groups them into `turtle #1`,
`turtle #2`. When you finally run `name #1 Dazhuang`, every past sighting of that cluster is
relabelled. The system accepts that identity is something you assign after the fact.

## Zero training, on purpose

YOLO-World detects "turtle" from a text prompt; CLIP embeds the crop. No annotated dataset, no
fine-tuning, no GPU — the whole pipeline runs on a laptop CPU.

The trade-off is honest: a task-specific embedding model would score higher on a benchmark and
be worse in practice, because it would need hundreds of labelled photos per animal, and nobody
has those. A working system on three turtles beats an unmeasurable one on three thousand.

What actually limits accuracy here is the photo, not the model: **top-down carapace shots work;
oblique snapshots from a phone at the water's edge don't.** The README says this, the CLI warns
about it, and `separability` exists to check it before you trust a number.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Use

```bash
turtleai bootstrap                                 # create the local db, download weights
turtleai register Dazhuang samples/dazhuang/*.webp  # enrol from shell photos
turtleai recognize photo.jpg --out annotated.jpg   # who is this
turtleai discover samples/mixed                    # cluster the unknowns
turtleai name 1 Dazhuang                           # assign, backfill history
turtleai list
```

## HTTP API (optional)

For integrating with another app — per-tenant SQLite and per-tenant embedding space, so two
customers' turtles never get compared against each other.

```bash
pip install -e ".[api]"
turtleai serve --port 8000
```

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/v1/health` | liveness, no key required |
| `GET` | `/v1/turtles` | list this tenant's turtles |
| `POST` | `/v1/turtles` | multipart: `name` + `files[]` (`?replace=true` to reset) |
| `DELETE` | `/v1/turtles/{name}` | remove one |
| `POST` | `/v1/recognize` | multipart: `file`, `?mode=cascade\|accurate` |

Keys go in `data/tenants.json`; every endpoint except health requires `X-API-Key`.

## Status

`0.1.0`. 18 test files, all passing. The `samples/` images are product photos copied from the
author's own turtle site — they're **not** top-down carapace shots, so accuracy on them is weak.
They exist to prove the pipeline runs end to end. Replace them with your own turtles.

`scripts/` holds the research trail: SIFT matching, spot-constellation geometry, VLM pairwise
comparison, embedding fine-tuning, cascade strategies. Most of them lost to the simple CLIP +
cosine approach in the end. They're kept because the negative results are the interesting part —
`separability_check.py` in particular, which asks whether two shells are even distinguishable
before anyone quotes an accuracy number.

MIT.
