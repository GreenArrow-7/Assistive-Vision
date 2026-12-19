# AV-8 training package (Google Colab GPU)

Trains `assistive-av8`, a candidate replacement for the AV-7 obstacle detector.

**AV-7 stays the baseline.** The notebook only reads it. Nothing here overwrites
`models/av_obstacle.pt`, `models/av7_candidate.pt`, the datasets or any existing
evaluation output.

| file | what it is |
|---|---|
| `train_assistive_av8.ipynb` | the notebook: 14 stages, runs top to bottom |
| `av7_split_manifest.json` | dataset identity, counts, per-file MD5, archive SHA-256 |
| `../../datasets/av7_split.zip` | the archive you upload (565 MB) |

## What this cycle is trying to fix

The deployed stack is COCO + AV-7 + fusion, measured at **precision 0.537,
recall 0.297**. Seven obstacles in ten are missed. Recall is the target;
precision must not collapse to buy it.

## Upload to Google Drive

Create `MyDrive/NEXORA/` and put two files in it:

| from this machine | to Drive |
|---|---|
| `datasets/av7_split.zip` | `NEXORA/datasets/av7_split.zip` |
| `models/av7_candidate.pt` | `NEXORA/models/av7_candidate.pt` |

If you put them somewhere else, the notebook searches Drive for them by name.
Without the AV-7 weights it still trains, but gives you no baseline column.

## Run

1. Open the notebook in Colab (File > Upload notebook).
2. **Runtime > Change runtime type > T4 GPU.** Stage 2 stops the notebook if
   there is no GPU; it will not quietly train on the CPU.
3. Run all cells. Expect 1 to 2 hours on a T4, less if early stopping fires.
4. If Colab asks to restart after the install, restart and run from **Stage 0**
   (it holds the imports every later stage needs).

## The stages

| # | stage | why it exists |
|---|---|---|
| 0 | settings | the only cell you may need to edit |
| 1 | mount Drive | |
| 2 | GPU gate | stops rather than training on a CPU for days |
| 3 | dependencies | |
| 4 | find the archive | known paths first, then a bounded search of Drive |
| 5 | copy to local disk | training never reads from Drive: see below |
| 6 | extract | finds `train/images` instead of assuming the nesting |
| 7 | generate `data.yaml` | written fresh with Linux paths; the project's own file is never edited |
| 8 | validate the dataset | taxonomy, pairs, class ids, unreadable images |
| 9 | **1-epoch smoke test** | one minute, not one hour, to find a broken dataset |
| 10 | full training | only reached if the smoke test passed |
| 11 | validate | AV-8 and AV-7 on the same images, per class |
| 12 | export ONNX | and check it agrees with the `.pt` |
| 13 | save to Drive | Colab's disk disappears |
| 14 | report | the tables to paste back |

**Why local disk.** Drive is a network filesystem. Thousands of small image
reads through it are slow and drop out mid-epoch, which looks like a training
bug. The archive is copied to `/content` once and training reads from there.

## Configuration

Chosen for comparability with AV-7, not for novelty.

| setting | value | why |
|---|---|---|
| base | `yolov8n.pt` | same family and size class as the AV baseline |
| imgsz | 640 | what the server runs; training larger would flatter the metrics |
| epochs | 100, patience 20 | |
| batch | auto | fits whatever GPU Colab gives you |
| save_period | 10 | a disconnect does not lose the whole run |
| seed | 42, deterministic | reruns reproduce |
| augmentation | Ultralytics defaults, `flipud=0` | a clean baseline first; an upside-down staircase is not a real scene |

Stage 8 refuses to continue unless the classes are exactly
`person, chair, table, door, stairs_up, dustbin, stairs_down`, in that order.

## Output

Everything lands in `MyDrive/NEXORA/training/AV8/<experiment>/`: `best.pt`,
`last.pt`, periodic `epoch*.pt`, `results.csv`, `results.png`, the confusion
matrix, the PR/P/R/F1 curves, `args.yaml`, the generated `data.yaml`, the ONNX
export, `metadata.json` (with SHA-256 of both models) and `report.md`.

## What the notebook will not do

- **It does not promote AV-8.** It writes `status: CANDIDATE`.
- **It does not touch a test set.** `assistive_test_v1` does not exist, so this
  cycle produces validation numbers only.
- **It does not measure the real system.** `yolo val` scores raw weights; it
  never loads the server, its confidence gates or the fusion step.
- **It does not enable a descending-stairs alert.** `stairs_down` stays
  EXPERIMENTAL: 60 training and 5 validation boxes cannot validate a hazard class.
- **It trains only the 7 classes in the dataset.** AV-8 cannot detect cars,
  buses, bicycles, crosswalks, curbs, elevators or escalators. Those are AV-9
  work and need labelled data first.

## After Colab: the fusion gate

Download `best.pt` to `models/av8_candidate.pt`, then:

```bash
python scripts/evaluate.py --weights models/av7_candidate.pt --data datasets/av7_split/data.yaml --tag av7 --limit 0
```

```bash
CUSTOM_OBJECT_MODEL_PATH=models/av8_candidate.pt python scripts/evaluate.py --weights models/av8_candidate.pt --data datasets/av7_split/data.yaml --tag av8 --limit 0
```

```bash
python scripts/evaluate.py --compare runs/eval/av7.json runs/eval/av8.json
```

```bash
python scripts/register_model.py models/av8_candidate.pt --family assistive --status candidate --dataset-id assistive_av7 --metrics runs/eval/av8.json
```

## Promotion rule

AV-8 replaces AV-7 only if **COCO + AV-8** beats **COCO + AV-7** on fused recall
without an unacceptable precision or latency cost, and no safety class gets
worse. One improved metric is not evidence. A model that detects less is not a
better model.

## If AV-8 is not better

Change one thing per experiment and keep the experiment id. In the order the
data suggests:

1. **Class imbalance.** person has 2533 training boxes; table 75, stairs_down 60.
2. **Too little data.** 1685 training images over 7 classes.
3. **Resolution.** 832 is testable, but costs CPU latency in the browser.
4. **Label quality.** Worth an audit pass before another run.
5. **Capacity.** `yolov8s`, weighed against download size on a phone.
