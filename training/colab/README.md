# AV-8 training package (Google Colab GPU)

Trains `assistive-av8`, a candidate replacement for the AV-7 obstacle detector.

**AV-7 stays the baseline.** Nothing here overwrites `models/av_obstacle.pt`,
`models/av7_candidate.pt`, `models/av6_640_candidate.pt`, the datasets or any
existing evaluation output.

| file | what it is |
|---|---|
| `train_assistive_av8.ipynb` | the Colab notebook, runs top to bottom |
| `av7_split_manifest.json` | dataset identity, counts, per-file MD5, provenance |
| `../../datasets/av7_split.zip` | the archive you upload (546 MB) |

## What this cycle is trying to fix

The deployed stack is COCO + AV-7 + fusion, measured at **precision 0.537,
recall 0.297**. Seven obstacles in ten are missed. Recall is the target;
precision must not collapse to buy it.

## Upload to Google Drive

Create `MyDrive/AssistiveVision/` and put two files in it:

| from this machine | to Drive |
|---|---|
| `datasets/av7_split.zip` | `AssistiveVision/datasets/av7_split.zip` |
| `models/av7_candidate.pt` | `AssistiveVision/models/av7_candidate.pt` |

The notebook creates `models/`, `runs/`, `exports/` and `reports/` itself.

`av7_candidate.pt` is only read, for the side-by-side comparison. Without it the
notebook still trains, but prints a warning and gives you no AV-7 column.

## Run

1. Open `train_assistive_av8.ipynb` in Colab (File > Upload notebook).
2. **Runtime > Change runtime type > T4 GPU.** The notebook stops if there is no
   GPU; it will not quietly train on the CPU.
3. Run all cells. Roughly 1 to 2 hours on a T4 at 640 px for 100 epochs, less if
   early stopping fires (patience 20).
4. Keep the tab alive. Everything worth keeping is copied to Drive at the end,
   but a disconnect mid-training loses the run.

## Configuration

Chosen for comparability with AV-7, not for novelty.

| setting | value | why |
|---|---|---|
| base | `yolov8n.pt` | same family and size class as the AV baseline |
| imgsz | 640 | what the server runs; training larger would flatter the metrics |
| epochs | 100, patience 20 | |
| batch | auto | fits whatever GPU Colab gives you |
| seed | 42, deterministic | reruns reproduce |
| `flipud` | 0 | an upside-down staircase is not a real scene |
| `fliplr` | 0.5, `degrees` 5, `scale` 0.5 | plausible camera variation only |

The notebook refuses to run if the dataset's class order is not
`person, chair, table, door, stairs_up, dustbin, stairs_down`.

## What the notebook will not do

- **It does not promote AV-8.** It writes `status: CANDIDATE`.
- **It does not touch the test set.** `assistive_test_v1` does not exist yet
  (designed in `docs/DATASET_STATUS.md`), so there is no independent test
  number this cycle, only validation.
- **It does not measure the real system.** `yolo val` scores raw weights; it
  never loads the server, its confidence gates or the fusion step. The fusion
  gate runs on the project machine.

## After Colab: the fusion gate

Download `best.pt` from `AssistiveVision/models/assistive-av8/<experiment>/` to
`models/av8_candidate.pt`, then:

```bash
python scripts/evaluate.py --weights models/av7_candidate.pt --data datasets/av7_split/data.yaml --tag av7 --limit 0
```

```bash
CUSTOM_OBJECT_MODEL_PATH=models/av8_candidate.pt python scripts/evaluate.py --weights models/av8_candidate.pt --data datasets/av7_split/data.yaml --tag av8 --limit 0
```

```bash
python scripts/evaluate.py --compare runs/eval/av7.json runs/eval/av8.json
```

`CUSTOM_OBJECT_MODEL_PATH` is what swaps the assistive provider inside the
running pipeline, so Track B measures COCO + AV-8 + fusion. No code change.

Register it, still as a candidate:

```bash
python scripts/register_model.py models/av8_candidate.pt --family assistive --status candidate --dataset-id assistive_av7 --metrics runs/eval/av8.json
```

## Promotion rule

AV-8 replaces AV-7 only if **COCO + AV-8** beats **COCO + AV-7** on fused recall
without an unacceptable precision or latency cost, and no safety class gets
worse. One improved metric is not evidence.

A model that detects less is not a better model. If overall precision rises
while person, stairs or door recall falls, that is a regression wearing a
flattering number.

`stairs_down` stays **EXPERIMENTAL** whatever this run reports: 60 training and
5 validation boxes cannot validate a hazard class, and augmenting the same few
frames does not create new evidence.

## If AV-8 is not better

Do not retrain at random. The likely causes, in the order the data suggests:

1. **Class imbalance.** person has 2533 training boxes; table has 75,
   stairs_down 60. The rare classes are starved.
2. **Too little data.** 1685 training images over 7 classes.
3. **Resolution.** 640 may lose small or distant obstacles; 832 is testable but
   costs CPU latency in the browser.
4. **Label quality.** Worth an audit pass before another training run.
5. **Capacity.** `yolov8s` instead of `yolov8n`, weighed against model download
   size on a phone.

Change one thing per experiment and keep the experiment ID.
