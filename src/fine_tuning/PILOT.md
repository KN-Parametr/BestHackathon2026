# YOLO11s hard-negative pilot

The experiment used the binary EVdet checkpoint
`models/trained/yolo11s-q8rlrb9r/weights/best.pt` and ran on a
GeForce RTX 4050 Laptop GPU in the repository's trainer container
(Ultralytics 8.4.224, PyTorch 2.15.0+cu132). It was configured for up to
12 epochs with AdamW, initial LR 0.0003, batch size 8, 640 px, AMP,
mosaic probability 0.25, patience 5 and seed 42.

## Data

Two new Commons videos were downloaded and decoded. Kranj supplied training
candidates and the Cologne night recording was assigned to validation.

- Daytime dashcam footage by Renato Lozinšek, CC BY 3.0. [Driving through Kranj](https://commons.wikimedia.org/wiki/File:On_the_Road-_Driving_through_Kranj.webm)
- Night traffic by Maximilian Schönherr, CC BY-SA 4.0. [Cars Passing by at Night](https://commons.wikimedia.org/wiki/File:Cars_Passing_by_at_Night.webm)

Five recordings yielded 1,521 sampled frames. Of 495 frames with an emergency
candidate above the mining threshold, 2 passed automatic consensus, 281 were
queued for review, and 212 were dropped by near-duplicate or per-track limits.
Six further frames were visually verified and admitted. The eight additions
contain 17 ordinary-vehicle annotations. The staged training set contains
1,617 images, 2,048 ordinary objects and 2,031 emergency objects.
The held-out EVdet validation and test splits contain 2,807 and 1,316 images.

The added data represents a small daytime sample. There was no matched
control run with the same fine-tuning settings on EVdet alone, so any
difference from the original checkpoint combines additional training and the
effect of the mined frames.

## Results

Early stopping ended training after nine epochs. Ultralytics selected epoch
four as the best checkpoint. Both models used the same EVdet data, confidence
0.50 and IoU 0.50 for the operating-point metrics below. mAP summarizes
both classes over a confidence sweep.

| Split | Model | Emergency precision | Emergency recall | Emergency F1 | FP | FN | Ordinary FPR | mAP50 | mAP50–95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| val | baseline | 51.21% | 64.30% | 0.570 | 1210 | 705 | 4.85% | 0.491 | 0.344 |
| val | fine-tuned | 54.49% | 65.47% | 0.595 | 1080 | 682 | 4.20% | 0.528 | 0.366 |
| test | baseline | 53.77% | 66.31% | 0.594 | 540 | 319 | 4.49% | 0.514 | 0.360 |
| test | fine-tuned | 59.39% | 67.79% | 0.633 | 439 | 305 | 3.64% | 0.543 | 0.382 |

The checkpoint passed the preselected gate on validation and test. Test
false positives fell by 18.7%, and emergency recall increased by 1.48
percentage points. The existing deployment configuration still points to
the original model.

## Held-out videos

Dunedin, Toronto Police and Toronto Fire account for 27.74 seconds of footage.
The track audit labels the target at peak confidence from each emitted
emergency track. Partial boxes on an identifiable emergency vehicle count as
emergency targets here. The EVdet metrics separately require an IoU match.
The lower bound counts only clear false tracks. The upper bound also counts
ambiguous tracks as false. These intervals describe label ambiguity in this
sample and overlap. Short clips and fragmented IDs make the rates unstable.

| Model | Clear false tracks | Ambiguous tracks | False alarms/min, bounded |
| --- | ---: | ---: | ---: |
| baseline | 34 | 40 | 73.5–160.0 |
| fine-tuned | 19 | 21 | 41.1–86.5 |

## Local artifacts

- [Machine-readable report and confusion matrices](runs/pilot/report.json)
- [Fine-tuned checkpoint](runs/pilot/training/weights/best.pt)
- [Training configuration](runs/pilot/training/args.yaml) and [curves](runs/pilot/training/results.png)
- [Automatic annotation quality](runs/pilot/annotation_quality.json)
- [Audited track classifications](runs/pilot/video_audit.json)
- Side-by-side video, baseline left and fine-tuned right
  - [Dunedin](runs/pilot/evaluation/dunedin.mp4)
  - [Toronto Police](runs/pilot/evaluation/police-toronto.mp4)
  - [Toronto Fire](runs/pilot/evaluation/fire-toronto.mp4)
