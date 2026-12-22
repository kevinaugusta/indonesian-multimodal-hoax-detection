# Model Card: DL-B2 Multimodal Hoax Classifier (Indonesian politics)

## Model details

| | |
|---|---|
| Task | Binary classification of an image–text pair: `hoax` (0) or `real` (1) |
| Architecture | Frozen IndoBERT (`indobenchmark/indobert-base-p1`, pinned revision `c2cd0b5`) text features (768-d) + frozen ResNet-18 ImageNet features (512-d) + standardised CLIP image–text cosine (1-d). The text and image features each pass through Linear → LayerNorm → ReLU (128-d), then go into a concat + MLP head (dropout 0.5) → 2 logits |
| Text input | Cleaned headline + article body + OCR text from the image (max 256 tokens, up to 96 reserved for OCR) |
| Image input | Template-cropped image, RGB letterbox 224 × 224, ImageNet normalisation |
| Trainable parameters | Projection layers and head only (checkpoint ≈ 0.8 MB) |
| Training | AdamW (lr 1e-3, weight decay 1e-4), class-weighted cross-entropy, batch 32, up to 25 epochs, early-stopping patience 5 (best epoch 10), seed 42 |
| Decision threshold | P(hoax) ≥ 0.5 |
| Selection | Highest validation macro-F1 among the R2 candidates. The test set was used only after selection |
| Version | `R2_title_body_OCR/DL-B2`, checkpoint SHA-256 `dea6fc8d…09b0e2e3` |
| Weights | [huggingface.co/AntoniusJeffri/indonesian-multimodal-hoax-detection](https://huggingface.co/AntoniusJeffri/indonesian-multimodal-hoax-detection) |
| Developed by | IS794 Deep Learning, Group 08 (Information Systems Study Program), 2026 |

## Intended use

- **Intended:** research and teaching on multimodal misinformation detection. As a *triage aid* it
  ranks Indonesian political posts for human fact-checkers to review first.
- **Not intended:** deciding automatically whether content is true, removing content or taking
  action against accounts, or labelling people or media outlets. Also not intended for non-political
  topics, other languages, or video and audio content.

## Training data

3,341 image–text pairs (train 2,436 / validation 484 / test 421) selected after quality control,
deduplication and a topic/language filter. Hoax items are fact-checked claims, often with archived
social-media evidence (Facebook, Instagram, TikTok, YouTube, X). Real items are political news. Labels
come from the collection source, not from new annotation.

The split is **grouped**: records that share an event, a near-identical image (pHash / embedding
cosine), a claim, the same OCR text or the same title fall into one of 2,954 groups. Each group sits
entirely in train, validation or test (`StratifiedGroupKFold`, stratified by label).

## Evaluation

| Set | n | Macro-F1 (95% CI) | Hoax recall | Real recall | Missed hoax | False alarm |
|---|---|---|---|---|---|---|
| Validation | 484 | 0.969 | 0.982 | 0.959 | 4 | 11 |
| Test (grouped) | 421 | 0.974 (0.957–0.988) | 0.974 | 0.974 | 5 | 6 |
| Deploy (audited) | 241 | 0.962 (0.936–0.983) | 0.951 | 0.980 | 7 | 2 |
| Event-novel hold-out, event-linked items (5 folds pooled) | 341 | 0.816 | 0.795 | 0.929 | – | – |

The deploy set holds 502 newly collected pairs. Only the 241 pairs that passed the input-quality and
train-overlap audit count towards the metrics. CIs are bootstrap percentiles (5,000 resamples, seed 42).

## Limitations and risks

- **Novel events.** Performance drops sharply for claims about events that were not in training
  (macro-F1 about 0.82, about 1 in 5 hoaxes missed). Real-world use would see this case most often.
- **Source and style shortcuts.** Labels follow the collection source, and hoax images often come from
  fact-check archives. Template crop removes known frames, but stamps inside the image were kept
  (`preserve_internal_stamps: true`). The model may partly learn *where an item came from* rather than
  *whether it is true*.
- **Text dominance.** The text-only IndoBERT model is statistically indistinguishable from the fusion
  model, so the image branch adds little. Image-only manipulations with neutral text are likely
  to be missed.
- **OCR dependence.** Blurry images (Laplacian variance < 30) skip OCR. OCR errors in slang or
  mixed-language text pass straight into the text features.
- **Small, time-bound data.** The data covers a few thousand pairs from one period of Indonesian
  politics. New narratives, actors and platforms will drift away from it.
- **Class balance.** The deploy set is hoax-heavy (143 hoax / 98 real), and real-world prevalence differs.
  Re-check precision before using the model on live feeds.

## Ethical considerations

Political misinformation labels are sensitive. A false "hoax" flag on legitimate reporting can harm
journalists and suppress speech. A missed hoax lets a false claim spread. Keep a human in the loop,
show the model score instead of a verdict, and log decisions for audit. The dataset contains
third-party text and images and is not redistributed in this repository.

## How to reproduce

See the [README](README.md#run-it). `contract.json` next to each checkpoint records the full
configuration, the encoder revisions and the weight hashes.
