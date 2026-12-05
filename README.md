# voiceclassifier

Voice (speaker) classification with PyTorch, designed to sit behind a speech-recognition tool that matches voices to a database of users.

- Train on `{user: [audio files]}`, classify a new recording, get the matching user back.
- Accepts mixed audio formats and recordings of any length.
- Update or extend an existing model with new users instead of retraining from scratch.
- Rejects voices that are not in the database ("unknown speaker").
- Runs on CPU, one GPU, or several GPUs.

Everything lives in one file, `classifier.py`.

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.9+, `torch>=2.3`, `torchaudio`, `numpy`. Recommended: `soundfile`, and an `ffmpeg` binary on your `PATH` (needed for mp3, m4a, aac, opus, webm, amr and similar formats when libsndfile cannot decode them).

For GPU training, install the CUDA build of PyTorch that matches your driver (see pytorch.org).

## Quick start

```python
import classifier

# 1. Collect training audio: either build the dict yourself...
data = {
    "alice": ["alice/a1.wav", "alice/a2.mp3", "alice/a3.m4a"],
    "bob":   ["bob/b1.flac", "bob/b2.ogg", "bob/b3.wav"],
}
# ...or scan a folder laid out as  voices/<user>/<audio files>
data = classifier.scan_directory("voices/")

# 2. Train
result = classifier.train(data, output_dir="models", model_name="users_v1",
                        use_gpu=True, epochs=30)
print(result.model_path)        # models/users_v1.pt
print(result.test_accuracy)     # accuracy on held-out files (None if too little data)

# 3. Classify
out = classifier.classify(result.model_path, "incoming.m4a", min_similarity=0.5)
print(out.label)                # "alice", or "unknown" if rejected
print(out.confidence, out.similarity, out.top_k)
```

## Training

```python
classifier.train(data, output_dir="voice_models", model_name=None, *, use_gpu=True, ...)
```

`data` maps class names (users) to lists of audio file paths. At least two classes are required. Unreadable files are skipped and reported in `result.skipped_files`; a class with no readable files raises an error.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `output_dir`, `model_name` | `"voice_models"`, timestamp | Saves `<output_dir>/<model_name>.pt` and a `.json` summary |
| `use_gpu` | `True` | `False` = CPU only. `True` = discover and use every CUDA GPU, else Apple MPS, else CPU |
| `gpu_ids` | `None` | Restrict to specific CUDA indices, e.g. `[0, 2]` |
| `epochs` | `30` | Training epochs |
| `batch_size` | `32` | Total batch size (split across GPUs; raised to at least 2 per GPU) |
| `learning_rate`, `weight_decay` | `1e-3`, `2e-5` | AdamW settings (one-cycle cosine schedule) |
| `segment_seconds` | `3.0` | Length of random training crops |
| `crops_per_file` | `8` | Random crops drawn from each file per epoch. Raise for few or long recordings |
| `val_split`, `test_split` | `0.15`, `0.15` | Fraction of each class's **files** held out for validation and test |
| `augment` | `True` | Additive noise (SpecAugment is always on while training) |
| `balance_classes` | `True` | Sample classes evenly regardless of how many files each has |
| `pretrained_model` | `None` | Start from an existing model (see below) |
| `keep_old_classes` | `False` | Keep pretrained classes that are absent from `data` |
| `backbone_lr_scale` | `0.2` | Encoder learning-rate multiplier when fine-tuning |
| `freeze_backbone_epochs` | `0` | Train only the classifier for the first N epochs when fine-tuning |
| `audio_config`, `model_config` | defaults | `AudioConfig` / `ModelConfig` overrides (ignored with `pretrained_model`) |
| `mixed_precision` | `True` | fp16 autocast on CUDA |
| `cache_audio` | `True` | Keep decoded audio in RAM. Disable for very large datasets |
| `num_workers` | `0` | DataLoader workers (keep `cache_audio=True` if you use them) |
| `early_stopping_patience` | `None` | Stop after N evaluations without improvement |
| `eval_every` | `1` | Validate every N epochs |
| `seed` | `42` | Random seed |
| `verbose` | `True` | Log progress |
| `on_epoch_end` | `None` | Callback receiving each epoch's metrics dict |

### Result

`train` returns a `TrainingResult` (call `.to_dict()` for a plain dict):

`model_path`, `metadata_path`, `classes`, `num_parameters`, `test_accuracy`, `val_accuracy`, `train_accuracy`, `best_epoch`, `epochs_run`, `per_class_test_accuracy`, `confusion_matrix`, `history` (per-epoch metrics), `devices`, `split_sizes`, `skipped_files`, `new_classes`, `pretrained_from`, `training_seconds`.

The best epoch (by validation accuracy, or training loss when there is no validation set) is the one that gets saved.

### Small datasets

Train, validation and test sets are split by file, never by crop, so there is no leakage. A class needs at least 3 files to contribute to validation and test; classes with fewer are used for training only. If no class has enough files, `val_accuracy` and `test_accuracy` are `None`. The more distinct recordings per user, and the more varied (different days, microphones, rooms), the better the model generalises.

## Classifying

```python
out = classifier.classify(model_path, audio, top_k=3,
                        min_confidence=None, min_similarity=None,
                        unknown_label="unknown", use_gpu=False)
```

`audio` is a file path, or `(samples, sample_rate)` with samples as a numpy array or tensor shaped `[N]`, `[channels, N]` or `[N, channels]`.

The returned `Classification` has:

| Field | Meaning |
|---|---|
| `label` | The decision: the user, or `unknown_label` if rejected |
| `best_guess` | The closest user even if rejected |
| `confidence` | Softmax probability of `best_guess` |
| `similarity` | Cosine similarity (-1 to 1) between this voice and the best-guess user's average voice |
| `is_unknown` | `True` if a threshold rejected it |
| `top_k` | `[(user, probability), ...]` |
| `duration_seconds` | Length of audio analysed (after silence trimming) |

### Unknown speakers

A closed-set classifier always picks *someone*. To reject voices that are not in your database, set `min_similarity` (usually the more reliable one) and/or `min_confidence`. There is no universal value: collect recordings of enrolled users and of strangers, look at the `similarity` distributions, and choose a threshold that gives the false-accept / false-reject trade-off you need.

### Repeated calls

`classify` caches the loaded model (keyed by path, modification time and device), so calling it in a loop is cheap. For explicit control:

```python
clf = classifier.load_model("models/users_v1.pt", use_gpu=False)
clf.classify("a.wav")
clf.classify_batch(["a.wav", "b.mp3"])   # a failed clip yields its exception
clf.embed("a.wav")                       # L2-normalised voice embedding (192-d)
clf.verify("a.wav", "b.wav")             # cosine similarity of two recordings
classifier.clear_model_cache()
```

If a model file is overwritten, the next call reloads it automatically.

## Updating or extending a model

```python
result2 = classifier.train(
    new_data,                                  # e.g. new users plus a few clips of existing ones
    output_dir="models", model_name="users_v2",
    pretrained_model="models/users_v1.pt",
    freeze_backbone_epochs=2,                  # optional: settle the new classifier rows first
)
print(result2.new_classes)
```

- Architecture and audio settings come from the pretrained model.
- Classes with the same name keep their learned classifier row; new names get new rows.
- By default the new model's classes are exactly the keys of `data`, and a warning lists any pretrained classes that were dropped. Pass `keep_old_classes=True` to retain them.
- Training only on new users makes the model forget old ones. Include some recordings of existing users in `data` whenever you can.

## Audio handling

Every file goes through the same preprocessing in training and inference (`classifier.load_audio`):

1. Decode with soundfile, then torchaudio, then ffmpeg (first one that works).
2. Mix to mono, resample to 16 kHz, remove DC offset, peak-normalise.
3. Trim leading and trailing silence (settings in `AudioConfig`; it never shortens audio below 0.5 s).
4. 80-band log-mel features with per-utterance mean normalisation, computed on the GPU as part of the model.

Variable lengths are handled by the model itself: training uses random fixed-length crops (clips shorter than `segment_seconds` are repeat-padded), and inference embeds the whole clip. Clips shorter than 0.5 s are repeat-padded; clips longer than 30 s are split into windows whose embeddings are averaged.

## Other functions

| Function | Purpose |
|---|---|
| `scan_directory(root)` | Build the `data` dict from `root/<user>/*.<audio>` |
| `evaluate(model_path, data)` | Accuracy, per-class accuracy and confusion matrix on labelled files |
| `model_info(model_path)` | Classes, configs, parameter count and training summary without building the network |
| `available_devices()` | List CPU, CUDA GPUs and MPS |
| `discover_devices(use_gpu, gpu_ids)` | The device resolution used by `train` |

## Command line

```bash
python classifier.py devices
python classifier.py train --data-dir voices/ --out models --name users_v1 --epochs 30
python classifier.py train --manifest data.json --cpu          # manifest = {"user": ["path", ...]}
python classifier.py train --data-dir new_voices/ --pretrained models/users_v1.pt --name users_v2
python classifier.py classify --model models/users_v1.pt a.wav b.mp3 --min-similarity 0.5
python classifier.py info --model models/users_v1.pt
```

`train` also accepts `--batch-size`, `--lr`, `--gpu-ids` and `--keep-old-classes`; `classify` accepts `--top-k`, `--min-confidence` and `--gpu`.

## Saved model files

- `<name>.pt`: weights, class list, audio and model settings, per-class centroids, training summary. Written atomically, so a running service never sees a half-written file. It is loaded with `torch.load(..., weights_only=True)`, so loading a model does not execute arbitrary code.
- `<name>.json`: the `TrainingResult` as readable JSON, including the per-epoch history.

## How it works

- **Encoder:** an ECAPA-TDNN-style network (Res2Net blocks with squeeze-excitation, multi-layer feature aggregation, attentive statistics pooling), about 2M parameters, producing a 192-d embedding. Attentive statistics pooling reduces any number of frames to a fixed-size vector, which is what makes arbitrary-length audio work.
- **Classifier:** cosine classifier trained with an additive angular margin (AAM-softmax), the standard loss for speaker identification. The margin is ramped up over the first 20% of epochs.
- **Centroids:** after training, each user's average embedding over all of their files is stored in the model and used for the `similarity` score.

## Limitations

- This is closed-set identification with an open-set rejection threshold. It is not a replacement for a large pretrained speaker-verification model; with very few or very uniform recordings per user, expect weaker results.
- Multi-GPU uses `DataParallel` (simple, not the fastest). Keep the per-GPU batch size at 2 or more.
- Tested on CPU with synthetic multi-format audio; the CUDA and multi-GPU paths have not been exercised on real hardware.
- Thresholds for unknown-speaker rejection must be calibrated on your own data.