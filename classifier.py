"""
classifier - voice / speaker classification with PyTorch
=======================================================

A self-contained module for recognising *who is speaking*, built to sit behind
a speech-recognition tool that matches voices to a database of users.

Primary API
-----------
    train(data, ...)            -> TrainingResult   (.model_path, .test_accuracy, ...)
    classify(model_path, audio) -> Classification   (.label, .confidence, ...)

Supporting API
--------------
    load_model / Classifier     keep a model in memory for repeated calls
    Classifier.embed / verify   voice embeddings and 1:1 voice comparison
    evaluate                    accuracy of a saved model on a labelled dict
    model_info                  inspect a saved model without building it
    scan_directory              build the `data` dict from  root/<user>/*.wav
    available_devices           list CPU / GPUs that PyTorch can see
    load_audio                  the preprocessing used by everything above

Design notes
------------
* Model: ECAPA-TDNN-style encoder (Res2Net + squeeze-excitation blocks,
  multi-layer feature aggregation, attentive statistics pooling) feeding an
  additive-angular-margin (AAM) cosine classifier.  Attentive statistics
  pooling collapses any number of frames into a fixed-size vector, so audio of
  any length can be processed.
* Variable length audio: training draws fixed-length random crops (short clips
  are repeat-padded); inference embeds the whole utterance (very long audio is
  split into windows and the embeddings are length-weighted averaged).
* Input formats: anything libsndfile, torchaudio or ffmpeg can decode (wav,
  flac, ogg, opus, mp3, m4a, aac, webm, amr, ...). Audio is mixed to mono,
  resampled, DC-removed, peak-normalised and (optionally) silence-trimmed.
  In-memory audio can be passed as `(array, sample_rate)`.
* Open-set matching: a voice that is not in the database should be rejected,
  not forced onto the nearest user.  `classify` returns both a softmax
  `confidence` and a cosine `similarity` to the class centroid, and accepts
  `min_confidence` / `min_similarity` thresholds that yield "unknown".
* Updating a model: pass `pretrained_model=` to `train` to start from an
  existing model's weights.  Classes with the same name inherit their
  classifier row, brand-new classes get fresh rows.
* Multi-GPU: `use_gpu=True` discovers every CUDA GPU and uses DataParallel
  (falls back to Apple MPS, then CPU).  Mixed precision is used on CUDA.

Requirements: torch>=2.3, torchaudio, numpy.  Optional but recommended:
soundfile (fast decoding) and an `ffmpeg` binary on PATH (mp3/m4a/etc.
fallback).

Quick start
-----------
    import classifier

    data = classifier.scan_directory("voices/")       # voices/<user>/*.wav|mp3|...
    res = classifier.train(data, output_dir="models", epochs=30, use_gpu=True)
    print(res.model_path, res.test_accuracy)

    out = classifier.classify(res.model_path, "unknown_clip.m4a",
                            min_similarity=0.5)
    print(out.label, out.confidence, out.similarity)

    # add users later without starting from scratch
    res2 = classifier.train(new_data, output_dir="models",
                          pretrained_model=res.model_path)
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import warnings
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

__all__ = [
    "AudioConfig",
    "ModelConfig",
    "TrainingResult",
    "Classification",
    "Classifier",
    "train",
    "classify",
    "evaluate",
    "model_info",
    "load_model",
    "clear_model_cache",
    "load_audio",
    "scan_directory",
    "available_devices",
    "discover_devices",
    "AUDIO_EXTENSIONS",
]

__version__ = "1.0.0"
FORMAT_VERSION = 1

log = logging.getLogger("voiceclassifier")

AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".oga",
    ".opus",
    ".m4a",
    ".mp4",
    ".aac",
    ".wma",
    ".webm",
    ".amr",
    ".aiff",
    ".aif",
    ".caf",
}

AudioInput = Union[str, "os.PathLike[str]", tuple]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class AudioConfig:
    """Preprocessing / feature settings. Saved inside every model."""

    sample_rate: int = 16000
    n_mels: int = 80
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    f_min: float = 20.0
    f_max: float = 7600.0
    trim_silence: bool = True
    trim_top_db: float = 35.0


@dataclass
class ModelConfig:
    """Architecture / loss settings. Saved inside every model."""

    channels: int = 256  # width of the TDNN blocks (divisible by res2_scale)
    emb_dim: int = 192  # size of the voice embedding
    res2_scale: int = 4
    margin: float = 0.2  # AAM-softmax angular margin (training only)
    logit_scale: float = 30.0  # AAM-softmax scale


@dataclass
class TrainingResult:
    model_path: str
    metadata_path: str
    classes: list
    num_parameters: int
    test_accuracy: Optional[float]
    val_accuracy: Optional[float]
    train_accuracy: float
    best_epoch: int
    epochs_run: int
    per_class_test_accuracy: dict
    confusion_matrix: Optional[list]
    history: list
    devices: list
    split_sizes: dict
    skipped_files: dict
    new_classes: list
    pretrained_from: Optional[str]
    training_seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Classification:
    label: str  # decision ("unknown" if rejected)
    confidence: float  # softmax probability of best_guess
    similarity: float  # cosine to best_guess class centroid
    best_guess: str  # argmax class, even if rejected
    is_unknown: bool
    top_k: list  # [(class, probability), ...]
    duration_seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Devices
# --------------------------------------------------------------------------- #
def available_devices() -> list:
    """Describe the compute devices PyTorch can use on this machine."""
    out = [{"device": "cpu", "name": "CPU", "kind": "cpu"}]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out.append(
                {
                    "device": f"cuda:{i}",
                    "name": p.name,
                    "kind": "cuda",
                    "memory_gb": round(p.total_memory / 2**30, 1),
                }
            )
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        out.append({"device": "mps", "name": "Apple GPU", "kind": "mps"})
    return out


def discover_devices(
    use_gpu: bool = True, gpu_ids: Optional[Sequence[int]] = None
) -> list:
    """Resolve the device list. CPU if `use_gpu` is False or no GPU exists."""
    cpu = torch.device("cpu")
    if not use_gpu:
        return [cpu]
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        ids = list(range(n)) if gpu_ids is None else [int(i) for i in gpu_ids]
        ids = list(dict.fromkeys(ids))
        if not ids:
            raise ValueError("gpu_ids is empty")
        bad = [i for i in ids if not 0 <= i < n]
        if bad:
            raise ValueError(f"gpu_ids {bad} not available; found {n} CUDA device(s)")
        return [torch.device("cuda", i) for i in ids]
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return [torch.device("mps")]
    log.warning("use_gpu=True but no GPU was found; falling back to CPU")
    return [cpu]


def _autocast(device_type: str, enabled: bool):
    if enabled and device_type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _no_autocast(device_type: str):
    if device_type in ("cuda", "cpu"):
        return torch.autocast(device_type, enabled=False)
    return nullcontext()


# --------------------------------------------------------------------------- #
# Audio loading / preprocessing
# --------------------------------------------------------------------------- #
def _decode_soundfile(path: str):
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)  # [N, C]
    return torch.from_numpy(data.mean(axis=1)), sr


def _decode_torchaudio(path: str):
    wav, sr = torchaudio.load(path)  # [C, N]
    return wav.float().mean(dim=0), sr


def _decode_ffmpeg(path: str, target_sr: int):
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg not found on PATH")
    cmd = [
        exe,
        "-v",
        "error",
        "-nostdin",
        "-i",
        path,
        "-vn",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            proc.stderr.decode("utf-8", "replace").strip() or "ffmpeg failed"
        )
    return (
        torch.from_numpy(np.frombuffer(proc.stdout, dtype=np.float32).copy()),
        target_sr,
    )


def _decode_file(path: str, target_sr: int):
    errors = []
    for name, fn in (
        ("soundfile", _decode_soundfile),
        ("torchaudio", _decode_torchaudio),
        ("ffmpeg", lambda p: _decode_ffmpeg(p, target_sr)),
    ):
        try:
            wav, sr = fn(path)
            if wav.numel() > 0:
                return wav, sr
            errors.append(f"{name}: empty audio")
        except Exception as exc:  # decoder missing / unsupported format
            errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:120]}")
    raise RuntimeError(f"could not decode '{path}' ({'; '.join(errors)})")


def _to_mono_tensor(arr) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(arr) if not torch.is_tensor(arr) else arr).float()
    if t.ndim == 2:  # channels = the smaller axis
        t = t.mean(dim=0 if t.shape[0] <= t.shape[1] else 1)
    elif t.ndim != 1:
        raise ValueError(f"unsupported audio array shape {tuple(t.shape)}")
    return t


def _trim_silence(wav: torch.Tensor, sr: int, top_db: float) -> torch.Tensor:
    frame, hop = int(0.025 * sr), int(0.010 * sr)
    if wav.numel() < frame * 4:
        return wav
    rms = wav.unfold(0, frame, hop).pow(2).mean(dim=1).sqrt()
    ref = rms.max()
    if ref <= 0:
        return wav
    db = 20 * torch.log10(rms.clamp_min(1e-10) / ref)
    idx = torch.nonzero(db > -top_db).flatten()
    if idx.numel() == 0:
        return wav
    margin = int(0.1 * sr)
    start = max(0, int(idx[0]) * hop - margin)
    end = min(wav.numel(), int(idx[-1]) * hop + frame + margin)
    out = wav[start:end]
    return out if out.numel() >= int(0.5 * sr) else wav


def load_audio(
    audio: AudioInput,
    sample_rate: int = 16000,
    trim_silence: bool = False,
    trim_top_db: float = 35.0,
) -> torch.Tensor:
    """Decode + preprocess to a mono float32 1-D tensor at `sample_rate`.

    `audio` is a file path (any format ffmpeg/libsndfile can read) or a tuple
    `(samples, sample_rate)` where samples is a numpy array / tensor shaped
    [N] or [channels, N] / [N, channels].
    """
    if isinstance(audio, tuple):
        samples, sr = audio
        wav = _to_mono_tensor(samples)
        sr = int(sr)
    else:
        path = os.fspath(audio)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        wav, sr = _decode_file(path, sample_rate)
    if wav.numel() == 0:
        raise ValueError("audio is empty")
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    wav = torch.nan_to_num(wav.float())
    wav = wav - wav.mean()
    peak = wav.abs().max()
    if peak < 1e-5:
        raise ValueError("audio is silent")
    wav = wav / peak * 0.95
    if trim_silence:
        wav = _trim_silence(wav, sample_rate, trim_top_db)
    return wav.contiguous()


def scan_directory(
    root: Union[str, os.PathLike],
    recursive: bool = True,
    extensions: Optional[set] = None,
) -> dict:
    """Build the `data` dict from a layout like  root/<class_name>/*.<audio>."""
    exts = {e.lower() for e in (extensions or AUDIO_EXTENSIONS)}
    out = {}
    for sub in sorted(Path(root).iterdir()):
        if not sub.is_dir():
            continue
        it = sub.rglob("*") if recursive else sub.glob("*")
        files = sorted(str(p) for p in it if p.is_file() and p.suffix.lower() in exts)
        if files:
            out[sub.name] = files
    if not out:
        raise ValueError(f"no class folders with audio found under {root}")
    return out


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def _spec_augment(
    x: torch.Tensor, freq_mask: int = 10, time_mask: int = 40
) -> torch.Tensor:
    """One frequency mask and one time mask per example. x: [B, F, T]."""
    B, Fq, T = x.shape
    for dim, size, width in ((1, Fq, freq_mask), (2, T, time_mask)):
        width = min(width, max(1, size // 4))
        w = torch.randint(0, width + 1, (B,), device=x.device)
        s = (torch.rand(B, device=x.device) * (size - w).clamp_min(1)).long()
        idx = torch.arange(size, device=x.device)[None, :]
        m = (idx >= s[:, None]) & (idx < (s + w)[:, None])
        x = x.masked_fill(m[:, :, None] if dim == 1 else m[:, None, :], 0.0)
    return x


class _Frontend(nn.Module):
    """waveform [B, N] -> mean-normalised log-mel [B, n_mels, T]."""

    def __init__(self, a: AudioConfig):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=a.sample_rate,
            n_fft=a.n_fft,
            win_length=a.win_length,
            hop_length=a.hop_length,
            f_min=a.f_min,
            f_max=min(a.f_max, a.sample_rate / 2),
            n_mels=a.n_mels,
            window_fn=torch.hamming_window,
        )

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        with _no_autocast(wave.device.type):
            x = (self.mel(wave.float()) + 1e-6).log()
        x = x - x.mean(dim=-1, keepdim=True)
        if self.training:
            x = _spec_augment(x)
        return x


class _SE(nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(ch, max(ch // r, 4), 1),
            nn.ReLU(),
            nn.Conv1d(max(ch // r, 4), ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.net(x)


def _cbr(i: int, o: int, k: int = 1, d: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(i, o, k, dilation=d, padding=d * (k - 1) // 2),
        nn.ReLU(),
        nn.BatchNorm1d(o),
    )


class _Res2Block(nn.Module):
    def __init__(self, ch: int, dilation: int, scale: int, k: int = 3):
        super().__init__()
        if ch % scale:
            raise ValueError(
                f"channels ({ch}) must be divisible by res2_scale ({scale})"
            )
        w = ch // scale
        self.scale = scale
        self.pre = _cbr(ch, ch)
        self.convs = nn.ModuleList([_cbr(w, w, k, dilation) for _ in range(scale - 1)])
        self.post = _cbr(ch, ch)
        self.se = _SE(ch)

    def forward(self, x):
        parts = torch.chunk(self.pre(x), self.scale, dim=1)
        outs, prev = [parts[0]], None
        for i, conv in enumerate(self.convs, start=1):
            prev = conv(parts[i] if prev is None else parts[i] + prev)
            outs.append(prev)
        return self.se(self.post(torch.cat(outs, dim=1))) + x


class _AttnStatsPool(nn.Module):
    """Attentive statistics pooling: [B, C, T] -> [B, 2C] for any T."""

    def __init__(self, ch: int, att: int = 128):
        super().__init__()
        self.att = nn.Sequential(
            nn.Conv1d(ch * 3, att, 1), nn.ReLU(), nn.Tanh(), nn.Conv1d(att, ch, 1)
        )

    def forward(self, x):
        T = x.size(-1)
        mean = x.mean(-1, keepdim=True)
        std = x.var(-1, unbiased=False, keepdim=True).clamp_min(1e-5).sqrt()
        w = torch.softmax(
            self.att(torch.cat([x, mean.expand(-1, -1, T), std.expand(-1, -1, T)], 1)),
            dim=-1,
        )
        mu = (w * x).sum(-1)
        sd = ((w * x * x).sum(-1) - mu**2).clamp_min(1e-5).sqrt()
        return torch.cat([mu, sd], dim=1)


class VoiceEncoder(nn.Module):
    """waveform [B, N] (any N >= ~0.3 s) -> embedding [B, emb_dim]."""

    def __init__(self, a: AudioConfig, m: ModelConfig):
        super().__init__()
        ch = m.channels
        self.frontend = _Frontend(a)
        self.conv1 = _cbr(a.n_mels, ch, 5)
        self.blocks = nn.ModuleList(
            [_Res2Block(ch, d, m.res2_scale) for d in (2, 3, 4)]
        )
        self.mfa = nn.Sequential(nn.Conv1d(ch * 3, ch * 3, 1), nn.ReLU())
        self.pool = _AttnStatsPool(ch * 3)
        self.bn_pool = nn.BatchNorm1d(ch * 6)
        self.fc = nn.Linear(ch * 6, m.emb_dim)
        self.bn_emb = nn.BatchNorm1d(m.emb_dim)
        self.use_amp = False  # toggled by train(); not part of the state

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        dev = wave.device.type
        x = self.frontend(wave)
        with _autocast(dev, self.use_amp):
            x = self.conv1(x)
            x1 = self.blocks[0](x)
            x2 = self.blocks[1](x + x1)
            x3 = self.blocks[2](x + x1 + x2)
            x = self.mfa(torch.cat([x1, x2, x3], dim=1))
        with _no_autocast(dev):
            x = self.bn_emb(self.fc(self.bn_pool(self.pool(x.float()))))
        return x


class AAMSoftmax(nn.Module):
    """Cosine classifier with additive angular margin."""

    def __init__(self, emb_dim: int, n_classes: int, margin: float, scale: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, emb_dim))
        nn.init.xavier_normal_(self.weight)
        self.margin, self.scale = margin, scale

    def cosine(self, emb: torch.Tensor) -> torch.Tensor:
        return F.linear(
            F.normalize(emb.float(), dim=-1), F.normalize(self.weight, dim=-1)
        )

    def forward(self, emb: torch.Tensor, labels: torch.Tensor):
        cos = self.cosine(emb)
        m = self.margin
        if m <= 0:
            return cos * self.scale, cos
        sin = (1.0 - cos**2).clamp_min(1e-7).sqrt()
        phi = cos * math.cos(m) - sin * math.sin(m)
        phi = torch.where(
            cos > math.cos(math.pi - m), phi, cos - math.sin(math.pi - m) * m
        )
        onehot = F.one_hot(labels, cos.size(1)).bool()
        return torch.where(onehot, phi, cos) * self.scale, cos


def _build(a: AudioConfig, m: ModelConfig, n_classes: int):
    return VoiceEncoder(a, m), AAMSoftmax(m.emb_dim, n_classes, m.margin, m.logit_scale)


def _count_params(*mods: nn.Module) -> int:
    return sum(p.numel() for mod in mods for p in mod.parameters())


# --------------------------------------------------------------------------- #
# Embedding of arbitrary-length audio
# --------------------------------------------------------------------------- #
def _repeat_to(wav: torch.Tensor, n: int) -> torch.Tensor:
    if wav.numel() >= n:
        return wav
    return wav.repeat(math.ceil(n / wav.numel()))[:n]


@torch.inference_mode()
def _embed_wave(
    encoder: nn.Module,
    wav: torch.Tensor,
    device: torch.device,
    sample_rate: int,
    max_seconds: float = 30.0,
) -> torch.Tensor:
    """Length-robust, L2-normalised embedding (1-D, on CPU). Encoder must be in eval()."""
    wav = _repeat_to(wav, int(0.5 * sample_rate))
    max_n = max(int(max_seconds * sample_rate), sample_rate)
    chunks = [wav] if wav.numel() <= max_n else list(wav.split(max_n))
    if len(chunks) > 1 and chunks[-1].numel() < sample_rate:
        chunks = chunks[:-1]  # drop a negligible tail
    acc, total = None, 0
    for c in chunks:
        e = F.normalize(encoder(c[None].to(device)).float(), dim=-1)[0].cpu()
        acc = e * c.numel() if acc is None else acc + e * c.numel()
        total += c.numel()
    return F.normalize(acc / total, dim=0)


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def _read_checkpoint(path: Union[str, os.PathLike]) -> dict:
    ck = torch.load(os.fspath(path), map_location="cpu", weights_only=True)
    need = {
        "format_version",
        "encoder",
        "head",
        "classes",
        "audio_config",
        "model_config",
        "centroids",
    }
    missing = need - set(ck)
    if missing:
        raise ValueError(
            f"'{path}' is not a voiceclassifier model (missing {sorted(missing)})"
        )
    if ck["format_version"] > FORMAT_VERSION:
        raise ValueError("model was saved by a newer voiceclassifier version")
    return ck


def _save_atomic(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
class Classifier:
    """A loaded model ready for repeated inference. Obtain via `load_model`."""

    def __init__(self, ckpt: dict, device: torch.device):
        self.audio_cfg = AudioConfig(**ckpt["audio_config"])
        self.model_cfg = ModelConfig(**ckpt["model_config"])
        self.classes: list = list(ckpt["classes"])
        self.info: dict = ckpt.get("training", {})
        enc, head = _build(self.audio_cfg, self.model_cfg, len(self.classes))
        enc.load_state_dict(ckpt["encoder"])
        head.load_state_dict(ckpt["head"])
        self.device = device
        self.encoder = enc.to(device).eval()
        self.weight = F.normalize(head.weight.detach().float(), dim=-1).to(device)
        self.scale = self.model_cfg.logit_scale
        self.centroids = F.normalize(ckpt["centroids"].float(), dim=-1).to(device)

    # -- audio -> tensors --------------------------------------------------- #
    def _wave(self, audio: AudioInput) -> torch.Tensor:
        a = self.audio_cfg
        return load_audio(audio, a.sample_rate, a.trim_silence, a.trim_top_db)

    def _embed(self, wav: torch.Tensor, max_seconds: float) -> torch.Tensor:
        return _embed_wave(
            self.encoder, wav, self.device, self.audio_cfg.sample_rate, max_seconds
        )

    # -- public ------------------------------------------------------------- #
    def embed(self, audio: AudioInput, max_seconds: float = 30.0) -> torch.Tensor:
        """L2-normalised voice embedding (1-D CPU tensor of size emb_dim)."""
        return self._embed(self._wave(audio), max_seconds)

    def verify(self, audio_a: AudioInput, audio_b: AudioInput) -> float:
        """Cosine similarity of two recordings' voices, in [-1, 1]."""
        return float(torch.dot(self.embed(audio_a), self.embed(audio_b)))

    def classify(
        self,
        audio: AudioInput,
        top_k: int = 3,
        min_confidence: Optional[float] = None,
        min_similarity: Optional[float] = None,
        unknown_label: str = "unknown",
        max_seconds: float = 30.0,
    ) -> Classification:
        wav = self._wave(audio)
        emb = self._embed(wav, max_seconds).to(self.device)
        cos = self.weight @ emb
        probs = torch.softmax(cos * self.scale, dim=0)
        best = int(probs.argmax())
        conf = float(probs[best])
        sim = float(torch.dot(self.centroids[best], emb))
        unknown = (min_confidence is not None and conf < min_confidence) or (
            min_similarity is not None and sim < min_similarity
        )
        k = max(1, min(top_k, len(self.classes)))
        vals, idx = probs.topk(k)
        return Classification(
            label=unknown_label if unknown else self.classes[best],
            confidence=conf,
            similarity=sim,
            best_guess=self.classes[best],
            is_unknown=bool(unknown),
            top_k=[(self.classes[int(i)], float(v)) for v, i in zip(vals, idx)],
            duration_seconds=wav.numel() / self.audio_cfg.sample_rate,
        )

    def classify_batch(self, audios: Sequence[AudioInput], **kwargs) -> list:
        """Classify many clips; a clip that fails to decode yields the exception."""
        out = []
        for a in audios:
            try:
                out.append(self.classify(a, **kwargs))
            except Exception as exc:
                out.append(exc)
        return out


_MODEL_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()


def load_model(
    model_path: Union[str, os.PathLike],
    use_gpu: bool = False,
    gpu_id: Optional[int] = None,
    cache: bool = True,
) -> Classifier:
    """Load a saved model (cached by path + modification time + device)."""
    path = os.path.realpath(os.fspath(model_path))
    device = discover_devices(use_gpu, None if gpu_id is None else [gpu_id])[0]
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size, str(device))
    with _CACHE_LOCK:
        if cache and key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        clf = Classifier(_read_checkpoint(path), device)
        if cache:
            for k in [k for k in _MODEL_CACHE if k[0] == path]:
                del _MODEL_CACHE[k]
            _MODEL_CACHE[key] = clf
        return clf


def clear_model_cache() -> None:
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def classify(
    model_path: Union[str, os.PathLike],
    audio: AudioInput,
    *,
    top_k: int = 3,
    min_confidence: Optional[float] = None,
    min_similarity: Optional[float] = None,
    unknown_label: str = "unknown",
    use_gpu: bool = False,
    gpu_id: Optional[int] = None,
) -> Classification:
    """Classify one recording against a saved model.

    The model is cached in memory, so calling this repeatedly is cheap.
    `min_confidence` / `min_similarity` enable "unknown speaker" rejection.
    """
    clf = load_model(model_path, use_gpu=use_gpu, gpu_id=gpu_id)
    return clf.classify(
        audio,
        top_k=top_k,
        min_confidence=min_confidence,
        min_similarity=min_similarity,
        unknown_label=unknown_label,
    )


def model_info(model_path: Union[str, os.PathLike]) -> dict:
    """Metadata of a saved model without building the network."""
    ck = _read_checkpoint(model_path)
    n = (
        sum(v.numel() for v in ck["encoder"].values() if v.is_floating_point())
        + ck["head"]["weight"].numel()
    )
    return {
        "classes": list(ck["classes"]),
        "num_classes": len(ck["classes"]),
        "audio_config": ck["audio_config"],
        "model_config": ck["model_config"],
        "approx_parameters": int(n),
        "training": ck.get("training", {}),
        "created": ck.get("created"),
    }


def evaluate(
    model_path: Union[str, os.PathLike],
    data: Mapping[str, Sequence[str]],
    use_gpu: bool = False,
    gpu_id: Optional[int] = None,
) -> dict:
    """Accuracy / confusion matrix of a saved model on a labelled dict."""
    clf = load_model(model_path, use_gpu=use_gpu, gpu_id=gpu_id)
    idx = {c: i for i, c in enumerate(clf.classes)}
    cm = np.zeros((len(idx), len(idx)), dtype=int)
    errors, ignored = {}, []
    for name, files in data.items():
        if str(name) not in idx:
            ignored.append(str(name))
            continue
        for f in files:
            try:
                r = clf.classify(f, top_k=1)
                cm[idx[str(name)], idx[r.best_guess]] += 1
            except Exception as exc:
                errors[os.fspath(f)] = f"{type(exc).__name__}: {exc}"
    total = int(cm.sum())
    per = {
        c: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None)
        for c, i in idx.items()
    }
    return {
        "accuracy": float(np.trace(cm) / total) if total else None,
        "num_evaluated": total,
        "per_class_accuracy": per,
        "classes": clf.classes,
        "confusion_matrix": cm.tolist(),
        "ignored_classes": ignored,
        "errors": errors,
    }


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
class _AudioStore:
    """Decodes each file once; optionally keeps the waveforms in RAM."""

    def __init__(self, cfg: AudioConfig, cache: bool):
        self.cfg, self.cache = cfg, cache
        self._wavs: dict = {}

    def get(self, path: str) -> torch.Tensor:
        w = self._wavs.get(path)
        if w is None:
            c = self.cfg
            w = load_audio(path, c.sample_rate, c.trim_silence, c.trim_top_db)
            if self.cache:
                self._wavs[path] = w
        return w


class _CropDataset(Dataset):
    """Random fixed-length crops; short clips are repeat-padded."""

    def __init__(self, items, store: _AudioStore, seg: int, crops: int, augment: bool):
        self.items, self.store, self.seg, self.crops, self.augment = (
            items,
            store,
            seg,
            crops,
            augment,
        )

    def __len__(self):
        return len(self.items) * self.crops

    def __getitem__(self, i):
        path, y = self.items[i % len(self.items)]
        wav = self.store.get(path)
        if wav.numel() >= self.seg:
            s = int(torch.randint(0, wav.numel() - self.seg + 1, (1,)))
            wav = wav[s : s + self.seg]
        else:
            wav = _repeat_to(wav, self.seg)
        if self.augment and torch.rand(1).item() < 0.5:  # additive noise, 5-30 dB SNR
            snr = 5.0 + 25.0 * torch.rand(1).item()
            noise_pow = wav.pow(2).mean() / (10 ** (snr / 10))
            wav = wav + torch.randn_like(wav) * noise_pow.sqrt()
        return wav, y


def _split_files(paths, val_split, test_split, rng):
    paths = list(paths)
    rng.shuffle(paths)
    n = len(paths)
    if n < 3 or (val_split <= 0 and test_split <= 0):
        return paths, [], []
    n_test = max(1, round(n * test_split)) if test_split > 0 else 0
    n_val = max(1, round(n * val_split)) if val_split > 0 else 0
    while n - n_val - n_test < 1:
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        else:
            n_test -= 1
    return paths[n_val + n_test :], paths[:n_val], paths[n_val : n_val + n_test]


@torch.inference_mode()
def _evaluate_items(encoder, head, items, store, device, sr, classes) -> dict:
    encoder.eval()
    head.eval()
    C = len(classes)
    cm = np.zeros((C, C), dtype=int)
    loss = 0.0
    for path, y in items:
        emb = _embed_wave(encoder, store.get(path), device, sr)
        logits = head.cosine(emb[None].to(device)) * head.scale
        loss += float(F.cross_entropy(logits, torch.tensor([y], device=device)))
        cm[y, int(logits.argmax())] += 1
    n = max(1, int(cm.sum()))
    per = {
        c: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None)
        for i, c in enumerate(classes)
    }
    return {
        "accuracy": float(np.trace(cm) / n),
        "loss": loss / n,
        "confusion_matrix": cm,
        "per_class_accuracy": per,
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _setup_logging(verbose: bool) -> None:
    if verbose and not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(
            logging.Formatter("%(asctime)s [voiceclassifier] %(message)s", "%H:%M:%S")
        )
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False


def train(
    data: Mapping[str, Sequence[str]],
    output_dir: Union[str, os.PathLike] = "voice_models",
    model_name: Optional[str] = None,
    *,
    use_gpu: bool = True,
    gpu_ids: Optional[Sequence[int]] = None,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 2e-5,
    segment_seconds: float = 3.0,
    crops_per_file: int = 8,
    val_split: float = 0.15,
    test_split: float = 0.15,
    augment: bool = True,
    balance_classes: bool = True,
    pretrained_model: Optional[Union[str, os.PathLike]] = None,
    keep_old_classes: bool = False,
    backbone_lr_scale: float = 0.2,
    freeze_backbone_epochs: int = 0,
    audio_config: Optional[AudioConfig] = None,
    model_config: Optional[ModelConfig] = None,
    mixed_precision: bool = True,
    cache_audio: bool = True,
    num_workers: int = 0,
    early_stopping_patience: Optional[int] = None,
    eval_every: int = 1,
    seed: int = 42,
    verbose: bool = True,
    on_epoch_end: Optional[Callable[[dict], None]] = None,
) -> TrainingResult:
    """Train a voice classifier.

    Args:
        data: {class_name: [audio file paths]} - one class per voice/user.
        output_dir, model_name: where to save (`<output_dir>/<model_name>.pt`
            plus a `.json` summary). Name defaults to a timestamp.
        use_gpu: False -> CPU. True -> discover and use every CUDA GPU
            (DataParallel), else Apple MPS, else CPU.
        gpu_ids: restrict to these CUDA device indices.
        epochs, batch_size, learning_rate, weight_decay: optimisation. With
            several GPUs `batch_size` is the total across all of them.
        segment_seconds: length of the random training crops.
        crops_per_file: random crops drawn per file per epoch (more crops
            helps when there are few / long recordings).
        val_split, test_split: fraction of each class's *files* held out
            (classes with fewer than 3 files are used for training only).
        augment: additive noise (+ SpecAugment, always on in training).
        balance_classes: sample classes evenly regardless of file counts.
        pretrained_model: path to a model from this module; its weights
            initialise the new model. Same-named classes keep their classifier
            rows, new class names get fresh rows. Architecture and audio
            settings are taken from the pretrained model.
        keep_old_classes: keep pretrained classes missing from `data` in the
            model (without data they may degrade; include samples if possible).
            By default the model's classes are exactly the keys of `data`.
        backbone_lr_scale: LR multiplier for the encoder when fine-tuning.
        freeze_backbone_epochs: train only the classifier for the first N
            epochs (useful when adding a few new users to a good model).
        audio_config, model_config: override defaults (ignored if pretrained).
        mixed_precision: fp16 autocast on CUDA.
        cache_audio: keep decoded audio in RAM (fast; disable for huge sets).
        early_stopping_patience: stop after N evaluations without improvement.
        eval_every: validate every N epochs.
        on_epoch_end: callback receiving the epoch's metrics dict.

    Returns:
        TrainingResult (use `.to_dict()` for a plain dict) with the model path,
        test/val accuracy, parameter count, history, per-class accuracy, ...
    """
    _setup_logging(verbose)
    t_start = time.time()
    if epochs < 1 or batch_size < 2 or crops_per_file < 1 or segment_seconds <= 0:
        raise ValueError(
            "epochs>=1, batch_size>=2, crops_per_file>=1, segment_seconds>0 required"
        )
    if val_split < 0 or test_split < 0 or val_split + test_split >= 1:
        raise ValueError("val_split and test_split must be >= 0 and sum to < 1")
    _seed_everything(seed)

    # ---- 1. normalise the input dict --------------------------------------- #
    files: dict = {}
    for k, v in data.items():
        name = str(k)
        v = [v] if isinstance(v, (str, os.PathLike)) else v
        paths = list(dict.fromkeys(os.fspath(p) for p in v))
        if not paths:
            raise ValueError(f"class '{name}' has no audio files")
        if name in files:
            raise ValueError(f"duplicate class name '{name}'")
        files[name] = paths

    # ---- 2. pretrained model / configs ------------------------------------- #
    ckpt, old_classes = None, []
    if pretrained_model is not None:
        ckpt = _read_checkpoint(pretrained_model)
        if audio_config is not None or model_config is not None:
            log.warning(
                "audio_config/model_config ignored: taken from the pretrained model"
            )
        audio_cfg = AudioConfig(**ckpt["audio_config"])
        model_cfg = ModelConfig(**ckpt["model_config"])
        old_classes = list(ckpt["classes"])
        dropped = [c for c in old_classes if c not in files and not keep_old_classes]
        if dropped:
            log.warning(
                "pretrained classes absent from `data` will be removed: %s "
                "(pass keep_old_classes=True to retain them)",
                dropped,
            )
        classes = [c for c in old_classes if c in files or keep_old_classes] + [
            c for c in files if c not in old_classes
        ]
    else:
        audio_cfg = audio_config or AudioConfig()
        model_cfg = model_config or ModelConfig()
        classes = list(files)
    new_classes = [c for c in classes if c not in old_classes]
    if len(classes) < 2:
        raise ValueError("need at least 2 classes")
    cidx = {c: i for i, c in enumerate(classes)}

    # ---- 3. devices -------------------------------------------------------- #
    devices = discover_devices(use_gpu, gpu_ids)
    primary = devices[0]
    if len(devices) > 1 and batch_size < 2 * len(devices):
        batch_size = 2 * len(devices)
        log.warning("batch_size raised to %d (>= 2 per GPU)", batch_size)
    log.info("devices: %s", [str(d) for d in devices])

    # ---- 4. decode every file once (validates, optionally caches) ---------- #
    store = _AudioStore(audio_cfg, cache_audio)
    skipped: dict = {}
    for name, paths in files.items():
        good = []
        for p in paths:
            try:
                store.get(p)
                good.append(p)
            except Exception as exc:
                skipped[p] = f"{type(exc).__name__}: {exc}"
                log.warning("skipping %s: %s", p, skipped[p])
        if not good:
            raise ValueError(f"class '{name}': no readable audio files")
        files[name] = good

    # ---- 5. split by file -------------------------------------------------- #
    rng = random.Random(seed)
    train_items, val_items, test_items = [], [], []
    for name, paths in files.items():
        tr, va, te = _split_files(paths, val_split, test_split, rng)
        train_items += [(p, cidx[name]) for p in tr]
        val_items += [(p, cidx[name]) for p in va]
        test_items += [(p, cidx[name]) for p in te]
    if len(train_items) * crops_per_file < 2:
        raise ValueError("not enough training audio")
    split_sizes = {
        "train": len(train_items),
        "val": len(val_items),
        "test": len(test_items),
    }
    log.info("classes=%d files: %s", len(classes), split_sizes)

    # ---- 6. model ---------------------------------------------------------- #
    encoder, head = _build(audio_cfg, model_cfg, len(classes))
    if ckpt is not None:
        encoder.load_state_dict(ckpt["encoder"])
        old_w, old_idx = ckpt["head"]["weight"], {
            c: i for i, c in enumerate(old_classes)
        }
        with torch.no_grad():
            for c, i in cidx.items():
                if c in old_idx:
                    head.weight[i] = old_w[old_idx[c]]
    base_encoder = encoder.to(primary)
    head = head.to(primary)
    use_amp = bool(mixed_precision and primary.type == "cuda")
    base_encoder.use_amp = use_amp
    par_encoder = (
        nn.DataParallel(base_encoder, device_ids=[d.index for d in devices])
        if len(devices) > 1
        else base_encoder
    )
    n_params = _count_params(base_encoder, head)
    log.info("parameters: %.2fM", n_params / 1e6)

    # ---- 7. data / optimiser ----------------------------------------------- #
    seg = int(segment_seconds * audio_cfg.sample_rate)
    ds = _CropDataset(train_items, store, seg, crops_per_file, augment)
    sampler = None
    if balance_classes:
        counts = np.bincount([y for _, y in train_items], minlength=len(classes))
        w = [1.0 / counts[train_items[i % len(train_items)][1]] for i in range(len(ds))]
        sampler = WeightedRandomSampler(w, num_samples=len(ds), replacement=True)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        drop_last=len(ds) > batch_size,
        num_workers=num_workers,
        pin_memory=primary.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    enc_lr = learning_rate * (backbone_lr_scale if ckpt is not None else 1.0)
    opt = torch.optim.AdamW(
        [
            {"params": list(base_encoder.parameters()), "lr": enc_lr},
            {"params": list(head.parameters()), "lr": learning_rate},
        ],
        weight_decay=weight_decay,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[enc_lr, learning_rate],
        total_steps=epochs * len(loader),
        pct_start=0.15,
        anneal_strategy="cos",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    margin_warmup = max(1, round(0.2 * epochs))

    # ---- 8. training loop -------------------------------------------------- #
    history, best_score, best_state, best_epoch, stale = [], None, None, 0, 0
    last_train_acc = 0.0
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        frozen = epoch <= freeze_backbone_epochs
        for p in base_encoder.parameters():
            p.requires_grad_(not frozen)
        base_encoder.train(not frozen)
        head.train()
        head.margin = model_cfg.margin * min(1.0, epoch / margin_warmup)
        loss_sum = correct = seen = 0
        for wav, y in loader:
            wav, y = wav.to(primary, non_blocking=True), y.to(
                primary, non_blocking=True
            )
            opt.zero_grad(set_to_none=True)
            emb = par_encoder(wav)
            logits, cos = head(emb.float(), y)
            loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(
                list(base_encoder.parameters()) + list(head.parameters()), 5.0
            )
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * y.numel()
            correct += int((cos.argmax(1) == y).sum())
            seen += y.numel()
        last_train_acc = correct / max(1, seen)
        rec = {
            "epoch": epoch,
            "train_loss": loss_sum / max(1, seen),
            "train_accuracy": last_train_acc,
            "lr": opt.param_groups[1]["lr"],
            "backbone_frozen": frozen,
        }

        evaluated = val_items and (epoch % eval_every == 0 or epoch == epochs)
        if evaluated:
            v = _evaluate_items(
                base_encoder,
                head,
                val_items,
                store,
                primary,
                audio_cfg.sample_rate,
                classes,
            )
            rec.update(val_loss=v["loss"], val_accuracy=v["accuracy"])
            score = (v["accuracy"], -v["loss"])
        elif not val_items:
            score = (-rec["train_loss"],)
        else:
            score = None
        rec["seconds"] = time.time() - t_ep
        history.append(rec)
        log.info(
            "epoch %d/%d  loss %.3f  acc %.3f%s  (%.1fs)",
            epoch,
            epochs,
            rec["train_loss"],
            rec["train_accuracy"],
            (
                f"  val_loss {rec['val_loss']:.3f}  val_acc {rec['val_accuracy']:.3f}"
                if "val_accuracy" in rec
                else ""
            ),
            rec["seconds"],
        )
        if on_epoch_end:
            on_epoch_end(dict(rec))

        if score is not None:
            if best_score is None or score > best_score:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = {
                    "encoder": {
                        k: t.detach().cpu().clone()
                        for k, t in base_encoder.state_dict().items()
                    },
                    "head": {
                        k: t.detach().cpu().clone()
                        for k, t in head.state_dict().items()
                    },
                }
            else:
                stale += 1
                if early_stopping_patience and stale >= early_stopping_patience:
                    log.info("early stopping at epoch %d (best %d)", epoch, best_epoch)
                    break

    # ---- 9. restore best, final evaluation, centroids ---------------------- #
    base_encoder.load_state_dict(best_state["encoder"])
    head.load_state_dict(best_state["head"])
    sr = audio_cfg.sample_rate
    val_res = (
        _evaluate_items(base_encoder, head, val_items, store, primary, sr, classes)
        if val_items
        else None
    )
    test_res = (
        _evaluate_items(base_encoder, head, test_items, store, primary, sr, classes)
        if test_items
        else None
    )

    centroids = F.normalize(head.weight.detach().cpu(), dim=-1).clone()
    for (
        name,
        paths,
    ) in files.items():  # all files: more enrolment audio = better centroid
        embs = torch.stack(
            [_embed_wave(base_encoder, store.get(p), primary, sr) for p in paths]
        )
        centroids[cidx[name]] = F.normalize(embs.mean(0), dim=0)

    # ---- 10. save ----------------------------------------------------------- #
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = model_name or f"voice_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    name = name[:-3] if name.endswith(".pt") else name
    model_path, meta_path = out_dir / f"{name}.pt", out_dir / f"{name}.json"

    test_acc = test_res["accuracy"] if test_res else None
    val_acc = val_res["accuracy"] if val_res else None
    summary = {
        "test_accuracy": test_acc,
        "val_accuracy": val_acc,
        "train_accuracy": float(last_train_acc),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "num_parameters": int(n_params),
        "split_sizes": split_sizes,
        "pretrained_from": os.fspath(pretrained_model) if pretrained_model else None,
    }
    _save_atomic(
        {
            "format_version": FORMAT_VERSION,
            "created": datetime.now(timezone.utc).isoformat(),
            "torch_version": str(torch.__version__),
            "classes": classes,
            "audio_config": asdict(audio_cfg),
            "model_config": asdict(model_cfg),
            "encoder": best_state["encoder"],
            "head": best_state["head"],
            "centroids": centroids,
            "training": summary,
        },
        model_path,
    )

    cm = test_res["confusion_matrix"].tolist() if test_res else None
    result = TrainingResult(
        model_path=str(model_path),
        metadata_path=str(meta_path),
        classes=classes,
        num_parameters=int(n_params),
        test_accuracy=test_acc,
        val_accuracy=val_acc,
        train_accuracy=float(last_train_acc),
        best_epoch=best_epoch,
        epochs_run=len(history),
        per_class_test_accuracy=test_res["per_class_accuracy"] if test_res else {},
        confusion_matrix=cm,
        history=history,
        devices=[str(d) for d in devices],
        split_sizes=split_sizes,
        skipped_files=skipped,
        new_classes=new_classes,
        pretrained_from=summary["pretrained_from"],
        training_seconds=time.time() - t_start,
    )
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(result.to_dict(), fh, indent=2, default=str)
    log.info(
        "saved %s  (test acc: %s)",
        model_path,
        "n/a" if test_acc is None else f"{test_acc:.3f}",
    )
    return result


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="voiceclassifier", description=__doc__.split("\n")[1]
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a model")
    g = t.add_mutually_exclusive_group(required=True)
    g.add_argument("--data-dir", help="root/<class>/*.audio")
    g.add_argument("--manifest", help="JSON file: {class: [paths]}")
    t.add_argument("--out", default="voice_models")
    t.add_argument("--name")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--cpu", action="store_true", help="do not use GPUs")
    t.add_argument("--gpu-ids", type=int, nargs="+")
    t.add_argument("--pretrained")
    t.add_argument("--keep-old-classes", action="store_true")

    c = sub.add_parser("classify", help="classify audio files")
    c.add_argument("--model", required=True)
    c.add_argument("audio", nargs="+")
    c.add_argument("--top-k", type=int, default=3)
    c.add_argument("--min-confidence", type=float)
    c.add_argument("--min-similarity", type=float)
    c.add_argument("--gpu", action="store_true")

    i = sub.add_parser("info", help="show model metadata")
    i.add_argument("--model", required=True)
    sub.add_parser("devices", help="list compute devices")

    a = ap.parse_args(argv)
    if a.cmd == "train":
        if a.data_dir:
            data = scan_directory(a.data_dir)
        else:
            with open(a.manifest, encoding="utf-8") as fh:
                data = json.load(fh)
        r = train(
            data,
            a.out,
            a.name,
            use_gpu=not a.cpu,
            gpu_ids=a.gpu_ids,
            epochs=a.epochs,
            batch_size=a.batch_size,
            learning_rate=a.lr,
            pretrained_model=a.pretrained,
            keep_old_classes=a.keep_old_classes,
        )
        d = r.to_dict()
        d.pop("history")
        print(json.dumps(d, indent=2, default=str))
    elif a.cmd == "classify":
        clf = load_model(a.model, use_gpu=a.gpu)
        for f in a.audio:
            try:
                r = clf.classify(
                    f,
                    top_k=a.top_k,
                    min_confidence=a.min_confidence,
                    min_similarity=a.min_similarity,
                )
                print(json.dumps({"file": f, **r.to_dict()}))
            except Exception as exc:
                print(json.dumps({"file": f, "error": f"{type(exc).__name__}: {exc}"}))
    elif a.cmd == "info":
        print(json.dumps(model_info(a.model), indent=2, default=str))
    else:
        print(json.dumps(available_devices(), indent=2))
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning, module="torch")
    sys.exit(_main())
