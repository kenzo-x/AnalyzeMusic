#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import librosa
import librosa.display
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from librosa.feature.rhythm import tempo as tempo_fn  # librosa 0.10+

# --- 調性（キー）推定用：Krumhansl-Schmuckler プロファイル ---
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTE_NAMES = np.array(["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"])

# 簡易コードテンプレ（3和音）
CHORD_TEMPLATES = {
    "maj": np.array([0,4,7]),
    "min": np.array([0,3,7]),
}

@dataclass
class TrackSummary:
    duration_sec: float
    bpm: float
    key: str
    mode: str
    key_confidence: float
    rms_mean: float
    rms_std: float
    spectral_centroid_mean: float
    spectral_centroid_std: float
    spectral_rolloff_mean: float
    spectral_rolloff_std: float
    zcr_mean: float
    zcr_std: float
    top_chords: List[Tuple[str, float]]
    chorus_candidate_sec: Tuple[float, float]
    segments_sec: List[Tuple[float, float]]
    bpm_candidates: Optional[List[Tuple[float, float]]] = None  # (bpm, score) when debug enabled
    key_candidates: Optional[List[Tuple[str, str, float]]] = None  # [(tonic, mode, score)] when debug enabled

from typing import Callable


def _fmt_mmss(sec: float) -> str:
    """Return zero-padded mm:ss for positive timestamps."""
    if sec < 0 or not np.isfinite(sec):
        return "--:--"
    minutes, seconds = divmod(int(round(sec)), 60)
    return f"{minutes:02d}:{seconds:02d}"


def format_prompt_markdown(summary: TrackSummary, source_path: str) -> str:
    """Create a markdown prompt template populated from the analysis summary."""

    def fmt_chords(chords: List[Tuple[str, float]]) -> str:
        if not chords:
            return "N/A"
        rendered = [f"{name} ({share:.1%})" for name, share in chords[:8]]
        return ", ".join(rendered)

    def fmt_segments(segments: List[Tuple[float, float]]) -> str:
        if not segments:
            return "N/A"
        return ", ".join([f"{_fmt_mmss(start)}-{_fmt_mmss(end)}" for start, end in segments])

    if summary.bpm_candidates:
        bpm_candidates = ", ".join([f"{bpm:.1f} ({score:.3f})" for bpm, score in summary.bpm_candidates[:10]])
    else:
        bpm_candidates = "N/A"

    chorus = f"{_fmt_mmss(summary.chorus_candidate_sec[0])} - {_fmt_mmss(summary.chorus_candidate_sec[1])}"

    lines = [
        "You are a music critic. Based on the analysis data, describe the imagined mood, scene, and possible instrumentation of the track.",
        "",
        "## Analysis Summary",
        f"- Title: {source_path}",
        f"- Duration: {summary.duration_sec:.2f} sec ({_fmt_mmss(summary.duration_sec)})",
        f"- Tempo: {summary.bpm:.1f} BPM (candidates: {bpm_candidates})",
        f"- Key / Mode: {summary.key} {summary.mode} (confidence {summary.key_confidence:.3f})",
        f"- Dynamics: RMS mean {summary.rms_mean:.4f}, RMS std {summary.rms_std:.4f}",
        f"- Timbre: spectral centroid mean {summary.spectral_centroid_mean:.1f}, spectral rolloff mean {summary.spectral_rolloff_mean:.1f}, ZCR mean {summary.zcr_mean:.4f}",
        f"- Harmony: dominant chords {fmt_chords(summary.top_chords)}",
        f"- Structure: chorus {chorus}, segments {fmt_segments(summary.segments_sec)}",
        "",
        "## Instructions",
        "1. Convert the metrics into a human-friendly description of rhythm, harmony, timbre, and structure.",
        "2. Propose 2–3 possible emotional scenes.",
        "3. Suggest musical genres or instrumentation that match the metrics.",
        "4. Keep the answer under 250 Japanese characters per section.",
        "5. If information is missing, state reasonable assumptions explicitly.",
        "",
    ]
    return "\n".join(lines)

# ---- BPM補正 --------------------------------------------------------
def resolve_tempo_multiples_auto(
    y: np.ndarray,
    sr: int,
    onset_env: np.ndarray,
    bpm_raw: float,
    tempo_min: float = 20.0,
    tempo_max: float = 300.0,
    prefer_slower: bool = False,
    prefer_faster: bool = False,
    on_score: Optional[Callable[[float, float], None]] = None
) -> float:
    """Choose a perceptually plausible metrical level *automatically*.
    Strategy:
      - Generate power-of-two tempo relatives: x, x/2, x*2, x/4, x*4.
      - For each candidate BPM, lay down an ideal beat grid and score how well the
        onset envelope aligns to that grid (mean onset at nearest beat frames).
      - Add a light prior favoring 80–130 BPM, but do NOT require user hints.
      - Return the BPM with the highest total score.
    """
    if np.isnan(bpm_raw) or bpm_raw <= 0:
        return float("nan")

    # Candidate BPMs (power-of-two relatives and musically relevant ratios)
    base = float(bpm_raw)
    raw_candidate = round(base, 4)
    cands = {base, base*0.5, base*2.0, base*0.25, base*4.0}
    # Include musically common non‑power ratios (3:2, 4:3, 3:4, 2:3)
    more = {base*1.5, base*(2.0/3.0), base*(4.0/3.0), base*0.75}
    cands |= more
    # keep only positive, unique, and within a sane range
    cands = sorted({round(float(c), 4) for c in cands if tempo_min <= c <= tempo_max})
    if not cands:
        return float(bpm_raw)

    # Precompute time axis of onset envelope
    hop_length = 512  # must match the onset_strength hop in estimate_bpm
    env_len = onset_env.shape[0]
    dur = len(y) / float(sr)
    times = librosa.frames_to_time(np.arange(env_len), sr=sr, hop_length=hop_length)

    # Normalize onset envelope for fair comparison
    env = onset_env.astype(float)
    if env.max() > 0:
        env = env / env.max()

    # --- Add: global ACF tempogram to gauge periodic salience at candidate BPMs ---
    # Use an 8-beat window (approx) for stable global estimate
    hop_length = 512  # keep consistent with earlier value
    # win_length in frames; approximate 8 beats at 120 BPM (~4 seconds) as a reasonable default
    win_length = 8 * int(round(sr / (hop_length * 2))) if sr and hop_length else 384
    try:
        tg = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=hop_length, win_length=win_length)
    except Exception:
        tg = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=hop_length)
    tg_mean = tg.mean(axis=1)
    acf_lags = np.arange(1, tg_mean.shape[0] + 1)
    acf_bpms = 60.0 * sr / (hop_length * acf_lags)

    # --- Find dominant ACF peak BPM in a plausible slow range (45–90 BPM) ---
    try:
        # Map ACF lags to BPM and select the window 45–90 BPM (slow base tempi)
        mask = (acf_bpms >= 45.0) & (acf_bpms <= 90.0)
        acf_win = tg_mean[mask]
        bpms_win = acf_bpms[mask]
        if acf_win.size > 3:
            pks, _ = find_peaks(acf_win, distance=max(1, int(0.5 * len(acf_win) / 10)))
            if pks.size:
                pk = pks[int(np.argmax(acf_win[pks]))]
                acf_peak_bpm = float(bpms_win[pk])
                # add ACF-peak BPM and its power-of-two relatives to candidates
                if not isinstance(cands, set):
                    cands = set(cands)
                extra = [
                    acf_peak_bpm,
                    acf_peak_bpm * 2.0,
                    acf_peak_bpm * 0.5,
                    acf_peak_bpm * 1.5,       # 3:2
                    acf_peak_bpm * (2.0/3.0), # 2:3
                    acf_peak_bpm * (4.0/3.0), # 4:3
                    acf_peak_bpm * 0.75       # 3:4
                ]
                for e in extra:
                    if tempo_min <= e <= tempo_max:
                        cands.add(round(float(e), 4))
                cands = sorted(cands)
        else:
            acf_peak_bpm = None
    except Exception:
        acf_peak_bpm = None

    def tempo_salience(bpm: float) -> float:
        if bpm <= 0:
            return 0.0
        idx = int(np.argmin(np.abs(acf_bpms - bpm)))
        lo = max(0, idx - 1)
        hi = min(len(tg_mean) - 1, idx + 1)
        return float(np.mean(tg_mean[lo:hi+1]))

    def grid_score(bpm: float) -> float:
        if bpm <= 0:
            return -1e9
        # Ideal beat grid with phase search
        period = 60.0 / bpm
        n_phase = 8
        best_bs = 0.0
        for k in range(n_phase):
            phase = (k / n_phase) * period
            beat_times = np.arange(phase, dur + 1e-6, period)
            if beat_times.size == 0:
                continue
            beat_frames = np.minimum(np.searchsorted(times, beat_times), env_len - 1)
            bs = env[beat_frames].mean()
            if bs > best_bs:
                best_bs = bs
        beat_strength = best_bs
        # Regularity bonus: smaller variance of inter-beat envelope (more steady pulse)
        # For the best phase, recompute beat_frames for reg calculation
        # (Recompute phase for best_bs)
        reg = 0.0
        if best_bs > 0:
            # Find the phase(s) that gave best_bs
            for k in range(n_phase):
                phase = (k / n_phase) * period
                beat_times = np.arange(phase, dur + 1e-6, period)
                if beat_times.size == 0:
                    continue
                beat_frames = np.minimum(np.searchsorted(times, beat_times), env_len - 1)
                bs = env[beat_frames].mean()
                if np.isclose(bs, best_bs):
                    if beat_frames.size > 2:
                        diffs = np.diff(env[beat_frames])
                        reg = -float(np.std(diffs))
                    else:
                        reg = 0.0
                    break
        # Very light prior, neutral within 70–140 BPM so slow tempi (e.g., 60) are not penalized
        prefer_min, prefer_max = 70.0, 140.0
        if bpm < prefer_min:
            prior = -(prefer_min - bpm) * 0.002
        elif bpm > prefer_max:
            prior = -(bpm - prefer_max) * 0.002
        else:
            prior = 0.0
        sal = tempo_salience(bpm)
        return beat_strength * 1.0 + reg * 0.3 + sal * 0.5 + prior

    scores = [(b, grid_score(b)) for b in cands]
    if on_score is not None:
        for bb, ss in scores:
            on_score(bb, ss)
    scores.sort(key=lambda x: x[1], reverse=True)
    best_bpm, best_score = scores[0]
    best_sal = tempo_salience(best_bpm)

    def key_for(bpm_val: float) -> float:
        return round(float(bpm_val), 4)

    score_dict = {key_for(b): s for b, s in scores}
    halved_recently = False
    three_quarter_recent = False

    def refresh_best(
        new_bpm: float,
        new_score: Optional[float] = None,
        *,
        mark_halved: bool = False,
        mark_doubled: bool = False,
        mark_three_quarter: bool = False,
    ) -> None:
        nonlocal best_bpm, best_score, best_sal, score_dict, halved_recently, three_quarter_recent
        new_bpm = float(new_bpm)
        key = key_for(new_bpm)
        if new_score is None:
            cached = score_dict.get(key)
            if cached is None:
                cached = grid_score(new_bpm)
                score_dict[key] = cached
            new_score = cached
        else:
            score_dict[key] = new_score
        best_bpm = new_bpm
        best_score = new_score
        best_sal = tempo_salience(best_bpm)
        if mark_halved:
            halved_recently = True
            three_quarter_recent = False
        elif mark_doubled:
            halved_recently = False
            three_quarter_recent = False
        elif mark_three_quarter:
            three_quarter_recent = True
            halved_recently = False
        else:
            halved_recently = False
            three_quarter_recent = False

    def apply_half_alias(min_ratio: float = 0.80, sal_ratio: float = 0.85) -> None:
        nonlocal best_bpm, best_score, best_sal
        if best_bpm <= 90.0:
            return
        half = best_bpm * 0.5
        if not (tempo_min <= half <= tempo_max):
            return
        half_key = key_for(half)
        half_score = score_dict.get(half_key)
        if half_score is None:
            half_score = grid_score(half)
            score_dict[half_key] = half_score
        sal_half = tempo_salience(half)
        if half_score >= min_ratio * best_score and sal_half >= sal_ratio * max(best_sal, 1e-12):
            refresh_best(half, half_score, mark_halved=True)

    # Prefer the slower base if a 2x alias has a very similar score AND similar/higher salience
    for cand_bpm, cand_score in scores[1:]:
        hi = max(best_bpm, cand_bpm)
        lo = min(best_bpm, cand_bpm)
        ratio = hi / max(lo, 1e-9)
        if 1.9 <= ratio <= 2.1 and cand_score >= 0.90 * best_score:
            # Compare tempogram salience; if half-speed has >= 0.90 salience, pick the slower one
            sal_hi = tempo_salience(hi)
            sal_lo = tempo_salience(lo)
            if sal_lo >= 0.90 * max(best_sal, sal_hi):
                refresh_best(lo, cand_score, mark_halved=True)
                break
    # Long‑track bias: for long songs (>= 5 min), prefer the slower metrical level
    # when the /2 alias has a reasonably close score (within 15%).
    if dur >= 300.0:
        half = best_bpm * 0.5
        half_key = key_for(half)
        half_score = score_dict.get(half_key)
        if half_score is not None and half_score >= 0.85 * best_score and half >= tempo_min:
            refresh_best(half, half_score, mark_halved=True)
    # 高BPMが最良になった場合は /2 を明示的に再チェック（短尺でも有効化）
    if best_bpm > 150:
        half = best_bpm * 0.5
        if half >= tempo_min:
            # 候補リストに /2 があり、スコアが十分近ければ遅い側を採用
            half_key = key_for(half)
            half_score = score_dict.get(half_key)
            if half_score is not None and half_score >= 0.80 * best_score:
                refresh_best(half, half_score, mark_halved=True)
    # Mid‑range alias correction: if best is ~120 and half is ~60 with comparable evidence, prefer the slower base
    if 110.0 <= best_bpm <= 140.0:
        half = best_bpm * 0.5
        if 50.0 <= half <= 70.0:
            half_key = key_for(half)
            if half_key in score_dict:
                s_half = score_dict[half_key]
                # Require reasonably close score and salience for the half-tempo
                sal_best = tempo_salience(best_bpm)
                sal_half = tempo_salience(half)
                if s_half >= 0.85 * best_score and sal_half >= 0.90 * max(sal_best, 1e-12):
                    refresh_best(half, s_half, mark_halved=True)
    # If best is ~120 but global ACF-peak suggests ~60, trust ACF when evidence is strong
    if 110.0 <= best_bpm <= 140.0 and 'acf_peak_bpm' in locals() and acf_peak_bpm:
        if 50.0 <= acf_peak_bpm <= 75.0:
            # Re-score acf_peak_bpm if not in scores
            if key_for(acf_peak_bpm) not in [key_for(b) for b, _ in scores]:
                s_acf_new = grid_score(acf_peak_bpm)
                scores.append((acf_peak_bpm, s_acf_new))
                score_dict[key_for(acf_peak_bpm)] = s_acf_new
            scores.sort(key=lambda x: x[1], reverse=True)
            score_dict = {key_for(b): s for b, s in scores}
            s_acf = score_dict.get(key_for(acf_peak_bpm), -1e9)
            if s_acf >= 0.70 * best_score:
                refresh_best(acf_peak_bpm, s_acf, mark_halved=True if acf_peak_bpm < best_bpm else False)

    # Universal half-tempo check for mid/high tempi: if ~120 or higher, always evaluate /2 directly
    half = best_bpm * 0.5
    if (best_bpm >= 110.0) and (45.0 <= half <= 90.0):
        s_half = grid_score(half)
        if s_half >= 0.75 * best_score:
            refresh_best(half, s_half, mark_halved=True)

    # Universal double‑tempo check for slow/mid tempi: if ~60–95, evaluate ×2 directly
    dbl = best_bpm * 2.0
    if (60.0 <= best_bpm <= 95.0) and (tempo_min <= dbl <= tempo_max) and not halved_recently:
        s_dbl = grid_score(dbl)
        if s_dbl >= 0.78 * best_score:
            refresh_best(dbl, s_dbl, mark_doubled=True)
    apply_half_alias(min_ratio=0.82, sal_ratio=0.90)

    # Strengthen prefer‑faster bias if requested (also try 3:2)
    if prefer_faster:
        # try ×2
        dbl = best_bpm * 2.0
        if tempo_min <= dbl <= tempo_max:
            s_dbl = grid_score(dbl)
            if on_score is not None:
                on_score(dbl, s_dbl)
            if s_dbl >= 0.70 * best_score:
                refresh_best(dbl, s_dbl, mark_doubled=True)
        # try ×1.5 (3:2)
        up32 = best_bpm * 1.5
        if tempo_min <= up32 <= tempo_max:
            s_up32 = grid_score(up32)
            if on_score is not None:
                on_score(up32, s_up32)
            if s_up32 >= 0.85 * best_score:
                refresh_best(up32, s_up32)
        apply_half_alias(min_ratio=0.82, sal_ratio=0.88)

    # Strengthen prefer-slower bias if requested
    if prefer_slower:
        half = best_bpm * 0.5
        if tempo_min <= half <= tempo_max:
            # Re-score half directly and compare with a looser threshold
            s_half = grid_score(half)
            if on_score is not None:
                on_score(half, s_half)
            if s_half >= 0.65 * best_score:
                refresh_best(half, s_half, mark_halved=True)

    # Fast-tempo alias rescue: if we landed on a slower tempo but a 110–150 BPM alias has near-identical evidence,
    # prefer the faster interpretation (helps 4-on-the-floor tracks that otherwise report halftime values).
    if best_bpm < 100.0 and not three_quarter_recent:
        high_alias = [
            (b, s) for b, s in score_dict.items()
            if 110.0 <= b <= 150.0
        ]
        if high_alias:
            cand_key, cand_score = max(high_alias, key=lambda x: x[1])
            cand_bpm = float(cand_key)
            sal_high = tempo_salience(cand_bpm)
            if cand_score >= 0.96 * best_score and sal_high >= 0.90 * max(best_sal, 1e-12):
                refresh_best(cand_bpm, cand_score)

    def apply_three_quarter_alias() -> None:
        if best_bpm < 100.0:
            return
        three_quarter = best_bpm * 0.75
        if not (tempo_min <= three_quarter <= tempo_max):
            return
        tq_key = key_for(three_quarter)
        tq_score = score_dict.get(tq_key)
        if tq_score is None:
            tq_score = grid_score(three_quarter)
            score_dict[tq_key] = tq_score
        sal_tq = tempo_salience(three_quarter)
        strong_evidence = (tq_score is not None) and (tq_score >= 0.90 * best_score) and (sal_tq >= 0.86 * max(best_sal, 1e-12))
        long_track_bias = (dur >= 240.0) and (tq_score is not None) and (tq_score >= 0.85 * best_score) and (sal_tq >= 0.88 * max(best_sal, 1e-12))
        if strong_evidence or long_track_bias:
            refresh_best(three_quarter, tq_score, mark_three_quarter=True)

    apply_half_alias()
    apply_three_quarter_alias()

    # Nudge back toward the raw librosa tempo if it has comparable evidence.
    raw_score = score_dict.get(key_for(raw_candidate))
    if raw_score is not None:
        diff = abs(best_bpm - raw_candidate)
        if (diff <= 3.0 and raw_score >= 0.88 * best_score) or (diff <= 8.0 and raw_score >= 0.83 * best_score):
            refresh_best(raw_candidate, raw_score)

    apply_half_alias(min_ratio=0.82, sal_ratio=0.88)
    apply_three_quarter_alias()

    return float(best_bpm)

# ---- BPM全候補推定（デバッグ用） ----
def estimate_bpm_all(y: np.ndarray, sr: int, tempo_min: float = 20.0, tempo_max: float = 300.0,
                     prefer_slower: bool = False, prefer_faster: bool = False) -> Tuple[float, List[Tuple[float, float]]]:
    hop_length = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    t = tempo_fn(onset_envelope=onset_env, sr=sr, aggregate=None)
    if t.size == 0:
        return float("nan"), []
    bpm_raw = float(np.median(t))
    # Call resolver with candidate callback to collect scores
    cand_scores: List[Tuple[float, float]] = []
    def collect(bpm: float, score: float):
        cand_scores.append((float(bpm), float(score)))
    bpm = resolve_tempo_multiples_auto(
        y, sr, onset_env, bpm_raw,
        tempo_min=tempo_min, tempo_max=tempo_max,
        prefer_slower=prefer_slower,
        prefer_faster=prefer_faster,
        on_score=collect
    )
    # sort unique candidates
    cand_dict = {}
    for b, s in cand_scores:
        if b in cand_dict:
            cand_dict[b] = max(cand_dict[b], s)
        else:
            cand_dict[b] = s
    cand_sorted = sorted(cand_dict.items(), key=lambda x: x[1], reverse=True)
    return bpm, cand_sorted

# ---- 基本特徴 --------------------------------------------------------
def load_audio(path: str, sr: int = 44100) -> Tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=sr, mono=True)
    maxv = np.max(np.abs(y)) if y.size else 0.0
    if maxv > 1e-6:
        y = y / maxv
    return y, sr

def estimate_bpm(y: np.ndarray, sr: int, tempo_min: float = 20.0, tempo_max: float = 300.0,
                 prefer_slower: bool = False, prefer_faster: bool = False) -> float:
    # Use the same hop_length here and anywhere we convert frames<->time for onset_env
    hop_length = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    # Raw tempo candidates from librosa (no user hints)
    t = tempo_fn(onset_envelope=onset_env, sr=sr, aggregate=None)
    if t.size == 0:
        return float("nan")
    bpm_raw = float(np.median(t))
    return resolve_tempo_multiples_auto(
        y, sr, onset_env, bpm_raw,
        tempo_min=tempo_min, tempo_max=tempo_max,
        prefer_slower=prefer_slower,
        prefer_faster=prefer_faster
    )

def chroma_features(y: np.ndarray, sr: int, hop_length: int, fast: bool = False) -> np.ndarray:
    """
    fast=True: HPSS をスキップし、計算の軽い CENS を使う（長尺向けで高速）
    fast=False: 従来通り HPSS + CQT で高精度
    """
    if fast:
        # CENS は平滑化済みでノイズに強く、HPSSなしでも安定
        C = librosa.feature.chroma_cens(y=y, sr=sr, hop_length=hop_length, n_chroma=12)
    else:
        y_h, _ = librosa.effects.hpss(y)
        C = librosa.feature.chroma_cqt(y=y_h, sr=sr, hop_length=hop_length, n_chroma=12)
    return C / (C.max() + 1e-9 + 1e-12)

def estimate_key(chroma: np.ndarray) -> Tuple[str, str, float]:
    c_mean = chroma.mean(axis=1)
    c_mean = c_mean / (np.linalg.norm(c_mean) + 1e-9)

    def best_key(profile):
        profile = profile / (np.linalg.norm(profile) + 1e-9)
        scores = []
        for i in range(12):
            rotated = np.roll(profile, i)
            scores.append(np.dot(c_mean, rotated))
        idx = int(np.argmax(scores))
        return idx, float(np.max(scores))

    maj_idx, maj_score = best_key(KS_MAJOR)
    min_idx, min_score = best_key(KS_MINOR)
    if maj_score >= min_score:
        return NOTE_NAMES[maj_idx], "major", maj_score
    else:
        return NOTE_NAMES[min_idx], "minor", min_score

# ---- キー候補ランキング（デバッグ用） ----
def key_ranking(chroma: np.ndarray) -> List[Tuple[str, str, float]]:
    c_mean = chroma.mean(axis=1)
    c_mean = c_mean / (np.linalg.norm(c_mean) + 1e-9)
    cand: List[Tuple[str, str, float]] = []
    # major 12 keys
    profM = KS_MAJOR / (np.linalg.norm(KS_MAJOR) + 1e-9)
    for i in range(12):
        rot = np.roll(profM, i)
        cand.append((NOTE_NAMES[i], "major", float(np.dot(c_mean, rot))))
    # minor 12 keys
    profm = KS_MINOR / (np.linalg.norm(KS_MINOR) + 1e-9)
    for i in range(12):
        rot = np.roll(profm, i)
        cand.append((NOTE_NAMES[i], "minor", float(np.dot(c_mean, rot))))
    cand.sort(key=lambda x: x[2], reverse=True)
    return cand

def spectral_stats(y: np.ndarray, sr: int, hop_length: int) -> Dict[str, float]:
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop_length))**2
    rms = librosa.feature.rms(S=S)[0]
    sc  = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    sro = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0]
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop_length)[0]
    def stat(x): return float(np.mean(x)), float(np.std(x))
    return dict(
        rms_mean=stat(rms)[0], rms_std=stat(rms)[1],
        spectral_centroid_mean=stat(sc)[0], spectral_centroid_std=stat(sc)[1],
        spectral_rolloff_mean=stat(sro)[0], spectral_rolloff_std=stat(sro)[1],
        zcr_mean=stat(zcr)[0], zcr_std=stat(zcr)[1]
    )

def chord_histogram(chroma: np.ndarray) -> List[Tuple[str, float]]:
    T = chroma.shape[1]
    X = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9)
    labels: List[str] = []
    for t in range(T):
        frame = X[:, t]
        best_label, best_score = None, -1.0
        for root in range(12):
            for quality, intervals in CHORD_TEMPLATES.items():
                templ = np.zeros(12)
                templ[(root + intervals) % 12] = 1.0
                templ = templ / (np.linalg.norm(templ) + 1e-9)
                score = float(np.dot(frame, templ))
                if score > best_score:
                    best_score = score
                    best_label = f"{NOTE_NAMES[root]}:{quality}"
        labels.append(best_label)
    from collections import Counter
    c = Counter(labels)
    total = sum(c.values()) if c else 1
    return [(k, v / total) for k, v in c.most_common(8)]

# ---- セグメント＆サビ推定 --------------------------------------------
def segment_and_chorus(y: np.ndarray, sr: int, hop_length: int,
                       min_seg_sec: float = 8.0) -> Tuple[List[Tuple[float,float]], Tuple[float,float]]:
    # ビート検出
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop_length, units='frames')
    if beats.size < 8:
        beats = np.arange(0, onset_env.shape[0], max(1, int(round(0.5 * sr / hop_length))))

    # 特徴量（クロマ＋スペクトルコントラスト）
    C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    Sc = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=hop_length)
    C, Sc = C/(C.max()+1e-9), Sc/(Sc.max()+1e-9)
    C_sync = librosa.util.sync(C, beats, aggregate=np.mean)
    Sc_sync = librosa.util.sync(Sc, beats, aggregate=np.mean)
    F = np.vstack([C_sync, Sc_sync])
    F = F / (np.linalg.norm(F, axis=0, keepdims=True) + 1e-9)

    # 自己相似行列
    S = np.dot(F.T, F)
    S = (S + 1.0) / 2.0

    # チェッカーボード核
    tempo_val = float(tempo[0]) if isinstance(tempo, np.ndarray) else float(tempo)
    g = int(np.clip(int(round(tempo_val / 10.0)), 8, 24))
    x = np.linspace(-1,1,2*g+1)
    w = np.exp(-(x**2)/0.15)
    K = np.outer(w,w) * np.sign(np.add.outer(np.arange(-g,g+1), -np.arange(-g,g+1)))

    Spad = np.pad(S, ((g,g),(g,g)), mode='constant')
    nov = np.zeros(S.shape[0])
    for t in range(S.shape[0]):
        A = Spad[t:t+2*g+1, t:t+2*g+1]
        nov[t] = np.sum(A*K)
    nov -= nov.min()
    if nov.max() > 0: nov /= nov.max()

    # ピーク検出
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop_length)
    avg_beat = np.median(np.diff(beat_times)) if beat_times.size>1 else 0.5
    min_dist_beats = max(1, int(round(min_seg_sec / max(avg_beat,1e-3))))
    # Adaptive floor: use more beats per segment for slow tempi to avoid over‑segmentation
    approx_bpm = 60.0 / avg_beat if avg_beat > 1e-6 else 0.0
    beats_per_min_seg = 16 if approx_bpm >= 90.0 else 24
    min_dist_beats = max(min_dist_beats, beats_per_min_seg)
    peaks, _ = find_peaks(nov, distance=min_dist_beats, prominence=0.1)
    if peaks.size < 1:
        peaks, _ = find_peaks(nov, distance=max(1,min_dist_beats//2), prominence=0.06)

    boundary_beats = np.unique(np.concatenate([[0], peaks, [len(beats)-1]]))
    segs=[]
    for i in range(len(boundary_beats)-1):
        b0,b1 = boundary_beats[i], boundary_beats[i+1]
        t0 = float(beat_times[b0]) if b0<len(beat_times) else 0.0
        t1 = float(beat_times[b1]) if b1<len(beat_times) else len(y)/sr
        if t1-t0 >= min_seg_sec*0.6:
            segs.append((t0,t1))
    if not segs:
        segs=[(0.0,float(len(y)/sr))]

    # サビ候補
    C_full = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    C_full = C_full/(C_full.max()+1e-9)
    Cn = C_full/(np.linalg.norm(C_full,axis=0,keepdims=True)+1e-9)
    S_full = np.corrcoef(Cn.T)
    rep = (S_full.sum(axis=1)-1.0)/max(1,(S_full.shape[0]-1))
    rep = np.clip(rep,0.0,None)
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    if rms.max()>0: rms=(rms-rms.min())/(rms.max()-rms.min()+1e-9)
    L=min(rep.shape[0],rms.shape[0])
    score=rep[:L]*0.6+rms[:L]*0.4
    best_idx=int(np.argmax(score))
    win=int(round(20.0*sr/hop_length))
    st=max(0,best_idx-win//2)
    ed=min(L-1,best_idx+win//2)
    chorus_start=float(librosa.frames_to_time(st,sr=sr,hop_length=hop_length))
    chorus_end=float(librosa.frames_to_time(ed,sr=sr,hop_length=hop_length))
    # Ensure chorus window does not exceed duration
    total_dur = float(len(y)/sr)
    chorus_start = max(0.0, min(chorus_start, total_dur))
    chorus_end   = max(chorus_start, min(chorus_end, total_dur))
    return segs,(chorus_start,chorus_end)

# ---- プロット --------------------------------------------------------
def save_plots(path_in: str, y: np.ndarray, sr: int, hop_length: int):
    base=path_in.rsplit(".",1)[0]
    C=librosa.feature.chroma_cqt(y=y,sr=sr,hop_length=hop_length)
    if C.size>0:
        plt.figure(figsize=(10,4))
        librosa.display.specshow(C,x_axis='time',y_axis='chroma',sr=sr,hop_length=hop_length)
        plt.title('Chroma (CQT)')
        plt.tight_layout()
        plt.savefig(f"{base}_chroma.png",dpi=150); plt.close()
        Cn=C/(np.linalg.norm(C,axis=0,keepdims=True)+1e-9)
        S=np.corrcoef(Cn.T)
        plt.figure(figsize=(5,5))
        plt.imshow(S,origin='lower',aspect='auto')
        plt.title('Self-Similarity (Chroma Correlation)')
        plt.tight_layout()
        plt.savefig(f"{base}_selfsim.png",dpi=150); plt.close()

# ---- メイン ----------------------------------------------------------
def save_tempo_plot(path_in: str, onset_env: np.ndarray, sr: int, hop_length: int, chosen_bpm: float):
    base = path_in.rsplit(".",1)[0]
    tg = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=hop_length)
    acf_lags = np.arange(1, tg.shape[0]+1)
    acf_bpms = 60.0 * sr / (hop_length * acf_lags)
    plt.figure(figsize=(8,4))
    librosa.display.specshow(tg, x_axis='time', y_axis='tempo', sr=sr, hop_length=hop_length)
    plt.axhline(chosen_bpm, linestyle='--', linewidth=1)
    plt.title(f'Tempogram (chosen BPM ~ {chosen_bpm:.1f})')
    plt.tight_layout()
    plt.savefig(f"{base}_tempo.png", dpi=150)
    plt.close()

def main():
    def fmt_time(sec: float) -> str:
        m, s = divmod(int(round(sec)), 60)
        return f"{m:02d}:{s:02d}"
    ap=argparse.ArgumentParser()
    ap.add_argument("input",type=str,help="Path to MP3/WAV")
    ap.add_argument("--sr",type=int,default=44100)
    ap.add_argument("--hop",type=int,default=512)
    ap.add_argument("--plot",action="store_true")
    ap.add_argument("--fast", action="store_true", help="高速モード: HPSSをスキップしCENSクロマを使用（長尺向け）")
    ap.add_argument("--bpm-debug", action="store_true", help="BPM候補とスコアを表示・JSON出力し、テンポグラム画像を保存")
    ap.add_argument("--tempo-min", type=float, default=20.0, help="BPM下限（候補探索の制約）")
    ap.add_argument("--tempo-max", type=float, default=300.0, help="BPM上限（候補探索の制約）")
    ap.add_argument("--prefer-slower", action="store_true", help="メトリカルな曖昧性で遅い側(/2)をより強く優先するバイアス")
    ap.add_argument("--prefer-faster", action="store_true", help="メトリカルな曖昧性で速い側(×2, ×3/2)をより強く優先するバイアス")
    ap.add_argument("--auto-correct-bpm", action="store_true", help="倍/半分/3:2の汎用補正を有効化（ジャンル未指定でも頑健）")
    ap.add_argument("--key-debug", action="store_true", help="キー候補ランキングを表示・JSON出力（上位を明示）")
    args=ap.parse_args()

    y,sr=load_audio(args.input,sr=args.sr)
    duration=len(y)/sr
    prefer_faster_flag = args.prefer_faster or args.auto_correct_bpm
    if args.bpm_debug:
        bpm, bpm_cands = estimate_bpm_all(
            y, sr,
            tempo_min=args.tempo_min, tempo_max=args.tempo_max,
            prefer_slower=args.prefer_slower,
            prefer_faster=prefer_faster_flag
        )
    else:
        bpm = estimate_bpm(
            y, sr,
            tempo_min=args.tempo_min, tempo_max=args.tempo_max,
            prefer_slower=args.prefer_slower,
            prefer_faster=prefer_faster_flag
        )
        bpm_cands = None
    chroma = chroma_features(y, sr, hop_length=args.hop, fast=args.fast)
    tonic,mode,key_conf=estimate_key(chroma)
    key_cands = None
    if args.key_debug:
        key_cands = key_ranking(chroma)
    stats=spectral_stats(y,sr,hop_length=args.hop)
    chord_hist=chord_histogram(chroma)
    segs,chorus=segment_and_chorus(y,sr,hop_length=args.hop)

    summary=TrackSummary(duration,bpm,tonic,mode,key_conf,
                         stats["rms_mean"],stats["rms_std"],
                         stats["spectral_centroid_mean"],stats["spectral_centroid_std"],
                         stats["spectral_rolloff_mean"],stats["spectral_rolloff_std"],
                         stats["zcr_mean"],stats["zcr_std"],
                         chord_hist,chorus,segs,
                         bpm_candidates=bpm_cands,
                         key_candidates=key_cands)

    print("\n=== Track Summary ===")
    dur_mm = int(summary.duration_sec // 60)
    dur_ss = int(round(summary.duration_sec - 60*dur_mm))
    print(f"Duration: {dur_mm:02d}:{dur_ss:02d} ({summary.duration_sec:.2f}s)")
    print(f"BPM: {summary.bpm:.1f}")
    if args.bpm_debug and bpm_cands:
        topn = ", ".join([f"{b:.1f}({s:.3f})" for b,s in bpm_cands[:10]])
        print(f"BPM candidates (top10): {topn}")
    print(f"Key: {summary.key} ({summary.mode}), confidence={summary.key_confidence:.3f}")
    if args.key_debug and key_cands:
        topk = ", ".join([f"{k}{' (maj)' if m=='major' else ' (min)'}:{s:.3f}" for k,m,s in key_cands[:5]])
        print(f"Key candidates (top5): {topk}")
    print(f"Top chords: {', '.join([f'{c}:{p:.1%}' for c,p in summary.top_chords])}")
    print(f"Chorus candidate: {fmt_time(summary.chorus_candidate_sec[0])} - {fmt_time(summary.chorus_candidate_sec[1])}")
    print(f"Segments ({len(summary.segments_sec)}): " +
        ", ".join([f"{fmt_time(s)}-{fmt_time(e)}" for s, e in summary.segments_sec]))
    print("Energy/Spectral stats:")
    print(f"  RMS mean/std: {summary.rms_mean:.4f} / {summary.rms_std:.4f}")
    print(f"  Centroid mean/std: {summary.spectral_centroid_mean:.1f} / {summary.spectral_centroid_std:.1f}")
    print(f"  Rolloff mean/std: {summary.spectral_rolloff_mean:.1f} / {summary.spectral_rolloff_std:.1f}")
    print(f"  ZCR mean/std: {summary.zcr_mean:.4f} / {summary.zcr_std:.4f}")

    prompt_md = format_prompt_markdown(summary, os.path.basename(args.input))
    base=args.input.rsplit(".",1)[0]
    json_path = f"{base}_analysis.json"
    prompt_path = f"{base}_prompt.md"
    with open(json_path,"w",encoding="utf-8") as f:
        json.dump(asdict(summary),f,ensure_ascii=False,indent=2)
    with open(prompt_path,"w",encoding="utf-8") as f:
        f.write(prompt_md)
    if args.plot:
        save_plots(args.input,y,sr,args.hop)
        print(f"Saved figures: {base}_chroma.png, {base}_selfsim.png")
    if args.bpm_debug:
        hop_tmp = 512
        onset_env_dbg = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_tmp)
        save_tempo_plot(args.input, onset_env_dbg, sr, hop_tmp, bpm)
        print(f"Saved figure: {base}_tempo.png")
    print(f"Saved JSON: {json_path}")
    print(f"Saved prompt: {prompt_path}")

if __name__=="__main__":
    main()
