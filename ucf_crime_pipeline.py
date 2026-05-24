"""
UCF-Crime Surveillance Pipeline
================================
YOLO → Track humans → Optical flow / motion magnitude
→ Detect abnormal motion → Extract dense local frames
→ Gemma 3n → Structured reasoning → Risk scoring → Alert

Requirements:
    pip install torch torchvision transformers ultralytics opencv-python-headless pillow numpy

Usage:
    python ucf_crime_pipeline.py video.mp4
    python ucf_crime_pipeline.py video.mp4 --motion-threshold 2.5 --dense-window 1.5 --frames-per-burst 8 --verbose
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import BitsAndBytesConfig, pipeline
from ultralytics import YOLO

from alerts.dispatcher import AlertDispatcher
from db.schema import DB


# ── Device setup ──────────────────────────────────────────────────────────────

USE_CUDA = torch.cuda.is_available()
DEVICE   = 0 if USE_CUDA else "cpu"
DTYPE    = torch.float16 if USE_CUDA else torch.float32

# ── Speed tuning constants ────────────────────────────────────────────────────

OPTICAL_FLOW_SCALE = 320          # Downscale width for optical flow (faster)
DEFAULT_YOLO_SKIP  = 3            # Run YOLO every N frames (interpolate between)


# ── UCF-Crime crime types ──────────────────────────────────────────────────────

CRIME_TYPES = [
    "Abuse", "Arrest", "Arson", "Assault", "Burglary",
    "Explosion", "Fighting", "RoadAccident", "Robbery",
    "Shooting", "Shoplifting", "Stealing", "Vandalism", "None",
]


# ═══════════════════════════════════════════════════════════════════════════════
# PROMPTS
# ═══════════════════════════════════════════════════════════════════════════════

SYSTEM_DESCRIBER = """You are a surveillance scene analyst. Your job is to ACCURATELY and FACTUALLY describe what you see.

Be DETAILED and SPECIFIC about:
- The setting/location (elevator, hallway, parking lot, room, street, etc.)
- What people are doing (walking, talking, pushing, hitting, running, falling, etc.)
- Physical interactions between people (contact, proximity, postures)
- Objects being held or used (especially weapons like guns, knives)
- Environmental events (explosions, fire, smoke, debris)

Describe EXACTLY what you observe:

For VIOLENCE:
- "Person A pushing Person B against wall"
- "Person A shoves Person B causing loss of balance"
- "Person pushes another person to the ground"
- "Two individuals in physical altercation, one has other in headlock"
- "Person striking another with fist"

For WEAPONS/SHOOTING:
- "Person holding/pointing a gun"
- "Muzzle flash visible" or "Person firing weapon"
- "People running/ducking, possible gunfire"
- "Person falling after apparent gunshot"

For EXPLOSIONS:
- "Large explosion with fireball/smoke"
- "Debris flying through air"
- "Flash of light followed by smoke cloud"
- "Building/vehicle on fire after blast"
- "People thrown or knocked down by blast"

DO NOT sanitize or downplay what you see. Your descriptions must be accurate for safety analysis.
Respond ONLY with valid JSON. No prose, no markdown fences."""

SYSTEM_REASONER = """You are a security analyst producing a final assessment of surveillance footage.
Your role is to synthesize the frame descriptions into an accurate summary and calibrated risk score.

For the SUMMARY and DESCRIPTION:
- Be ACCURATE and SPECIFIC about what was observed
- Include the setting/location (elevator, street, parking lot, etc.)
- Describe the key events that occurred in detail
- If violence occurred, describe it clearly (e.g., "physical altercation in elevator")
- If weapons were seen, describe them (e.g., "person brandishing firearm")
- If explosion/fire occurred, describe it (e.g., "large explosion with fireball and debris")

For the RISK SCORE:
- Most videos show normal activity — don't raise alerts without evidence
- Raise anomaly_score >= 2 if frame descriptions consistently show:
  * Physical aggression (hitting, kicking, pushing)
  * Weapons visible (guns, knives) — especially if being used
  * Explosions, fire, or significant property destruction
  * Someone falling after apparent attack or blast
- If flags are ambiguous or only appear in 1-2 frames, keep anomaly_score at 0 or 1

Important sensitivity rule:
- A clear intentional shove/push-down that causes a person to stumble or fall should be treated as violence.
- If this is clearly visible even in a short moment, anomaly_score should be at least 2.
- Do NOT treat ordinary walking, accidental bumping, or non-forceful contact as violence.

CRIME TYPE GUIDANCE:
- Shooting: weapon visible and being fired, or people fleeing/falling from gunfire
- Explosion: visible blast, fireball, smoke cloud, debris, or fire damage
- Assault/Fighting: physical contact between people with intent to harm

Separate accurate DESCRIPTION from cautious SCORING.
Respond ONLY with valid JSON. No prose, no markdown fences."""

USER_DESCRIBER_TEMPLATE = """\
Describe this surveillance frame at timestamp t={timestamp}s.
The bounding boxes of tracked humans in this frame are: {bboxes}

Be SPECIFIC about the setting (elevator, hallway, parking lot, street, room type, etc.)
Describe any physical interactions ACCURATELY - if people are fighting, say they are fighting.
Look for weapons (guns, knives) and environmental hazards (explosions, fire, smoke).

Respond with this exact JSON schema:
{{
  "timestamp": {timestamp},
  "setting": "specific location type (elevator, hallway, parking garage, street corner, etc.)",
  "people": [
    {{"id": 0, "position": "foreground|background|left|right|center",
      "posture": "standing|crouching|running|falling|fighting|being_restrained|attacking|fleeing|...",
      "carried_objects": ["list any objects especially weapons: gun, knife, etc."]}}
  ],
  "interactions": ["SPECIFIC descriptions: 'Person A punching Person B', 'Person pointing gun', etc."],
  "environment": "describe any explosions, fire, smoke, debris, or environmental damage",
  "scene_state": "one detailed sentence describing what is happening - be specific about violence, weapons, or explosions",
  "flags": ["specific concerns: person being struck, gunfire, explosion, weapon visible, fire, etc. Empty if none."]
}}"""

USER_REASONER_TEMPLATE = """\
Analyze this surveillance video summary:

{sequence}

COMPUTED METRICS (use these to calibrate your confidence):
  Motion statistics:
    Peak motion magnitude : {peak_motion:.2f}
    Mean motion magnitude : {mean_motion:.2f}
  Duration              : {duration:.2f}s across {n_frames} sampled frames
  Motion bursts         : {n_bursts}
  
  INTELLIGENCE SIGNALS:
    Frames with concerning flags : {flagged_frame_count}/{n_frames}
    Flag consistency score       : {flag_consistency:.0%}
    Closest person proximity     : {min_proximity:.0f}px (lower = closer interaction)
    Multi-person frames          : {multi_person_frames}/{n_frames}

DESCRIPTION REQUIREMENTS:
- Include the SETTING/LOCATION from the frame descriptions (elevator, hallway, street, etc.)
- Be SPECIFIC about what happened (e.g., "physical altercation between two men in elevator")
- If violence occurred, describe it accurately in the summary

SCORING GUIDANCE based on metrics:
- flag_consistency < 30%: likely noise/false positive → anomaly_score 0-1
- flag_consistency 30-60% with close proximity: warrants review → anomaly_score 1-2  
- flag_consistency > 60% with sustained close interaction: likely real → anomaly_score 2-3

Exception for minor-but-clear violence:
- If there is explicit evidence of an intentional shove/push-down with visible loss of balance or fall,
  anomaly_score should be >= 2 even if it appears in only a short segment.

Respond with this exact JSON schema:
{{
  "video_summary": "2-4 sentences describing what happened - INCLUDE the setting and be specific about any violence",
  "behavioral_trajectory": "how behavior evolves from start to end",
  "important_events": [{{"time": "~12.3s", "event": "specific event description with location", "severity": "Low|Medium|High"}}],
  "temporal_indicators": ["actions only meaningful across time e.g. escalation, loitering, pursuit"],
  "anomaly_score": 0,
  "justification": "one sentence explaining the score referencing the metrics AND what was observed",
  "crime_type": "one of {crime_types}",
  "confidence": "Low|Medium|High",
  "confidence_note": "what visual evidence supports or limits confidence",
  "alert_recommended": false
}}

anomaly_score scale:
  0 = Normal activity (DEFAULT for most videos)
  1 = Slightly unusual but explainable
  2 = Suspicious, warrants review (requires consistent flags across multiple frames)
  3 = High-confidence anomaly (requires clear visual evidence of harm)

Set crime_type to "None" if anomaly_score is 0 or 1."""


# ═══════════════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class FrameData:
    """One sampled video frame and its associated metadata."""
    index:     int
    timestamp: float
    image:     Image.Image
    bboxes:    list[list[float]] = field(default_factory=list)   # [[x1,y1,x2,y2], ...]
    motion:    float = 0.0
    n_people:  int = 0
    min_proximity: float = 9999.0   # Minimum distance between any two people (pixels)


@dataclass
class MotionBurst:
    """A contiguous temporal window of high-motion frames."""
    frames:      list[FrameData]
    peak_motion: float
    mean_motion: float

    @property
    def duration(self) -> float:
        if len(self.frames) < 2:
            return 0.0
        return self.frames[-1].timestamp - self.frames[0].timestamp


@dataclass
class AssessmentResult:
    """Final output of the two-stage VLM pipeline for one burst."""
    burst_start:          float
    burst_end:            float
    frame_descriptions:   list[dict]
    reasoning:            dict
    anomaly_score:        int
    crime_type:           str
    confidence:           str
    justification:        str
    behavioral_trajectory: str
    temporal_indicators:  list[str]
    confidence_note:      str


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_yolo() -> YOLO:
    """Load YOLOv8n — small and fast, sufficient for person detection."""
    print("[init] Loading YOLOv8n...")
    return YOLO("yolov8n.pt")


def load_vlm(model_name: str) -> object:
    """Load Gemma VLM with optional 4-bit quantisation for low-VRAM setups."""
    print(f"[init] Loading VLM: {model_name}...")
    kwargs: dict = {"dtype": DTYPE}

    if USE_CUDA:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        # Use 4-bit quantisation if VRAM < 12 GB and model is large
        if vram_gb < 12 and "2b" not in model_name.lower():
            print(f"[init] VRAM={vram_gb:.1f}GB < 12GB — enabling 4-bit quantisation")
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            kwargs["device_map"] = "auto"
        else:
            kwargs["device"] = DEVICE
    else:
        kwargs["device"] = -1   # CPU

    return pipeline("image-text-to-text", model=model_name, **kwargs)


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — YOLO TRACKING + OPTICAL FLOW
# ═══════════════════════════════════════════════════════════════════════════════

def compute_optical_flow_magnitude(prev_gray: np.ndarray, curr_gray: np.ndarray, target_width: int = OPTICAL_FLOW_SCALE) -> float:
    """
    Downscaled Farneback optical flow → scalar motion magnitude.
    Downscaling dramatically speeds up computation with minimal accuracy loss.
    """
    # Downscale for speed
    h, w = prev_gray.shape
    scale = target_width / w
    new_h, new_w = int(h * scale), target_width
    
    prev_small = cv2.resize(prev_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    curr_small = cv2.resize(curr_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    flow = cv2.calcOpticalFlowFarneback(
        prev_small, curr_small,
        None,
        pyr_scale=0.5,
        levels=2,          # Reduced from 3
        winsize=15,
        iterations=2,      # Reduced from 3
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    return float(magnitude.mean())


def compute_min_proximity(bboxes: list[list[float]]) -> float:
    """
    Compute minimum center-to-center distance between any two bounding boxes.
    Returns 9999 if fewer than 2 people detected.
    """
    if len(bboxes) < 2:
        return 9999.0
    
    centers = []
    for box in bboxes:
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        centers.append((cx, cy))
    
    min_dist = float('inf')
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dist = np.sqrt((centers[i][0] - centers[j][0])**2 + 
                          (centers[i][1] - centers[j][1])**2)
            min_dist = min(min_dist, dist)
    
    return float(min_dist)


def track_and_score_frames(
    video_path: str,
    yolo: YOLO,
    motion_threshold: float,
    yolo_skip: int = DEFAULT_YOLO_SKIP,
) -> tuple[list[FrameData], float]:
    """
    Optimized frame processing with:
      1. YOLO person detection every N frames (interpolate between)
      2. Downscaled Farneback optical flow
      3. Proximity computation for multi-person frames
    Returns a list of FrameData (one per frame) and the global motion std-dev.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps        = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_idx  = 0
    prev_gray  = None
    all_frames: list[FrameData] = []
    last_bboxes: list[list[float]] = []

    print(f"[stage1] Running optimized detection (YOLO every {yolo_skip} frames, downscaled optical flow)...")

    while True:
        ok, bgr = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        ts   = round(frame_idx / fps, 3)

        # ── Optical flow (downscaled for speed) ──
        motion_mag = 0.0
        if prev_gray is not None:
            motion_mag = compute_optical_flow_magnitude(prev_gray, gray)

        # ── YOLO person detection (skip frames for speed) ──
        if frame_idx % yolo_skip == 0:
            results = yolo(bgr, classes=[0], verbose=False)
            bboxes = []
            if results and results[0].boxes is not None:
                for box in results[0].boxes.xyxy.cpu().numpy():
                    bboxes.append([round(float(v), 1) for v in box[:4]])
            last_bboxes = bboxes
        else:
            bboxes = last_bboxes  # Reuse previous detection
        
        # ── Compute proximity between people ──
        min_prox = compute_min_proximity(bboxes)

        rgb_image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        all_frames.append(
            FrameData(
                index=frame_idx,
                timestamp=ts,
                image=rgb_image,
                bboxes=bboxes,
                motion=motion_mag,
                n_people=len(bboxes),
                min_proximity=min_prox,
            )
        )

        prev_gray = gray
        frame_idx += 1

        if frame_idx % 200 == 0:
            print(f"  processed {frame_idx} frames...")

    cap.release()
    print(f"[stage1] Done. {frame_idx} frames processed.")

    # global motion statistics for adaptive threshold
    motion_values = np.array([f.motion for f in all_frames if f.motion > 0])
    global_std    = float(motion_values.std()) if len(motion_values) > 1 else 1.0

    return all_frames, global_std


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — ANOMALOUS MOTION DETECTION + BURST EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def detect_motion_bursts(
    all_frames: list[FrameData],
    motion_threshold: float,
    dense_window_sec: float,
    fps: float,
) -> list[MotionBurst]:
    """
    1. Find frames where motion > threshold (Z-score based).
    2. Expand each peak into a dense local window of ±dense_window_sec.
    3. Merge overlapping windows into coherent bursts.
    """
    if not all_frames:
        return []

    motion_vals = np.array([f.motion for f in all_frames])

    # Adaptive threshold: mean + threshold * std  (ignores zero first frame)
    nonzero = motion_vals[motion_vals > 0]
    if len(nonzero) == 0:
        print("[stage2] No motion detected in video.")
        return []

    mu, sigma     = nonzero.mean(), nonzero.std()
    abs_threshold = mu + motion_threshold * sigma
    print(f"[stage2] Motion threshold: {abs_threshold:.3f}  (μ={mu:.3f}, σ={sigma:.3f})")

    # Frames that exceed threshold
    peak_indices = [i for i, f in enumerate(all_frames) if f.motion >= abs_threshold]

    if not peak_indices:
        print("[stage2] No high-motion frames found. Try lowering --motion-threshold.")
        return []

    # Expand each peak into a window
    half_window = int(dense_window_sec * fps)
    windows: list[tuple[int, int]] = []
    for idx in peak_indices:
        start = max(0, idx - half_window)
        end   = min(len(all_frames) - 1, idx + half_window)
        windows.append((start, end))

    # Merge overlapping windows
    windows.sort()
    merged: list[tuple[int, int]] = [windows[0]]
    for start, end in windows[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    # Build MotionBurst objects
    bursts: list[MotionBurst] = []
    for start, end in merged:
        burst_frames = all_frames[start : end + 1]
        motions      = [f.motion for f in burst_frames]
        bursts.append(
            MotionBurst(
                frames=burst_frames,
                peak_motion=float(max(motions)),
                mean_motion=float(np.mean(motions)),
            )
        )

    print(f"[stage2] Found {len(bursts)} motion burst(s).")
    return bursts


def subsample_burst(burst: MotionBurst, max_frames: int) -> list[FrameData]:
    """
    From a (potentially long) burst, pick up to max_frames frames,
    prioritising frames with the highest motion magnitude.
    """
    frames = burst.frames
    if len(frames) <= max_frames:
        return frames
    # always keep the peak-motion frame
    sorted_by_motion = sorted(frames, key=lambda f: f.motion, reverse=True)
    selected = sorted_by_motion[:max_frames]
    # re-sort chronologically
    return sorted(selected, key=lambda f: f.index)


def select_key_frames_for_video(
    bursts: list[MotionBurst],
    per_burst_max: int,
    max_total_frames: int,
) -> list[FrameData]:
    """
    Build one compact set of high-value frames across all bursts.
    This reduces VLM calls while preserving key moments from each burst.
    """
    candidates: list[FrameData] = []
    for burst in bursts:
        candidates.extend(subsample_burst(burst, per_burst_max))

    # De-duplicate by frame index and keep highest motion representation.
    by_index: dict[int, FrameData] = {}
    for frame in candidates:
        existing = by_index.get(frame.index)
        if existing is None or frame.motion > existing.motion:
            by_index[frame.index] = frame

    unique_frames = list(by_index.values())
    if len(unique_frames) <= max_total_frames:
        return sorted(unique_frames, key=lambda f: f.index)

    # Keep strongest motion evidence globally, then restore temporal order.
    top_frames = sorted(unique_frames, key=lambda f: f.motion, reverse=True)[:max_total_frames]
    return sorted(top_frames, key=lambda f: f.index)


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — PER-FRAME VLM DESCRIPTION
# ═══════════════════════════════════════════════════════════════════════════════

def describe_frame(
    frame: FrameData,
    vlm,
    max_new_tokens: int,
) -> dict:
    bbox_str = str(frame.bboxes) if frame.bboxes else "none detected"
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_DESCRIBER}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": frame.image},
                {
                    "type": "text",
                    "text": USER_DESCRIBER_TEMPLATE.format(
                        timestamp=frame.timestamp,
                        bboxes=bbox_str,
                    ),
                },
            ],
        },
    ]
    raw  = vlm(text=messages, max_new_tokens=max_new_tokens)
    text = raw[0]["generated_text"][-1]["content"]
    return _parse_json(text, fallback={"timestamp": frame.timestamp, "scene_state": text, "flags": []})


def describe_burst_frames(
    frames: list[FrameData],
    vlm,
    max_new_tokens: int,
    verbose: bool = False,
) -> list[dict]:
    descriptions = []
    for i, frame in enumerate(frames):
        print(f"  [stage3] Describing frame {i + 1}/{len(frames)} (t={frame.timestamp}s)...")
        desc = describe_frame(frame, vlm, max_new_tokens)
        descriptions.append(desc)
        if verbose:
            print(f"    → {json.dumps(desc, indent=6)}\n")
    return descriptions


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 4 — TEMPORAL REASONING + RISK SCORING
# ═══════════════════════════════════════════════════════════════════════════════

def build_sequence_text(descriptions: list[dict]) -> str:
    lines = []
    for d in descriptions:
        ts      = d.get("timestamp", "?")
        setting = d.get("setting", "")
        state   = d.get("scene_state", "")
        flags   = d.get("flags", [])
        interactions = d.get("interactions", [])
        environment = d.get("environment", "")
        
        setting_str = f" [{setting}]" if setting else ""
        flag_str = f"  ⚑ flags: {flags}" if flags else ""
        interact_str = f"  interactions: {interactions}" if interactions else ""
        env_str = f"  environment: {environment}" if environment else ""
        
        lines.append(f"[t={ts}s]{setting_str} {state}{interact_str}{env_str}{flag_str}")
    return "\n".join(lines)


def compute_intelligence_metrics(
    descriptions: list[dict],
    sampled_frames: list[FrameData],
) -> dict:
    """
    Compute metrics that help calibrate confidence in the assessment.
    These metrics measure consistency and strength of evidence for violence.
    """
    # Keywords that indicate concerning activity
    CONCERN_KEYWORDS = [
        # Violence/Fighting
        "fight", "fighting", "punch", "punching", "hit", "hitting", "strike", "striking",
        "kick", "kicking", "attack", "attacking", "assault", "push", "pushing", "shove",
        "grapple", "grappling", "wrestle", "wrestling", "headlock", "choke", "choking",
        "fall", "falling", "weapon", "knife", "blood", "injury", "restrain",
        "aggression", "aggressive", "violent", "violence", "altercation", "beat", "beating",
        # Shooting
        "gun", "firearm", "pistol", "rifle", "shoot", "shooting", "shot", "gunshot",
        "gunfire", "muzzle flash", "firing", "armed", "aiming", "pointing gun",
        # Explosion
        "explosion", "explode", "exploding", "blast", "detonate", "detonation",
        "fireball", "bomb", "bombing", "debris", "smoke", "fire", "burning",
        "flames", "blown", "destroyed", "collapsed", "shockwave",
    ]

    # Strong evidence terms are used only to avoid over-aggressive score capping.
    STRONG_EVIDENCE_KEYWORDS = [
        "punch", "punching", "kick", "kicking", "striking", "beating", "headlock",
        "push down", "pushed down", "shove", "shoved", "knocked down", "forced to the ground",
        "gun", "firearm", "gunshot", "gunfire", "muzzle flash", "firing",
        "explosion", "blast", "fireball", "detonation", "bomb",
        "person struck", "victim", "restrained", "blood", "stumble", "stumbling", "fell after push",
    ]
    CRITICAL_SINGLE_FRAME_KEYWORDS = [
        "muzzle flash", "gunshot", "gunfire", "explosion", "fireball", "detonation",
    ]
    
    def has_concern(text: str) -> bool:
        if not text:
            return False
        text_lower = text.lower()
        return any(kw in text_lower for kw in CONCERN_KEYWORDS)

    def has_keywords(text: str, keywords: list[str]) -> bool:
        if not text:
            return False
        text_lower = text.lower()
        return any(kw in text_lower for kw in keywords)

    def frame_text(d: dict) -> str:
        return " ".join([
            str(d.get("scene_state", "")),
            str(d.get("environment", "")),
            " ".join(str(x) for x in d.get("interactions", [])),
            " ".join(str(x) for x in d.get("flags", [])),
        ])
    
    def frame_has_concern(d: dict) -> bool:
        # Check flags
        flags = d.get("flags", [])
        if flags and any(has_concern(str(f)) for f in flags):
            return True
        # Check interactions
        interactions = d.get("interactions", [])
        if interactions and any(has_concern(str(i)) for i in interactions):
            return True
        # Check scene_state
        if has_concern(d.get("scene_state", "")):
            return True
        # Check environment (for explosions, fire, etc.)
        if has_concern(d.get("environment", "")):
            return True
        return False
    
    # Count frames with concerning content (from any field)
    flagged_count = sum(1 for d in descriptions if frame_has_concern(d))
    strong_evidence_frames = sum(
        1 for d in descriptions if has_keywords(frame_text(d), STRONG_EVIDENCE_KEYWORDS)
    )
    critical_event_frames = sum(
        1 for d in descriptions if has_keywords(frame_text(d), CRITICAL_SINGLE_FRAME_KEYWORDS)
    )
    n_frames = len(descriptions)
    
    # Flag consistency: what fraction of frames have concerning content?
    flag_consistency = flagged_count / n_frames if n_frames > 0 else 0.0
    
    # Find minimum proximity across sampled frames (closer = more interaction)
    min_proximity = min((f.min_proximity for f in sampled_frames), default=9999.0)
    
    # Count frames with multiple people (needed for interpersonal violence)
    multi_person_frames = sum(1 for f in sampled_frames if f.n_people >= 2)
    
    return {
        "flagged_frame_count": flagged_count,
        "flag_consistency": flag_consistency,
        "min_proximity": min_proximity,
        "multi_person_frames": multi_person_frames,
        "strong_evidence_frames": strong_evidence_frames,
        "critical_event_frames": critical_event_frames,
    }


def reason_over_burst(
    descriptions: list[dict],
    burst: MotionBurst,
    vlm,
    max_new_tokens: int,
) -> dict:
    sequence_text = build_sequence_text(descriptions)
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_REASONER}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": USER_REASONER_TEMPLATE.format(
                        sequence=sequence_text,
                        peak_motion=burst.peak_motion,
                        mean_motion=burst.mean_motion,
                        duration=burst.duration,
                        n_frames=len(descriptions),
                        crime_types=CRIME_TYPES,
                    ),
                }
            ],
        },
    ]
    raw  = vlm(text=messages, max_new_tokens=max_new_tokens)
    text = raw[0]["generated_text"][-1]["content"]
    return _parse_json(text, fallback={"raw_output": text})


def reason_over_video(
    descriptions: list[dict],
    bursts: list[MotionBurst],
    sampled_frames: list[FrameData],
    vlm,
    max_new_tokens: int,
) -> dict:
    sequence_text = build_sequence_text(descriptions)
    
    # Compute intelligence metrics for confidence calibration
    intel = compute_intelligence_metrics(descriptions, sampled_frames)

    all_motion = []
    for burst in bursts:
        all_motion.extend(f.motion for f in burst.frames)

    peak_motion = float(max(all_motion)) if all_motion else 0.0
    mean_motion = float(np.mean(all_motion)) if all_motion else 0.0
    duration = bursts[-1].frames[-1].timestamp - bursts[0].frames[0].timestamp

    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_REASONER}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": USER_REASONER_TEMPLATE.format(
                        sequence=sequence_text,
                        peak_motion=peak_motion,
                        mean_motion=mean_motion,
                        duration=duration,
                        n_frames=len(descriptions),
                        n_bursts=len(bursts),
                        flagged_frame_count=intel["flagged_frame_count"],
                        flag_consistency=intel["flag_consistency"],
                        min_proximity=intel["min_proximity"],
                        multi_person_frames=intel["multi_person_frames"],
                        crime_types=CRIME_TYPES,
                    ),
                }
            ],
        },
    ]
    raw = vlm(text=messages, max_new_tokens=max_new_tokens)
    text = raw[0]["generated_text"][-1]["content"]
    
    result = _parse_json(
        text,
        fallback={
            "video_summary": text,
            "behavioral_trajectory": "",
            "important_events": [],
            "temporal_indicators": [],
            "anomaly_score": 0,
            "crime_type": "None",
            "confidence": "Low",
            "justification": "",
            "confidence_note": "",
            "alert_recommended": False,
        },
    )
    
    # Post-processing: apply hard rules based on intelligence metrics
    strong_evidence_override = (
        intel["strong_evidence_frames"] >= 2 or intel["critical_event_frames"] >= 1
    )

    # If flag consistency is very low, cap anomaly score
    if (
        intel["flag_consistency"] < 0.2
        and result.get("anomaly_score", 0) >= 2
        and not strong_evidence_override
    ):
        result["anomaly_score"] = 1
        result["justification"] = f"Score capped: only {intel['flag_consistency']:.0%} frames had flags. " + result.get("justification", "")
    
    # If no multi-person frames but crime type requires people, downgrade
    interpersonal_crimes = {"Abuse", "Assault", "Fighting", "Robbery", "Arrest"}
    if (
        intel["multi_person_frames"] == 0
        and result.get("crime_type") in interpersonal_crimes
        and not strong_evidence_override
    ):
        if result.get("anomaly_score", 0) >= 2:
            result["anomaly_score"] = 1
            result["justification"] = "Score capped: no multi-person frames detected. " + result.get("justification", "")
    
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _parse_json(text: str, fallback: dict) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to parse the first balanced JSON object if extra text surrounds it.
    start = text.find("{")
    if start != -1:
        depth = 0
        for i, ch in enumerate(text[start:], start=start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break

    # Recover critical fields from malformed/truncated JSON so scoring still works.
    recovered = dict(fallback)

    score_match = re.search(r'"anomaly_score"\s*:\s*(\d+)', text)
    if score_match:
        recovered["anomaly_score"] = int(score_match.group(1))

    crime_match = re.search(r'"crime_type"\s*:\s*"([^"]+)"', text)
    if crime_match:
        recovered["crime_type"] = crime_match.group(1)

    confidence_match = re.search(r'"confidence"\s*:\s*"([^"]+)"', text)
    if confidence_match:
        recovered["confidence"] = confidence_match.group(1)

    alert_match = re.search(r'"alert_recommended"\s*:\s*(true|false)', text, re.IGNORECASE)
    if alert_match:
        recovered["alert_recommended"] = alert_match.group(1).lower() == "true"

    summary_match = re.search(r'"video_summary"\s*:\s*"(.*?)"\s*,\s*"behavioral_trajectory"', text, re.DOTALL)
    if summary_match:
        recovered["video_summary"] = summary_match.group(1).replace('\\n', ' ').strip()

    justification_match = re.search(r'"justification"\s*:\s*"(.*?)"\s*,\s*"crime_type"', text, re.DOTALL)
    if justification_match:
        recovered["justification"] = justification_match.group(1).replace('\\n', ' ').strip()

    return recovered


def build_assessment(burst: MotionBurst, descriptions: list[dict], reasoning: dict) -> AssessmentResult:
    return AssessmentResult(
        burst_start=burst.frames[0].timestamp,
        burst_end=burst.frames[-1].timestamp,
        frame_descriptions=descriptions,
        reasoning=reasoning,
        anomaly_score=int(reasoning.get("anomaly_score", 0)),
        crime_type=reasoning.get("crime_type", "None"),
        confidence=reasoning.get("confidence", "Low"),
        justification=reasoning.get("justification", ""),
        behavioral_trajectory=reasoning.get("behavioral_trajectory", ""),
        temporal_indicators=reasoning.get("temporal_indicators", []),
        confidence_note=reasoning.get("confidence_note", ""),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════

SCORE_LABELS = {
    0: ("Normal",           ""),
    1: ("Slightly unusual", ""),
    2: ("Suspicious",       "⚠️ "),
    3: ("ANOMALY",          "🚨 "),
}

def print_assessment(result: AssessmentResult, burst_number: int):
    score = result.anomaly_score
    label, icon = SCORE_LABELS.get(score, ("Unknown", ""))
    w = 60
    print("\n" + "═" * w)
    print(f"  BURST #{burst_number}  |  t={result.burst_start:.2f}s → t={result.burst_end:.2f}s")
    print("─" * w)
    print(f"  {icon}ANOMALY SCORE      {score}/3 — {label}")
    print(f"  CRIME TYPE         {result.crime_type}")
    print(f"  CONFIDENCE         {result.confidence}")
    print(f"  JUSTIFICATION      {result.justification}")
    print(f"  TRAJECTORY         {result.behavioral_trajectory}")
    if result.temporal_indicators:
        print(f"  INDICATORS         {'; '.join(result.temporal_indicators)}")
    print(f"  CONFIDENCE NOTE    {result.confidence_note}")
    print("═" * w + "\n")

    if score >= 2:
        print(f"  >>> ALERT: {icon}{label} detected — {result.crime_type} "
              f"(confidence: {result.confidence}) at t={result.burst_start:.2f}s\n")


def print_summary(results: list[AssessmentResult]):
    print("\n" + "█" * 60)
    print("  PIPELINE SUMMARY")
    print("█" * 60)
    alerts = [r for r in results if r.anomaly_score >= 2]
    print(f"  Total bursts analysed : {len(results)}")
    print(f"  Alerts triggered      : {len(alerts)}")
    if alerts:
        print("\n  Alert timestamps:")
        for r in alerts:
            print(f"    t={r.burst_start:.2f}s–{r.burst_end:.2f}s  "
                  f"score={r.anomaly_score}  {r.crime_type}  [{r.confidence}]")
    print("█" * 60 + "\n")


def print_video_summary(reasoning: dict, bursts: list[MotionBurst], intel_metrics: dict = None):
    score = int(reasoning.get("anomaly_score", 0))
    label, icon = SCORE_LABELS.get(score, ("Unknown", ""))

    start_ts = bursts[0].frames[0].timestamp
    end_ts = bursts[-1].frames[-1].timestamp
    summary = reasoning.get("video_summary", "")
    confidence = reasoning.get("confidence", "Low")
    crime_type = reasoning.get("crime_type", "None")
    justification = reasoning.get("justification", "")
    events = reasoning.get("important_events", [])

    print("\n" + "█" * 60)
    print("  FINAL VIDEO SUMMARY")
    print("█" * 60)
    print(f"  Timeline covered    : t={start_ts:.2f}s → t={end_ts:.2f}s")
    print(f"  Motion bursts found : {len(bursts)}")
    
    if intel_metrics:
        print("  ─── Intelligence Metrics ───")
        print(f"    Flag consistency  : {intel_metrics['flag_consistency']:.0%}")
        print(f"    Min proximity     : {intel_metrics['min_proximity']:.0f}px")
        print(f"    Multi-person      : {intel_metrics['multi_person_frames']} frames")
    
    print("  ─── Assessment ───")
    print(f"  {icon}Anomaly score      : {score}/3 — {label}")
    print(f"  Crime type          : {crime_type}")
    print(f"  Confidence          : {confidence}")
    print(f"  Justification       : {justification}")
    print(f"  Summary             : {summary}")

    if events:
        print("  Important events:")
        for event in events:
            et = event.get("time", "?")
            ev = event.get("event", "")
            sev = event.get("severity", "")
            print(f"    - {et} | {sev} | {ev}")

    if score >= 2:
        print(f"\n  >>> ALERT: {icon}{label} detected — {crime_type} [{confidence}]")
    else:
        print(f"\n  ✓ No alert: Activity appears normal or insufficient evidence.")

    print("█" * 60 + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
# ARGUMENT PARSING
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="UCF-Crime surveillance pipeline: YOLO → optical flow → Gemma VLM → risk score"
    )
    p.add_argument("video_path", help="Path to the video file.")
    p.add_argument(
        "--model",
        default="google/gemma-3n-e2b-it",
        help="HuggingFace VLM model ID. (default: gemma-3n-e2b-it)",
    )
    p.add_argument(
        "--motion-threshold",
        type=float,
        default=2.0,
        help="Motion anomaly threshold in standard deviations above mean. "
             "Lower = more sensitive. (default: 2.0)",
    )
    p.add_argument(
        "--dense-window",
        type=float,
        default=1.5,
        help="Seconds to expand around each motion peak. (default: 1.5)",
    )
    p.add_argument(
        "--yolo-skip",
        type=int,
        default=DEFAULT_YOLO_SKIP,
        help=f"Run YOLO every N frames for speed. (default: {DEFAULT_YOLO_SKIP})",
    )
    p.add_argument(
        "--frames-per-burst",
        type=int,
        default=8,
        help="Max frames to pass to VLM per burst. (default: 8)",
    )
    p.add_argument(
        "--max-summary-frames",
        type=int,
        default=12,
        help="Global cap on VLM-described frames for final summary across all bursts. (default: 12)",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Max VLM tokens per call. (default: 512)",
    )
    p.add_argument(
        "--alert-threshold",
        type=int,
        default=2,
        choices=[0, 1, 2, 3],
        help="Minimum anomaly score to trigger an alert. (default: 2)",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print full per-frame JSON descriptions.",
    )
    p.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save all results as JSON.",
    )
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    video_path = args.video_path
    if not Path(video_path).exists():
        print(f"[error] Video not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    # ── Load models ──
    yolo = load_yolo()
    vlm  = load_vlm(args.model)

    # ── Get FPS for window calculations ──
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()

    # ── Stage 1: YOLO tracking + optical flow ──
    all_frames, _ = track_and_score_frames(video_path, yolo, args.motion_threshold, args.yolo_skip)

    # ── Stage 2: Detect abnormal motion, extract dense bursts ──
    bursts = detect_motion_bursts(
        all_frames,
        motion_threshold=args.motion_threshold,
        dense_window_sec=args.dense_window,
        fps=fps,
    )

    if not bursts:
        print("\nNo anomalous motion detected. Video appears normal.")
        return

    # ── Stages 3 & 4: compact key-frame description + one final reasoning pass ──
    sampled_frames = select_key_frames_for_video(
        bursts,
        per_burst_max=args.frames_per_burst,
        max_total_frames=args.max_summary_frames,
    )

    print(
        f"\n[stage3] Describing {len(sampled_frames)} key frames "
        f"from {len(bursts)} burst(s)..."
    )
    descriptions = describe_burst_frames(
        sampled_frames, vlm, args.max_new_tokens, verbose=args.verbose
    )

    # Compute intelligence metrics for confidence calibration
    intel_metrics = compute_intelligence_metrics(descriptions, sampled_frames)

    print("[stage4] Generating final video summary...")
    final_reasoning = reason_over_video(descriptions, bursts, sampled_frames, vlm, args.max_new_tokens)
    print_video_summary(final_reasoning, bursts, intel_metrics)

    export = {
        "video_path": video_path,
        "n_motion_bursts": len(bursts),
        "sampled_frame_count": len(descriptions),
        "intelligence_metrics": {
            "flagged_frame_count": intel_metrics["flagged_frame_count"],
            "flag_consistency": round(intel_metrics["flag_consistency"], 3),
            "min_proximity_px": round(intel_metrics["min_proximity"], 1),
            "multi_person_frames": intel_metrics["multi_person_frames"],
        },
        "summary": {
            "video_summary": final_reasoning.get("video_summary", ""),
            "anomaly_score": int(final_reasoning.get("anomaly_score", 0)),
            "crime_type": final_reasoning.get("crime_type", "None"),
            "confidence": final_reasoning.get("confidence", "Low"),
            "justification": final_reasoning.get("justification", ""),
            "behavioral_trajectory": final_reasoning.get("behavioral_trajectory", ""),
            "temporal_indicators": final_reasoning.get("temporal_indicators", []),
            "important_events": final_reasoning.get("important_events", []),
            "confidence_note": final_reasoning.get("confidence_note", ""),
            "alert_recommended": bool(final_reasoning.get("alert_recommended", False)),
        },
        "key_frame_descriptions": descriptions,
    }

    # Persist alert and dispatch notifications (Telegram/Email/SMS) if configured.
    anomaly_score = int(final_reasoning.get("anomaly_score", 0))
    best_frame = max(sampled_frames, key=lambda f: f.motion).image if sampled_frames else None
    frame_paths: list[str] = []

    db = DB()
    alert_id = db.insert_alert(
        video_path=video_path,
        burst_start=bursts[0].frames[0].timestamp,
        burst_end=bursts[-1].frames[-1].timestamp,
        anomaly_score=anomaly_score,
        crime_type=final_reasoning.get("crime_type", "None"),
        confidence=final_reasoning.get("confidence", "Low"),
        justification=final_reasoning.get("justification", ""),
        video_summary=final_reasoning.get("video_summary", ""),
        frame_paths=frame_paths,
        full_payload=export,
    )

    dispatcher = AlertDispatcher.from_env()
    dispatcher.min_score_telegram = args.alert_threshold
    dispatcher.min_score_email = args.alert_threshold
    dispatch_result = dispatcher.dispatch(
        alert_id=alert_id,
        best_frame=best_frame,
        video_path=video_path,
        burst_start=bursts[0].frames[0].timestamp,
        burst_end=bursts[-1].frames[-1].timestamp,
        anomaly_score=anomaly_score,
        crime_type=final_reasoning.get("crime_type", "None"),
        confidence=final_reasoning.get("confidence", "Low"),
        justification=final_reasoning.get("justification", ""),
        video_summary=final_reasoning.get("video_summary", ""),
        important_events=final_reasoning.get("important_events", []),
        full_payload=export,
        n_bursts=len(bursts),
    )

    if dispatch_result.get("telegram_msg_id") and dispatch_result.get("telegram_chat_id"):
        db.update_alert_telegram(
            alert_id,
            dispatch_result["telegram_msg_id"],
            dispatch_result["telegram_chat_id"],
        )

    channels = dispatch_result.get("channels_sent", [])
    if channels:
        print(f"[alerts] Alert {alert_id} sent via: {', '.join(channels)}")
    else:
        print(f"[alerts] Alert {alert_id} stored. No channels were configured or threshold not met.")

    # ── Optional JSON export ──
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(export, f, indent=2)
        print(f"Results saved to {args.output_json}")


if __name__ == "__main__":
    main()
