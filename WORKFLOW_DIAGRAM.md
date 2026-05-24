# UCF-Crime Surveillance Pipeline - Detailed Workflow Diagram

## Complete System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                                                                                 │
│                        UCF-CRIME SURVEILLANCE SYSTEM                            │
│                                                                                 │
│  Purpose: Detect criminal activity in CCTV footage using AI vision models      │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## PART 1: Video Analysis Pipeline (ucf_crime_pipeline.py)

```
                            ┌──────────────────┐
                            │   INPUT VIDEO    │
                            │   video.mp4      │
                            └────────┬─────────┘
                                     │
                                     ▼
        ╔════════════════════════════════════════════════════════╗
        ║           INITIALIZATION PHASE                         ║
        ╠════════════════════════════════════════════════════════╣
        ║                                                        ║
        ║  1. load_yolo()                                        ║
        ║     └─> Downloads YOLOv8n.pt model                    ║
        ║     └─> Lightweight model for person detection        ║
        ║                                                        ║
        ║  2. load_vlm(model_name)                              ║
        ║     └─> Loads Gemma vision-language model             ║
        ║     └─> Checks VRAM:                                  ║
        ║         • If < 12GB → Enable 4-bit quantization       ║
        ║         • If >= 12GB → Full precision                 ║
        ║     └─> Falls back to CPU if no GPU                   ║
        ║                                                        ║
        ║  3. Get video metadata                                 ║
        ║     └─> Extract FPS for timestamp calculations        ║
        ║                                                        ║
        ╚════════════════════════════════════════════════════════╝
                                     │
                                     ▼
        ╔════════════════════════════════════════════════════════╗
        ║         STAGE 1: TRACKING + MOTION DETECTION           ║
        ║         Function: track_and_score_frames()             ║
        ╠════════════════════════════════════════════════════════╣
        ║                                                        ║
        ║  For each frame in video:                             ║
        ║                                                        ║
        ║    ┌─────────────────────────────────────────┐        ║
        ║    │  Step 1: Convert frame to grayscale     │        ║
        ║    │  Purpose: Prepare for optical flow      │        ║
        ║    └──────────────────┬──────────────────────┘        ║
        ║                       │                                ║
        ║                       ▼                                ║
        ║    ┌─────────────────────────────────────────┐        ║
        ║    │  Step 2: Optical Flow Computation       │        ║
        ║    │  compute_optical_flow_magnitude()       │        ║
        ║    │                                          │        ║
        ║    │  • Downscale to 320px width (speed!)    │        ║
        ║    │  • Farneback optical flow algorithm     │        ║
        ║    │  • Calculate motion magnitude           │        ║
        ║    │  • Returns: scalar motion value         │        ║
        ║    └──────────────────┬──────────────────────┘        ║
        ║                       │                                ║
        ║                       ▼                                ║
        ║    ┌─────────────────────────────────────────┐        ║
        ║    │  Step 3: YOLO Person Detection          │        ║
        ║    │  (Every Nth frame, default N=3)         │        ║
        ║    │                                          │        ║
        ║    │  • Run YOLOv8n on current frame         │        ║
        ║    │  • Filter for class 0 (person)          │        ║
        ║    │  • Extract bounding boxes [x1,y1,x2,y2] │        ║
        ║    │  • Cache boxes for skipped frames       │        ║
        ║    └──────────────────┬──────────────────────┘        ║
        ║                       │                                ║
        ║                       ▼                                ║
        ║    ┌─────────────────────────────────────────┐        ║
        ║    │  Step 4: Proximity Calculation          │        ║
        ║    │  compute_min_proximity()                │        ║
        ║    │                                          │        ║
        ║    │  • Find all person bounding boxes       │        ║
        ║    │  • Calculate center points              │        ║
        ║    │  • Compute minimum distance between     │        ║
        ║    │    any two people (pixels)              │        ║
        ║    │  • Low proximity = close interaction    │        ║
        ║    └──────────────────┬──────────────────────┘        ║
        ║                       │                                ║
        ║                       ▼                                ║
        ║    ┌─────────────────────────────────────────┐        ║
        ║    │  Step 5: Create FrameData Object        │        ║
        ║    │                                          │        ║
        ║    │  Stores:                                 │        ║
        ║    │  • Frame index & timestamp              │        ║
        ║    │  • RGB image (PIL)                      │        ║
        ║    │  • Bounding boxes                       │        ║
        ║    │  • Motion magnitude                     │        ║
        ║    │  • Number of people detected            │        ║
        ║    │  • Minimum proximity value              │        ║
        ║    └──────────────────┬──────────────────────┘        ║
        ║                       │                                ║
        ║              Loop repeats for all frames              ║
        ║                       │                                ║
        ╚═══════════════════════╪════════════════════════════════╝
                                │
                                ▼
                    ┌───────────────────────┐
                    │  OUTPUT:              │
                    │  • List of FrameData  │
                    │  • Global motion std  │
                    └───────────┬───────────┘
                                │
                                ▼
        ╔════════════════════════════════════════════════════════╗
        ║       STAGE 2: MOTION BURST DETECTION                  ║
        ║       Function: detect_motion_bursts()                 ║
        ╠════════════════════════════════════════════════════════╣
        ║                                                        ║
        ║  Step 1: Calculate Adaptive Threshold                 ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  • Get all motion values from frames    │          ║
        ║  │  • Calculate mean (μ) and std (σ)       │          ║
        ║  │  • Threshold = μ + (threshold * σ)      │          ║
        ║  │  • Default threshold = 2.0 std devs     │          ║
        ║  └────────────────┬────────────────────────┘          ║
        ║                   │                                    ║
        ║                   ▼                                    ║
        ║  Step 2: Identify Peak Motion Frames                  ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  • Find frames where motion > threshold │          ║
        ║  │  • These are "anomalous motion" frames  │          ║
        ║  └────────────────┬────────────────────────┘          ║
        ║                   │                                    ║
        ║                   ▼                                    ║
        ║  Step 3: Expand into Temporal Windows                 ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  For each peak frame:                   │          ║
        ║  │  • Expand ± dense_window_sec (1.5s)     │          ║
        ║  │  • Creates temporal context around peak │          ║
        ║  │                                          │          ║
        ║  │  Example:                                │          ║
        ║  │  Peak at t=10s, window=1.5s             │          ║
        ║  │  → Window: t=8.5s to t=11.5s            │          ║
        ║  └────────────────┬────────────────────────┘          ║
        ║                   │                                    ║
        ║                   ▼                                    ║
        ║  Step 4: Merge Overlapping Windows                    ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  • Sort all windows by start time       │          ║
        ║  │  • Merge if windows overlap             │          ║
        ║  │  • Result: coherent motion "bursts"     │          ║
        ║  └────────────────┬────────────────────────┘          ║
        ║                   │                                    ║
        ║                   ▼                                    ║
        ║  Step 5: Create MotionBurst Objects                   ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  For each merged window:                │          ║
        ║  │  • Extract all frames in window         │          ║
        ║  │  • Calculate peak_motion (max)          │          ║
        ║  │  • Calculate mean_motion (average)      │          ║
        ║  │  • Calculate duration                   │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ╚════════════════════════════════════════════════════════╝
                                │
                                ▼
                    ┌───────────────────────┐
                    │  OUTPUT:              │
                    │  List of MotionBurst  │
                    │  objects              │
                    └───────────┬───────────┘
                                │
                                ▼
        ╔════════════════════════════════════════════════════════╗
        ║       STAGE 2B: KEY FRAME SELECTION                    ║
        ║       Function: select_key_frames_for_video()          ║
        ╠════════════════════════════════════════════════════════╣
        ║                                                        ║
        ║  Purpose: Reduce VLM calls while keeping important    ║
        ║           frames from each burst                       ║
        ║                                                        ║
        ║  Step 1: Subsample Each Burst                         ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  subsample_burst(burst, max_frames=8)   │          ║
        ║  │                                          │          ║
        ║  │  • Sort frames by motion magnitude       │          ║
        ║  │  • Keep top N highest-motion frames     │          ║
        ║  │  • Re-sort chronologically              │          ║
        ║  └────────────────┬────────────────────────┘          ║
        ║                   │                                    ║
        ║                   ▼                                    ║
        ║  Step 2: Global Deduplication                         ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  • Collect candidates from all bursts    │          ║
        ║  │  • Remove duplicate frame indices        │          ║
        ║  │  • Keep highest-motion version           │          ║
        ║  └────────────────┬────────────────────────┘          ║
        ║                   │                                    ║
        ║                   ▼                                    ║
        ║  Step 3: Apply Global Cap                             ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  • If still > max_total_frames (12)     │          ║
        ║  │  • Keep frames with highest motion      │          ║
        ║  │  • Re-sort chronologically              │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ╚════════════════════════════════════════════════════════╝
                                │
                                ▼
                    ┌───────────────────────┐
                    │  OUTPUT:              │
                    │  ~8-12 key frames     │
                    │  (optimized for VLM)  │
                    └───────────┬───────────┘
                                │
                                ▼
        ╔════════════════════════════════════════════════════════╗
        ║       STAGE 3: VLM FRAME DESCRIPTION                   ║
        ║       Function: describe_burst_frames()                ║
        ╠════════════════════════════════════════════════════════╣
        ║                                                        ║
        ║  For each selected frame:                             ║
        ║                                                        ║
        ║  ┌──────────────────────────────────────────┐         ║
        ║  │  describe_frame()                        │         ║
        ║  │                                           │         ║
        ║  │  Input to VLM:                           │         ║
        ║  │  ┌────────────────────────────────┐      │         ║
        ║  │  │ SYSTEM_DESCRIBER prompt        │      │         ║
        ║  │  │ (Lines 61-93)                  │      │         ║
        ║  │  │                                 │      │         ║
        ║  │  │ Instructions:                   │      │         ║
        ║  │  │ - Describe setting/location     │      │         ║
        ║  │  │ - What people are doing         │      │         ║
        ║  │  │ - Physical interactions         │      │         ║
        ║  │  │ - Weapons (guns, knives)        │      │         ║
        ║  │  │ - Environmental events          │      │         ║
        ║  │  │   (explosions, fire, smoke)     │      │         ║
        ║  │  └────────────────────────────────┘      │         ║
        ║  │                                           │         ║
        ║  │  ┌────────────────────────────────┐      │         ║
        ║  │  │ USER_DESCRIBER_TEMPLATE        │      │         ║
        ║  │  │                                 │      │         ║
        ║  │  │ Contains:                       │      │         ║
        ║  │  │ - Frame image (PIL)             │      │         ║
        ║  │  │ - Timestamp                     │      │         ║
        ║  │  │ - Bounding boxes of people      │      │         ║
        ║  │  │ - JSON schema for response      │      │         ║
        ║  │  └────────────────────────────────┘      │         ║
        ║  │                                           │         ║
        ║  │  VLM processes image + prompt            │         ║
        ║  │                                           │         ║
        ║  │  Output JSON schema:                     │         ║
        ║  │  ┌────────────────────────────────┐      │         ║
        ║  │  │ {                               │      │         ║
        ║  │  │   "timestamp": 10.5,            │      │         ║
        ║  │  │   "setting": "elevator",        │      │         ║
        ║  │  │   "people": [                   │      │         ║
        ║  │  │     {                            │      │         ║
        ║  │  │       "id": 0,                   │      │         ║
        ║  │  │       "position": "foreground",  │      │         ║
        ║  │  │       "posture": "fighting",     │      │         ║
        ║  │  │       "carried_objects": []      │      │         ║
        ║  │  │     }                             │      │         ║
        ║  │  │   ],                              │      │         ║
        ║  │  │   "interactions": [               │      │         ║
        ║  │  │     "Person A punching Person B"  │      │         ║
        ║  │  │   ],                              │      │         ║
        ║  │  │   "environment": "...",           │      │         ║
        ║  │  │   "scene_state": "...",           │      │         ║
        ║  │  │   "flags": ["person being struck"]│      │         ║
        ║  │  │ }                                 │      │         ║
        ║  │  └────────────────────────────────┘      │         ║
        ║  └──────────────────────────────────────────┘         ║
        ║                                                        ║
        ║  Repeat for all 8-12 key frames                       ║
        ║                                                        ║
        ╚════════════════════════════════════════════════════════╝
                                │
                                ▼
                    ┌───────────────────────┐
                    │  OUTPUT:              │
                    │  List of frame        │
                    │  description dicts    │
                    └───────────┬───────────┘
                                │
                                ▼
        ╔════════════════════════════════════════════════════════╗
        ║    STAGE 4: INTELLIGENCE METRICS COMPUTATION           ║
        ║    Function: compute_intelligence_metrics()            ║
        ╠════════════════════════════════════════════════════════╣
        ║                                                        ║
        ║  Purpose: Calculate evidence strength to calibrate    ║
        ║           confidence in the final assessment          ║
        ║                                                        ║
        ║  Metric 1: Flag Consistency                           ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  • Count frames with concerning flags   │          ║
        ║  │  • Check keywords in:                   │          ║
        ║  │    - flags array                        │          ║
        ║  │    - interactions array                 │          ║
        ║  │    - scene_state text                   │          ║
        ║  │    - environment text                   │          ║
        ║  │  • flag_consistency = flagged / total   │          ║
        ║  │                                          │          ║
        ║  │  Example:                                │          ║
        ║  │  5 out of 10 frames flagged = 50%       │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ║  Metric 2: Strong Evidence Detection                  ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  Keywords indicating clear violence:     │          ║
        ║  │  • punch, kick, striking, headlock      │          ║
        ║  │  • gun, firearm, gunshot, muzzle flash  │          ║
        ║  │  • explosion, blast, fireball           │          ║
        ║  │  • blood, victim, restrained            │          ║
        ║  │                                          │          ║
        ║  │  Count frames with these terms           │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ║  Metric 3: Critical Event Detection                   ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  Single-frame critical events:          │          ║
        ║  │  • muzzle flash                         │          ║
        ║  │  • gunshot, gunfire                     │          ║
        ║  │  • explosion, fireball, detonation      │          ║
        ║  │                                          │          ║
        ║  │  These override low consistency rules    │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ║  Metric 4: Proximity Analysis                         ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  • Find minimum proximity across frames │          ║
        ║  │  • Low value = close interaction        │          ║
        ║  │  • High value = people far apart        │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ║  Metric 5: Multi-Person Frame Count                   ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  • Count frames with 2+ people          │          ║
        ║  │  • Required for interpersonal crimes    │          ║
        ║  │    (assault, fighting, robbery)         │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ╚════════════════════════════════════════════════════════╝
                                │
                                ▼
        ╔════════════════════════════════════════════════════════╗
        ║       STAGE 4B: TEMPORAL REASONING                     ║
        ║       Function: reason_over_video()                    ║
        ╠════════════════════════════════════════════════════════╣
        ║                                                        ║
        ║  Step 1: Build Sequence Text                          ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  build_sequence_text()                  │          ║
        ║  │                                          │          ║
        ║  │  Concatenates all frame descriptions:   │          ║
        ║  │  [t=8.5s] [elevator] Two people in      │          ║
        ║  │           physical altercation...       │          ║
        ║  │  [t=9.2s] [elevator] Person A pushing   │          ║
        ║  │           Person B against wall...      │          ║
        ║  │  [t=10.1s] ...                          │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ║  Step 2: Prepare VLM Input                            ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  SYSTEM_REASONER prompt                 │          ║
        ║  │  (Lines 95-203)                         │          ║
        ║  │                                          │          ║
        ║  │  Instructions:                           │          ║
        ║  │  - Synthesize frame descriptions        │          ║
        ║  │  - Identify behavioral trajectory       │          ║
        ║  │  - Calculate anomaly score (0-3)        │          ║
        ║  │  - Determine crime type                 │          ║
        ║  │  - Assess confidence                    │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  USER_REASONER_TEMPLATE                 │          ║
        ║  │                                          │          ║
        ║  │  Includes:                               │          ║
        ║  │  - Sequence text (all descriptions)     │          ║
        ║  │  - Motion statistics (peak, mean)       │          ║
        ║  │  - Duration and frame count             │          ║
        ║  │  - Intelligence metrics:                │          ║
        ║  │    * flag_consistency (50%)             │          ║
        ║  │    * min_proximity (120px)              │          ║
        ║  │    * multi_person_frames (8/10)         │          ║
        ║  │    * flagged_frame_count (5/10)         │          ║
        ║  │  - Scoring guidance based on metrics    │          ║
        ║  │  - JSON output schema                   │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ║  Step 3: VLM Reasoning                                ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  VLM analyzes complete sequence and     │          ║
        ║  │  generates structured assessment        │          ║
        ║  │                                          │          ║
        ║  │  Output JSON:                            │          ║
        ║  │  {                                       │          ║
        ║  │    "video_summary": "Two men in         │          ║
        ║  │       elevator engaged in physical      │          ║
        ║  │       altercation...",                   │          ║
        ║  │    "behavioral_trajectory": "...",       │          ║
        ║  │    "important_events": [                 │          ║
        ║  │      {                                   │          ║
        ║  │        "time": "~9.2s",                  │          ║
        ║  │        "event": "Person shoved",         │          ║
        ║  │        "severity": "High"                │          ║
        ║  │      }                                   │          ║
        ║  │    ],                                    │          ║
        ║  │    "temporal_indicators": [],            │          ║
        ║  │    "anomaly_score": 2,                   │          ║
        ║  │    "crime_type": "Assault",              │          ║
        ║  │    "confidence": "Medium",               │          ║
        ║  │    "justification": "50% flag            │          ║
        ║  │       consistency with close             │          ║
        ║  │       proximity...",                     │          ║
        ║  │    "confidence_note": "...",             │          ║
        ║  │    "alert_recommended": true             │          ║
        ║  │  }                                       │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ║  Step 4: Post-Processing Rules                        ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  Safety checks to prevent false positives│         ║
        ║  │                                          │          ║
        ║  │  Rule 1: Low Flag Consistency            │          ║
        ║  │  IF flag_consistency < 20%               │          ║
        ║  │     AND anomaly_score >= 2               │          ║
        ║  │     AND no strong_evidence               │          ║
        ║  │  THEN cap anomaly_score = 1              │          ║
        ║  │                                          │          ║
        ║  │  Rule 2: No Multi-Person for            │          ║
        ║  │          Interpersonal Crime             │          ║
        ║  │  IF multi_person_frames == 0             │          ║
        ║  │     AND crime_type in [Abuse, Assault,  │          ║
        ║  │         Fighting, Robbery, Arrest]       │          ║
        ║  │     AND no strong_evidence               │          ║
        ║  │  THEN cap anomaly_score = 1              │          ║
        ║  │                                          │          ║
        ║  │  Exception:                              │          ║
        ║  │  IF strong_evidence_frames >= 2 OR       │          ║
        ║  │     critical_event_frames >= 1           │          ║
        ║  │  THEN skip rules (keep VLM score)        │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ╚════════════════════════════════════════════════════════╝
                                │
                                ▼
                    ┌───────────────────────┐
                    │  OUTPUT:              │
                    │  Final assessment     │
                    │  with calibrated      │
                    │  anomaly score        │
                    └───────────┬───────────┘
                                │
                                ▼
        ╔════════════════════════════════════════════════════════╗
        ║           DATABASE PERSISTENCE                         ║
        ║           db.insert_alert()                            ║
        ╠════════════════════════════════════════════════════════╣
        ║                                                        ║
        ║  Insert into 'alerts' table:                          ║
        ║  ┌─────────────────────────────────────────┐          ║
        ║  │  • video_path                           │          ║
        ║  │  • burst_start, burst_end timestamps    │          ║
        ║  │  • anomaly_score (0-3)                  │          ║
        ║  │  • crime_type                           │          ║
        ║  │  • confidence (Low/Medium/High)         │          ║
        ║  │  • justification text                   │          ║
        ║  │  • video_summary                        │          ║
        ║  │  • frame_paths (JSON array)             │          ║
        ║  │  • full_payload (complete JSON export)  │          ║
        ║  │  • created_at timestamp                 │          ║
        ║  └─────────────────────────────────────────┘          ║
        ║                                                        ║
        ║  Returns: alert_id (integer primary key)              ║
        ║                                                        ║
        ╚════════════════════════════════════════════════════════╝
                                │
                                ▼
                                
```

---

## PART 2: Multi-Channel Alert System

```
                                │
                                │  (alert_id from database)
                                ▼
        ╔════════════════════════════════════════════════════════╗
        ║           ALERT DISPATCHER                             ║
        ║           dispatcher.dispatch()                        ║
        ╠════════════════════════════════════════════════════════╣
        ║                                                        ║
        ║  Input:                                                ║
        ║  • alert_id, video_path, timestamps                   ║
        ║  • anomaly_score, crime_type, confidence              ║
        ║  • justification, video_summary, events               ║
        ║  • best_frame (PIL Image - highest motion)            ║
        ║  • full_payload (JSON)                                ║
        ║                                                        ║
        ╚════════════════════════════════════════════════════════╝
                                │
                                │
            ┌───────────────────┼───────────────────┐
            │                   │                   │
            ▼                   ▼                   ▼
    ┌───────────────┐   ┌───────────────┐   ┌───────────────┐
    │   TELEGRAM    │   │     EMAIL     │   │      SMS      │
    │   (Primary)   │   │   (Report)    │   │ (Escalation)  │
    └───────┬───────┘   └───────┬───────┘   └───────┬───────┘
            │                   │                   │
            │                   │                   │
            ▼                   ▼                   ▼
            
╔═══════════════════════╗  ╔═══════════════════╗  ╔═══════════════════╗
║   TELEGRAM ALERTER    ║  ║   EMAIL ALERTER   ║  ║    SMS ALERTER    ║
╠═══════════════════════╣  ╠═══════════════════╣  ╠═══════════════════╣
║                       ║  ║                   ║  ║                   ║
║ Threshold:            ║  ║ Threshold:        ║  ║ Threshold:        ║
║ anomaly_score >= 2    ║  ║ anomaly_score >= 2║  ║ anomaly_score == 3║
║                       ║  ║                   ║  ║ (Highest only)    ║
║ ─────────────────────║  ║ ───────────────── ║  ║ ───────────────── ║
║                       ║  ║                   ║  ║                   ║
║ send_alert():         ║  ║ send_alert():     ║  ║ send_alert():     ║
║                       ║  ║                   ║  ║                   ║
║ 1. Build caption:     ║  ║ 1. Build HTML:    ║  ║ 1. Build SMS:     ║
║    ┌───────────────┐  ║  ║    ┌───────────┐  ║  ║    ┌──────────┐  ║
║    │ 🚨 SUSPICIOUS │  ║  ║    │<html>     │  ║  ║    │🚨 ALERT  │  ║
║    │ (score 2/3)   │  ║  ║    │ Alert #123│  ║  ║    │ #123     │  ║
║    │               │  ║  ║    │ Assault   │  ║  ║    │ Assault  │  ║
║    │ 🎥 File:      │  ║  ║    │ detected  │  ║  ║    │ detected │  ║
║    │   video.mp4   │  ║  ║    │           │  ║  ║    │ Check TG │  ║
║    │ ⏱ 8.5s→11.5s │  ║  ║    │ Table with│  ║  ║    └──────────┘  ║
║    │ 🔍 Assault    │  ║  ║    │ metadata  │  ║  ║                   ║
║    │ 📊 Medium     │  ║  ║    │           │  ║  ║ 2. For each #:    ║
║    │ 💬 Summary... │  ║  ║    │ Events    │  ║  ║    POST to Twilio ║
║    │ 🆔 Alert #123 │  ║  ║    │ table     │  ║  ║    API            ║
║    └───────────────┘  ║  ║    └───────────┘  ║  ║                   ║
║                       ║  ║                   ║  ║ 3. Return success ║
║ 2. Build inline       ║  ║ 2. Attach JSON:   ║  ║                   ║
║    keyboard:          ║  ║    alert_123.json ║  ║                   ║
║    ┌───────────────┐  ║  ║    (full payload) ║  ║                   ║
║    │ ✓ Correct     │  ║  ║                   ║  ║                   ║
║    │ ✗ False alarm │  ║  ║ 3. Try SendGrid   ║  ║                   ║
║    │ ✎ Wrong label │  ║  ║    If fail:       ║  ║                   ║
║    └───────────────┘  ║  ║    Fallback SMTP  ║  ║                   ║
║    Each button has:   ║  ║                   ║  ║                   ║
║    callback_data:     ║  ║ 4. Return success ║  ║                   ║
║    "fb:123:correct"   ║  ║                   ║  ║                   ║
║                       ║  ║                   ║  ║                   ║
║ 3. Send photo:        ║  ║                   ║  ║                   ║
║    • best_frame (JPG) ║  ║                   ║  ║                   ║
║    • caption          ║  ║                   ║  ║                   ║
║    • inline keyboard  ║  ║                   ║  ║                   ║
║                       ║  ║                   ║  ║                   ║
║ 4. Return:            ║  ║                   ║  ║                   ║
║    (message_id,       ║  ║                   ║  ║                   ║
║     chat_id)          ║  ║                   ║  ║                   ║
║                       ║  ║                   ║  ║                   ║
╚═══════════════════════╝  ╚═══════════════════╝  ╚═══════════════════╝
            │                       │                       │
            │                       │                       │
            └───────────────────────┴───────────────────────┘
                                    │
                                    ▼
                        ┌───────────────────────┐
                        │ Update database with  │
                        │ Telegram message IDs  │
                        │ for feedback routing  │
                        └───────────┬───────────┘
                                    │
                                    ▼
                        ┌───────────────────────┐
                        │ Print summary:        │
                        │ "Alert sent via:      │
                        │  telegram, email"     │
                        └───────────────────────┘
```

---

## PART 3: Telegram Feedback Loop

```
╔═════════════════════════════════════════════════════════════════════╗
║                                                                     ║
║              TELEGRAM BOT WEBHOOK SERVER                            ║
║              (alerts/telegram_bot.py)                               ║
║                                                                     ║
║  Running as: python -m alerts.telegram_bot [--poll]                ║
║                                                                     ║
╚═════════════════════════════════════════════════════════════════════╝

                    Telegram sends webhook POST
                              │
                              ▼
                ┌──────────────────────────┐
                │  POST /tg_webhook        │
                │  Receives JSON body      │
                └────────────┬─────────────┘
                             │
                             │
            ┌────────────────┴────────────────┐
            │                                 │
            ▼                                 ▼
    ┌───────────────┐               ┌────────────────┐
    │ callback_query│               │    message     │
    │ (button press)│               │  (text input)  │
    └───────┬───────┘               └────────┬───────┘
            │                                 │
            ▼                                 ▼
  ┌─────────────────┐               ┌────────────────┐
  │ handle_callback │               │ handle_message │
  │                 │               │  (logs only)   │
  └────────┬────────┘               └────────────────┘
           │
           │ Parse callback_data
           │
           ├─────────────────┬─────────────────┐
           │                 │                 │
           ▼                 ▼                 ▼
    ┌──────────┐      ┌──────────┐     ┌──────────┐
    │fb:123:   │      │fb:123:   │     │fb:123:   │
    │correct   │      │false_    │     │wrong_    │
    │          │      │alarm     │     │label     │
    └────┬─────┘      └────┬─────┘     └────┬─────┘
         │                 │                 │
         │                 │                 │
         └─────────────────┴─────────────────┘
                           │
                           ▼
           ╔═══════════════════════════════════════════╗
           ║       FEEDBACK AGENT                      ║
           ║       agent.process_feedback()            ║
           ╠═══════════════════════════════════════════╣
           ║                                           ║
           ║  Step 1: Insert into 'feedback' table    ║
           ║  ┌─────────────────────────────────┐     ║
           ║  │ alert_id: 123                   │     ║
           ║  │ feedback_type: "correct"        │     ║
           ║  │ corrected_label: null           │     ║
           ║  │ reviewer: "@username"           │     ║
           ║  │ notes: null                     │     ║
           ║  │ created_at: timestamp           │     ║
           ║  └─────────────────────────────────┘     ║
           ║                                           ║
           ║  Step 2: Fetch original alert             ║
           ║  ┌─────────────────────────────────┐     ║
           ║  │ SELECT * FROM alerts            │     ║
           ║  │ WHERE id = 123                  │     ║
           ║  └─────────────────────────────────┘     ║
           ║                                           ║
           ║  Step 3: Determine ground truth label    ║
           ║  ┌─────────────────────────────────┐     ║
           ║  │ IF feedback = "false_alarm"     │     ║
           ║  │    correct_label = "None"       │     ║
           ║  │    anomaly_score = 0            │     ║
           ║  │                                  │     ║
           ║  │ ELIF feedback = "wrong_label"   │     ║
           ║  │    correct_label = corrected    │     ║
           ║  │    anomaly_score = original     │     ║
           ║  │                                  │     ║
           ║  │ ELSE (feedback = "correct")     │     ║
           ║  │    correct_label = crime_type   │     ║
           ║  │    anomaly_score = original     │     ║
           ║  └─────────────────────────────────┘     ║
           ║                                           ║
           ║  Step 4: Create training pairs            ║
           ║  ┌─────────────────────────────────┐     ║
           ║  │ For each frame_path in alert:   │     ║
           ║  │                                  │     ║
           ║  │ INSERT INTO training_pairs:     │     ║
           ║  │   alert_id: 123                 │     ║
           ║  │   frame_path: "path/frame.jpg"  │     ║
           ║  │   bboxes: []                    │     ║
           ║  │   correct_label: "Assault"      │     ║
           ║  │   anomaly_score: 2              │     ║
           ║  │   used_in_batch: 0              │     ║
           ║  │   batch_id: null                │     ║
           ║  └─────────────────────────────────┘     ║
           ║                                           ║
           ║  Step 5: Return result                    ║
           ║  ┌─────────────────────────────────┐     ║
           ║  │ {                                │     ║
           ║  │   "feedback_id": 456,            │     ║
           ║  │   "alert_id": 123,               │     ║
           ║  │   "training_pairs_created": 3,   │     ║
           ║  │   "correct_label": "Assault",    │     ║
           ║  │   "status": "ok"                 │     ║
           ║  │ }                                │     ║
           ║  └─────────────────────────────────┘     ║
           ║                                           ║
           ╚═══════════════════════════════════════════╝
                           │
                           ▼
           ╔═══════════════════════════════════════════╗
           ║       TELEGRAM ACKNOWLEDGEMENT            ║
           ╠═══════════════════════════════════════════╣
           ║                                           ║
           ║  1. Remove inline keyboard from           ║
           ║     original message (editMessageReplyMarkup)║
           ║                                           ║
           ║  2. Send confirmation message:            ║
           ║     ┌───────────────────────────────┐    ║
           ║     │ ✅ Alert 123 — Marked as      │    ║
           ║     │    correct. Training pair     │    ║
           ║     │    saved.                     │    ║
           ║     └───────────────────────────────┘    ║
           ║                                           ║
           ║  Special case: "wrong_label" feedback    ║
           ║  3. Send crime type picker:               ║
           ║     ┌───────────────────────────────┐    ║
           ║     │ What is the correct crime     │    ║
           ║     │ type?                         │    ║
           ║     │                               │    ║
           ║     │ [Abuse] [Arrest] [Arson]      │    ║
           ║     │ [Assault] [Burglary] [Explosion]│  ║
           ║     │ [Fighting] [RoadAccident]     │    ║
           ║     │ [Robbery] [Shooting]          │    ║
           ║     │ [Shoplifting] [Stealing]      │    ║
           ║     │ [Vandalism]                   │    ║
           ║     └───────────────────────────────┘    ║
           ║                                           ║
           ║     Each button has callback_data:       ║
           ║     "label:123:Assault"                  ║
           ║                                           ║
           ╚═══════════════════════════════════════════╝
                           │
                           │ (when crime type selected)
                           ▼
           ╔═══════════════════════════════════════════╗
           ║    PROCESS CORRECTED LABEL                ║
           ╠═══════════════════════════════════════════╣
           ║                                           ║
           ║  1. Parse: "label:123:Assault"            ║
           ║                                           ║
           ║  2. Call agent.process_feedback():        ║
           ║     feedback_type = "wrong_label"         ║
           ║     corrected_label = "Assault"           ║
           ║                                           ║
           ║  3. Creates training pairs with correct   ║
           ║     label                                 ║
           ║                                           ║
           ║  4. Send final confirmation:              ║
           ║     ┌───────────────────────────────┐    ║
           ║     │ ✅ Label for alert 123        │    ║
           ║     │    corrected to Assault.      │    ║
           ║     │    Training pair saved.       │    ║
           ║     └───────────────────────────────┘    ║
           ║                                           ║
           ╚═══════════════════════════════════════════╝
```

---

## PART 4: Future Training Loop (Conceptual)

```
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║               CONTINUOUS IMPROVEMENT LOOP                            ║
║               (Not yet implemented, database ready)                  ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝


    ┌─────────────────────────────────────────────────────────┐
    │  TRIGGER: Check pending training pairs periodically     │
    └────────────────────────┬────────────────────────────────┘
                             │
                             ▼
        ╔════════════════════════════════════════════════════╗
        ║  db.get_pending_training_pairs(min_pairs=50)       ║
        ╠════════════════════════════════════════════════════╣
        ║                                                    ║
        ║  Query:                                            ║
        ║  SELECT * FROM training_pairs                      ║
        ║  WHERE used_in_batch = 0                           ║
        ║                                                    ║
        ║  IF count < 50:                                    ║
        ║     Return empty (wait for more feedback)          ║
        ║  ELSE:                                             ║
        ║     Return all unused pairs                        ║
        ║                                                    ║
        ╚════════════════════════════════════════════════════╝
                             │
                             ▼ (50+ pairs ready)
        ╔════════════════════════════════════════════════════╗
        ║          LORA FINE-TUNING                          ║
        ╠════════════════════════════════════════════════════╣
        ║                                                    ║
        ║  1. Generate batch_id (timestamp-based UUID)       ║
        ║                                                    ║
        ║  2. Insert LoRA batch record:                      ║
        ║     INSERT INTO lora_batches                       ║
        ║     (batch_id, n_pairs, base_model, status)        ║
        ║     VALUES (batch_id, 50, "gemma-3n", "queued")    ║
        ║                                                    ║
        ║  3. Prepare training dataset:                      ║
        ║     • Load frames from frame_paths                 ║
        ║     • Create (image, label) pairs                  ║
        ║     • Format for HuggingFace Trainer               ║
        ║                                                    ║
        ║  4. Train LoRA adapter:                            ║
        ║     • Low-rank adaptation of VLM                   ║
        ║     • Learns from corrected examples               ║
        ║     • Saves adapter weights                        ║
        ║                                                    ║
        ║  5. Update batch status:                           ║
        ║     UPDATE lora_batches                            ║
        ║     SET status = "done",                           ║
        ║         adapter_path = "path/to/adapter",          ║
        ║         metrics = JSON                             ║
        ║     WHERE batch_id = batch_id                      ║
        ║                                                    ║
        ║  6. Mark training pairs as used:                   ║
        ║     UPDATE training_pairs                          ║
        ║     SET used_in_batch = 1,                         ║
        ║         batch_id = batch_id                        ║
        ║     WHERE id IN (pair_ids)                         ║
        ║                                                    ║
        ╚════════════════════════════════════════════════════╝
                             │
                             ▼
        ╔════════════════════════════════════════════════════╗
        ║          PROMPT EVOLUTION                          ║
        ╠════════════════════════════════════════════════════╣
        ║                                                    ║
        ║  1. Monitor false alarm rate:                      ║
        ║     rate = db.false_alarm_rate(window_days=7)      ║
        ║                                                    ║
        ║  2. IF rate > threshold (e.g., 30%):               ║
        ║     • Analyze false_alarm patterns                 ║
        ║     • Identify common scenarios                    ║
        ║     • Update SYSTEM_REASONER prompt                ║
        ║       to address patterns                          ║
        ║                                                    ║
        ║  3. Save new prompt version:                       ║
        ║     INSERT INTO prompt_versions                    ║
        ║     (version, system_describer,                    ║
        ║      system_reasoner, change_reason,               ║
        ║      false_alarm_rate)                             ║
        ║                                                    ║
        ║  4. A/B test:                                      ║
        ║     • Run next N videos with new prompt            ║
        ║     • Compare false_alarm_rate                     ║
        ║     • Keep better version                          ║
        ║                                                    ║
        ╚════════════════════════════════════════════════════╝
                             │
                             ▼
        ╔════════════════════════════════════════════════════╗
        ║          WEEKLY DIGEST                             ║
        ╠════════════════════════════════════════════════════╣
        ║                                                    ║
        ║  telegram.send_weekly_digest(stats):               ║
        ║                                                    ║
        ║  ┌──────────────────────────────────────┐          ║
        ║  │ 📊 Weekly Surveillance Digest        │          ║
        ║  │                                       │          ║
        ║  │ Total alerts     : 45                │          ║
        ║  │ Feedback received: 38                │          ║
        ║  │ False alarm rate : 18.2%             │          ║
        ║  │ Training pairs   : 12 pending        │          ║
        ║  │ LoRA runs done   : 3                 │          ║
        ║  │ Prompt versions  : 2                 │          ║
        ║  └──────────────────────────────────────┘          ║
        ║                                                    ║
        ╚════════════════════════════════════════════════════╝
```

---

## Database Schema Summary

```
╔══════════════════════════════════════════════════════════════════════╗
║                        SQLITE DATABASE                               ║
║                     surveillance.db (WAL mode)                       ║
╚══════════════════════════════════════════════════════════════════════╝

┌─────────────────────────────────────────────────────────────────────┐
│  TABLE: alerts                                                      │
├─────────────────────────────────────────────────────────────────────┤
│  Purpose: Store every generated alert with full context            │
│                                                                     │
│  Columns:                                                           │
│  • id (PK)                - Auto-increment                          │
│  • created_at             - Timestamp                               │
│  • video_path             - Input video file                        │
│  • burst_start, burst_end - Temporal window (seconds)               │
│  • anomaly_score          - 0-3 risk score                          │
│  • crime_type             - UCF-Crime category or "None"            │
│  • confidence             - Low/Medium/High                         │
│  • justification          - Reasoning text                          │
│  • video_summary          - VLM-generated summary                   │
│  • frame_paths            - JSON array of saved frame images        │
│  • full_payload           - Complete JSON export                    │
│  • telegram_msg_id        - For editing/replying                    │
│  • telegram_chat_id       - For routing feedback                    │
│  • alert_sent_via         - JSON: ["telegram", "email", "sms"]      │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  TABLE: feedback                                                    │
├─────────────────────────────────────────────────────────────────────┤
│  Purpose: Human feedback events from Telegram buttons               │
│                                                                     │
│  Columns:                                                           │
│  • id (PK)                - Auto-increment                          │
│  • created_at             - Timestamp                               │
│  • alert_id (FK)          - Links to alerts table                   │
│  • feedback_type          - "correct"|"false_alarm"|"wrong_label"   │
│  • corrected_label        - Only for wrong_label feedback           │
│  • reviewer               - Telegram username                       │
│  • notes                  - Optional text notes                     │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  TABLE: training_pairs                                              │
├─────────────────────────────────────────────────────────────────────┤
│  Purpose: Accumulate (image, label) pairs for LoRA fine-tuning      │
│                                                                     │
│  Columns:                                                           │
│  • id (PK)                - Auto-increment                          │
│  • created_at             - Timestamp                               │
│  • alert_id (FK)          - Source alert                            │
│  • frame_path             - Path to saved frame image               │
│  • bboxes                 - JSON: person bounding boxes             │
│  • correct_label          - Ground truth crime type                 │
│  • anomaly_score          - Ground truth score (0-3)                │
│  • used_in_batch          - 0 = pending, 1 = consumed               │
│  • batch_id               - Which LoRA run used this pair           │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  TABLE: prompt_versions                                             │
├─────────────────────────────────────────────────────────────────────┤
│  Purpose: Version control for system prompts (A/B testing)          │
│                                                                     │
│  Columns:                                                           │
│  • id (PK)                - Auto-increment                          │
│  • created_at             - Timestamp                               │
│  • version                - Version string (v1.0, v1.1, etc.)       │
│  • system_describer       - Full prompt text                        │
│  • system_reasoner        - Full prompt text                        │
│  • change_reason          - Why this version was created            │
│  • false_alarm_rate       - Measured rate before evolution          │
│  • performance_notes      - A/B test results                        │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  TABLE: false_alarm_patterns                                        │
├─────────────────────────────────────────────────────────────────────┤
│  Purpose: Detected patterns in false alarms for prompt improvement  │
│                                                                     │
│  Columns:                                                           │
│  • id (PK)                - Auto-increment                          │
│  • created_at             - Timestamp                               │
│  • pattern_key            - Identifier (e.g., "loading_dock")       │
│  • description            - Human-readable pattern description      │
│  • occurrence_count       - How many times seen                     │
│  • injected_into_prompt   - 0 = not yet, 1 = added to prompt       │
│  • example_alert_ids      - JSON array of alert IDs                 │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  TABLE: lora_batches                                                │
├─────────────────────────────────────────────────────────────────────┤
│  Purpose: Track LoRA fine-tuning runs                               │
│                                                                     │
│  Columns:                                                           │
│  • id (PK)                - Auto-increment                          │
│  • created_at             - Timestamp                               │
│  • batch_id (UNIQUE)      - UUID for this run                       │
│  • n_pairs                - Number of training pairs used           │
│  • base_model             - Model being fine-tuned                  │
│  • adapter_path           - Saved LoRA adapter weights              │
│  • status                 - "queued"|"running"|"done"|"failed"      │
│  • metrics                - JSON: loss, accuracy, etc.              │
└─────────────────────────────────────────────────────────────────────┘

Indexes:
• idx_feedback_alert   ON feedback(alert_id)
• idx_training_used    ON training_pairs(used_in_batch)
• idx_alerts_score     ON alerts(anomaly_score)
```

---

## Environment Variables Flow

```
┌───────────────────────────────────────────────────────────────────┐
│  .env file (never commit!)                                        │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│  # Telegram                                                       │
│  TELEGRAM_BOT_TOKEN=1234567890:ABCdefGHIjklMNOpqrsTUVwxyz        │
│  TELEGRAM_CHAT_ID=-1001234567890                                 │
│                                                                   │
│  # Email (SendGrid)                                               │
│  SENDGRID_API_KEY=SG.xxxxxxxxxxxxx                               │
│  ALERT_EMAIL_FROM=alerts@yourdomain.com                          │
│  ALERT_EMAIL_TO=user1@example.com,user2@example.com              │
│                                                                   │
│  # Email (SMTP fallback)                                          │
│  SMTP_HOST=smtp.gmail.com                                        │
│  SMTP_PORT=587                                                   │
│  SMTP_USER=your_email@gmail.com                                  │
│  SMTP_PASS=app_specific_password                                 │
│                                                                   │
│  # SMS (Twilio)                                                   │
│  TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx           │
│  TWILIO_AUTH_TOKEN=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx              │
│  TWILIO_FROM_NUMBER=+1234567890                                  │
│  ALERT_SMS_TO=+1234567890,+0987654321                            │
│                                                                   │
│  # Bot server                                                     │
│  BOT_PORT=8080                                                   │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
                               │
                               │ loaded by AlertDispatcher.from_env()
                               ▼
            ┌──────────────────────────────────────┐
            │  AlertDispatcher                     │
            │  ──────────────────                  │
            │  • telegram: TelegramAlerter         │
            │  • email: EmailAlerter               │
            │  • sms: SMSAlerter                   │
            │  • min_score_telegram: 2             │
            │  • min_score_email: 2                │
            │  • min_score_sms: 3                  │
            └──────────────────────────────────────┘
```

---

## Simple Explanation Summary

### What This System Does:

1. **Watches Videos**: Takes CCTV footage and looks for suspicious activity
2. **Smart Detection**: Uses AI to understand what's happening in the video
3. **Risk Scoring**: Assigns a score from 0 (normal) to 3 (dangerous)
4. **Multi-Channel Alerts**: Sends notifications via Telegram (with photo), Email (detailed report), and SMS (emergencies only)
5. **Human Feedback**: Security personnel can mark alerts as correct/wrong via Telegram buttons
6. **Continuous Learning**: Saves feedback to improve future detection accuracy

### Key Innovation:

**Two-stage VLM approach**:
- Stage 1: VLM describes each frame independently ("what do I see?")
- Stage 2: VLM reasons over the sequence ("what happened over time?")

This catches both instantaneous events (gunshot) and temporal patterns (escalating fight).

### The Feedback Loop:

```
Video → Detection → Alert → Human Reviews → Feedback → Training Data → Improved Model
   ↑                                                                          │
   └──────────────────────────────────────────────────────────────────────────┘
```

Every corrected alert becomes training data to make the system smarter!
