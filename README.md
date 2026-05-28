<<<<<<< HEAD
# Did You Stop Talking — Takneek'25

Submission for the Takneek'25 inter-hall technical competition at IIT Kanpur, under the Pool Peshwas category.

This repository is a placeholder for the project code and materials for the "Did You Stop Talking" problem statement. The project involves detecting when a speaker has finished speaking using audio signal processing and speech activity detection techniques.

## Status

This repository is in preparation. The submission materials will be added here upon completion.

## Context

Takneek is the annual inter-hall technical championship of IIT Kanpur. The Pool Peshwas format involves coordinated group submissions across a defined problem statement.
=======
# Takneek Zenith PS 2025- "Did You Stop Talking?"

Implements the **WhisperX** paper pipeline (VoiceActivityDetection → batched Whisper transcription → forced phoneme alignment → Diarization to create feature rich segments → Assigning speaker ids to each segment → produce a CSV displaying start_time, end_time, speaker_labels and transcript text.

> Paper: *WhisperX: Time-Accurate Speech Transcription of Long-Form Audio* (Bain et al.)  
> Codebase used: https://github.com/m-bain/whisperx

## What this produces
Given a **single-channel 16kHz WAV** and speaker-count bounds `--nmin/--nmax`, it generates a CSV in the current directory named `audio_file_name.csv` with columns:

- `start_time` (s, 3 decimals)  
- `end_time` (s, 3 decimals)  
- `speaker_label` (`speaker_00`, `speaker_01`, …)  
- `transcript` (text)

**Overlapping speech** is supported: there may be multiple rows whose time ranges overlap, with different `speaker_label`s.

## How to implement?
```bash
conda create -n myenv python=3.10 -y
conda activate myenv
pip install -r requirements.txt
python generate_prediction.py -i ~/data/audio_file.wav --nmin 1 --nmax 4
```
The output CSV appears in the same directory as the script: `audio_file.csv`.

### Optional — To enable high-quality diarization
For highest quality overlapping-speaker attribution using pyannote inside WhisperX, set your (free) Hugging Face token as an env var before running:
```bash
export HUGGINGFACE_TOKEN=hf_XXXXXXXXXXXXXXXXXXXXXXXXXXXX
```
If no token is provided, the pipeline automatically falls back to a **free, local diarization** (ECAPA + spectral clustering).

> Note: `ffmpeg` binary is required by Whisper/WhisperX. Most Linux systems have it preinstalled; if not, install with your package manager (e.g., `sudo apt-get install ffmpeg`).

## Pipeline Functions Used 
- **VAD Cut & Merge** and **batched Whisper transcription** are handled by WhisperX exactly as in the paper to avoid boundary errors and enable speedups.  
- **Forced phoneme alignment** (wav2vec2-based/ CTC forced aligner based) yields accurate **word-level timestamps**.  
- **Diarization** attaches **speaker labels** to each word, then we assemble diarization turns into PS-format segments.
- The CLI is **minimal as per PS**: only `-i/--input`, `--nmin`, `--nmax`.
- We respect PS constraints (16 kHz mono). Audio is resampled if needed.

## Files
- `generate_prediction.py` — the main file which calls the different methods from the WhisperX pipeline starting from "load_model","load_audio", "load_align_model" (for speech-text alignment with word timestamps), "diarize" (via Pyannote backend) and "assign_word_speakers" (assigning speaker ids to segments).  
- `requirements.txt` — installs pinned dependencies including WhisperX from GitHub.  
- `utils/audio_utils.py` — safe loading/resampling to 16k monoaural audio.  
  - `utils/write_csv.py` — Writes and saves the csv for output prediction result by WhisperX.  
- `utils/feature_generation.py` — free diarization (ECAPA + spectral) used when `HUGGINGFACE_TOKEN` is not set or pyannote is unavailable.

## Notes
- We **do not charge** or call any paid services. All models/libraries are free/open.  
- If `--nmin == --nmax`, we try to enforce the exact number in diarization; otherwise we keep the discovered number within the provided range when feasible by merging very similar clusters.
>>>>>>> 719c876 (Update repository structure)
