import argparse
import os
import whisperx
import pandas as pd

# Hugging Face token (make sure it's set in env vars)
HF_TOKEN = os.environ.get("HUGGINGFACE_TOKEN")

# Model/device settings
DEVICE = "cpu"  # or "cpu" if no GPU
BATCH_SIZE = 16
COMPUTE_TYPE = "int8"  # use "int8" if running out of memory

import subprocess

# Run the dependency installation script at the very beginning
script_path = os.path.join(os.path.dirname(__file__), "install_dependencies.sh")
if os.path.exists(script_path):
    subprocess.run(["bash", script_path], check=True)
else:
    print("⚠️ install_dependencies.sh not found, skipping dependency installation")



def diarize_and_transcribe(audio_file, min_speakers=1, max_speakers=3):
    """Transcribe + diarize an audio file and return annotated segments."""
    model_dir = "./"
    model = whisperx.load_model("small", DEVICE, compute_type=COMPUTE_TYPE, download_root=model_dir)

    # Load & transcribe
    audio = whisperx.load_audio(audio_file)
    result = model.transcribe(audio, batch_size=BATCH_SIZE)

    # Alignment
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=DEVICE)
    result = whisperx.align(result["segments"], model_a, metadata, audio, DEVICE, return_char_alignments=False)

    # Diarization
    diarize_model = whisperx.diarize.DiarizationPipeline(use_auth_token=HF_TOKEN, device=DEVICE)
    diarize_segments = diarize_model(audio, min_speakers=min_speakers, max_speakers=max_speakers)

    # Assign speakers
    result = whisperx.assign_word_speakers(diarize_segments, result)

    return result["segments"]
    

def merge_segments(segments):
    """Merge words into speaker-labeled sentence segments."""
    merged = []
    current_segment = None

    for seg in segments:
        for word_info in seg.get("words", []):
            word = word_info.get("word", "")
            start = word_info.get("start")
            end = word_info.get("end")
            speaker = word_info.get("speaker", "unknown")

            if current_segment is None:
                current_segment = {
                    "start": start,
                    "end": end,
                    "transcript": word,
                    "speaker": speaker
                }
            elif speaker == current_segment["speaker"]:
                current_segment["transcript"] += " " + word
                current_segment["end"] = end
            else:
                merged.append(current_segment)
                current_segment = {
                    "start": start,
                    "end": end,
                    "transcript": word,
                    "speaker": speaker
                }

    if current_segment:
        merged.append(current_segment)

    return merged


def save_to_csv(segments, output_csv):
    """Save processed segments to CSV with required format."""
    data = []
    for seg in segments:
        if seg["start"] is None or seg["end"] is None:
            continue
        data.append({
            "start_time": round(seg["start"], 3),
            "end_time": round(seg["end"], 3),
            "speaker_label": seg["speaker"],
            "transcript": seg["transcript"]
        })

    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)
    print(f"Saved results to {output_csv}")


def main():

    parser = argparse.ArgumentParser(description="Diarization + Transcription Pipeline")
    parser.add_argument("-i", "--input", required=True, help="Path to input audio file")
    parser.add_argument("--nmin", type=int, default=1, help="Minimum number of speakers")
    parser.add_argument("--nmax", type=int, default=3, help="Maximum number of speakers")
    parser.add_argument("-o", "--output", default=None, help="Output CSV file")  # default set to None
    args = parser.parse_args()

    # If no output is given, create default from input filename
    if args.output is None:
        base_name = os.path.splitext(os.path.basename(args.input))[0]
        args.output = f"{base_name}.csv"

    print("🔹 Running diarization + transcription...")
    segments = diarize_and_transcribe(args.input, min_speakers=max(0,args.nmin), max_speakers=args.nmax)

    print("🔹 Merging word segments...")
    merged = merge_segments(segments)

    print("🔹 Saving results...")
    save_to_csv(merged, args.output)


if __name__ == "__main__":
    main()
