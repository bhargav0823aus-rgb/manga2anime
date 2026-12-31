"""Speak a list of lines with Irodori-TTS, loading the model only once.

Runs inside Irodori's own Python environment (see backends/tts.py), because its
dependencies are pinned separately from ours.

Usage: python irodori_worker.py MODEL.safetensors JOBS.json
Each job: {"text", "output", "seed", "style_caption", and "voice_caption" or "ref_wav"}
"""

import json
import sys
import time
from pathlib import Path

from irodori_tts.audio_io import save_wav
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
from irodori_tts.request import SamplingRequest


def main() -> None:
    checkpoint, jobs_file = sys.argv[1:3]
    jobs = json.loads(Path(jobs_file).read_text(encoding="utf-8"))
    started = time.monotonic()
    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=checkpoint,
            model_device="cuda",
            model_precision="bf16",
            codec_device="cuda",
            codec_precision="fp32",
            low_vram=True,
        )
    )
    print(f"model loaded in {time.monotonic() - started:.1f} s", flush=True)
    for job in jobs:
        output = Path(job.pop("output"))
        started = time.monotonic()
        result = runtime.synthesize(SamplingRequest(**job), log_fn=None)
        # A temporary name first, so a crash never leaves a half-written file behind.
        partial = output.with_name(f"{output.stem}.part{output.suffix}")
        save_wav(partial, result.audio, result.sample_rate)
        partial.replace(output)
        seconds = result.audio.shape[-1] / result.sample_rate
        print(
            f"{output.name}: {seconds:.2f} s of speech in {time.monotonic() - started:.1f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
