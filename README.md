# manga2anime

I want to hand a computer a page of manga and get back a short scene that moves and talks, in Japanese. This is my attempt, built from open models, on a laptop with an 8 GB graphics card.

![Two young doctors talking, then a close-up with speed lines](docs/images/demo.gif)

*A 16-second test made from two panels of* Give My Regards to Black Jack *(ブラックジャックによろしく　佐藤秀峰). The GIF is silent; the real video has Japanese voices and sound effects. The pictures and voices are AI-generated, and the spoken lines are ones I wrote for the test, not lines from the manga.*

## Where it stands

It's early. Here's the honest version.

| Part | State |
|---|---|
| Cutting panels out of a manga PDF | Works |
| Inventing a voice for each character and speaking the lines | Works |
| Colouring a panel and widening it to 16:9 | Works |
| A page where you pick the voice and picture you like | Works |
| "Limited animation": talking mouths, blinks, camera moves, sound | Works, but I still direct each scene by hand |
| Full-motion video with LTX-2.5 | Written, never run. It needs a rented GPU |
| Reading a page by itself (bubbles, who's speaking, shot list) | Not built yet. A person writes `shots.yaml` |

## From a panel to a frame

![Three manga panels next to the coloured widescreen frames made from them](docs/images/panel-to-frame.jpg)

*Panels from* Give My Regards to Black Jack *(ブラックジャックによろしく　佐藤秀峰).*

FLUX.2 klein takes the panel, removes the speech bubbles and captions, adds colour and fills in the sides until the picture is widescreen. It takes about 10 to 16 seconds per picture on my laptop.

It isn't perfect. The colours and backgrounds are made up, because black-and-white manga doesn't say what they should be, and faces and mouths can drift from the original. So the pipeline makes three versions of each shot and a person chooses.

## Voices

Each character gets a voice from a written description, something like "a man in his late twenties, low and a bit husky, sounds tired". Irodori-TTS speaks a sample in that voice, and every line after that is cloned from the sample, so the character sounds the same from shot to shot.

To catch garbled lines, a speech recogniser (Whisper) turns each clip back into text and compares it with the script. All six test clips came back with no errors. That only shows the words are clear. Whether the acting is any good still needs human ears, ideally a Japanese speaker's.

The voices are invented. Please don't point this at a real person or voice actor.

## Choosing

![The review page, with three voice options for each character](docs/images/review-page.jpg)

Nothing expensive happens until you've listened to the voices, looked at the pictures and clicked the ones you want. The page runs only on your own machine.

## Making it move

### Limited animation (works today)

![One face with different mouth shapes and a blink](docs/images/mouth-shapes.jpg)

A lot of TV anime doesn't animate the whole body when someone talks. It swaps a few mouth drawings, and that's what this does.

Japanese is a good fit for it: it's spoken in short, even beats, and each beat ends in one of five vowels. So from the text and the recording, the code can choose a mouth for every frame. Lips close on m, b and p, stay shut during pauses and go wide for shouting. On top of that come blinks, small head nods, camera moves, speed lines and sound effects generated in code.

It's cheap and it looks like anime, but it can't do walking, running or fighting.

### Full-motion video (not tested yet)

The plan is to give LTX-2.5 the coloured frame and the finished voice, and let it animate the shot to match. The big unknown is whether it can lip-sync a flat 2D face in Japanese. I couldn't find anyone who had tested that.

So before building anything more on it, the first test is three shots with four tries each. To pass, each talking shot needs at least one clip where the mouth follows the voice and stops in the pauses, the character is still recognisable and it still looks hand-drawn. If it fails, limited animation is the fallback.

## Running it

I've only run this on Windows 11 with an RTX 4070 laptop GPU (8 GB). You'll need Python 3.12, git, [ffmpeg](https://ffmpeg.org/) on your PATH and a few tens of gigabytes of free disk. The commands below are PowerShell.

**1. The project**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,check]" uv huggingface_hub
.venv\Scripts\python -m pytest
```

**2. The voice model** (keeps its own environment)

```powershell
git clone https://github.com/Aratako/Irodori-TTS external/Irodori-TTS
git -C external/Irodori-TTS checkout ee0d11b343646317a147f5ffc7afc01452ed309b
.venv\Scripts\uv sync --extra cu128 --project external/Irodori-TTS
.venv\Scripts\hf download Aratako/Irodori-TTS-v5-Small model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json --revision 041d283300abd513046421c706165700e0b2c1dd --local-dir external/weights/irodori-v5-small
```

**3. ComfyUI and the picture model**

```powershell
git clone https://github.com/comfyanonymous/ComfyUI external/ComfyUI
git -C external/ComfyUI checkout b1236404b5548be324833da7504bf4152eface82
py -3.12 -m venv external/ComfyUI/.venv
external\ComfyUI\.venv\Scripts\python -m pip install "torch>=2.10,<2.11" torchvision "torchaudio>=2.10,<2.11" --index-url https://download.pytorch.org/whl/cu128
external\ComfyUI\.venv\Scripts\python -m pip install -r external\ComfyUI\requirements.txt
.venv\Scripts\hf download black-forest-labs/FLUX.2-klein-4b-fp8 flux-2-klein-4b-fp8.safetensors --local-dir external/weights/flux2-klein-4b
.venv\Scripts\hf download Comfy-Org/flux2-klein-4B split_files/text_encoders/qwen_3_4b_fp4_flux2.safetensors split_files/vae/flux2-vae.safetensors --local-dir external/weights/flux2-klein-4b
```

Then create `external/ComfyUI/extra_model_paths.yaml` so ComfyUI can find those files:

```yaml
manga2anime:
  base_path: ../weights/flux2-klein-4b
  diffusion_models: .
  text_encoders: split_files/text_encoders
  vae: split_files/vae
```

**4. The manga**

The pages aren't in this repository. Download volume 1 of *Give My Regards to Black Jack* from [the official free page](https://densho810.com/free/) and save the PDF as `projects/phase0/source/bj001/001bj.pdf`.

**5. Make something**

```powershell
.venv\Scripts\manga2anime panels projects/phase0
.venv\Scripts\manga2anime voices projects/phase0
.venv\Scripts\manga2anime check-voices projects/phase0
```

Start ComfyUI in a second terminal and leave it running:

```powershell
external\ComfyUI\.venv\Scripts\python external\ComfyUI\main.py --listen 127.0.0.1
```

Then make the pictures and choose:

```powershell
.venv\Scripts\manga2anime keyframes projects/phase0
.venv\Scripts\manga2anime review projects/phase0
```

Every step can be run again; finished files are kept.

One gap to know about: `tools/demo_scene.py`, which made the GIF above, also needs cut-out and mouth drawings that I haven't turned into a repeatable step yet. It won't run from a fresh copy.

## The video step on a rented GPU

You need a Linux machine with an RTX 5090 (32 GB), 64 GB of RAM and 80 GB of disk. Again, I haven't run this on a real rented machine yet.

1. Accept the LTX-2.5 terms at <https://huggingface.co/Lightricks/LTX-2.5> and create a read-only Hugging Face token.
2. Copy `tools/setup_gpu.sh` to the machine and run `bash setup_gpu.sh`. It asks for the token and doesn't save it.
3. Connect from your own computer: `ssh -N -L 8188:127.0.0.1:8188 -p PORT root@HOST`
4. Stop any local ComfyUI, run `.venv\Scripts\manga2anime takes projects/phase0`, then **shut the machine down**. It costs money while it's on.
5. Judge the clips on the review page, then run `.venv\Scripts\manga2anime result projects/phase0`.

Never open port 8188 to the internet. ComfyUI has no login.

## Rights, which I take seriously

I'd like to sell what comes out of this one day, so the code is strict about it.

- `config/models.yaml` lists the models that make pictures, voices and video, each with its licence. Anything that can't be used commercially is refused.
- Every project needs a `rights.yaml` saying who owns the manga and what they allow. Without it, nothing runs.
- Manga you don't have permission for can only be a private test: it needs its own marked folder, git ignores it and every video is stamped as not for release.
- *Give My Regards to Black Jack* by Shuho Sato is used under [its public terms](https://densho810.com/free/), with the credit line kept exactly: ブラックジャックによろしく　佐藤秀峰 (*Give My Regards to Black Jack / SHUHO SATO*). The author and publisher have nothing to do with this project and haven't endorsed it. Those terms also ask for a short usage report within a month of publishing something.
- LTX-2.5 is free only for businesses earning under 10 million US dollars a year, and its output has to be labelled as AI-made.

| Model | Used for | Licence |
|---|---|---|
| [Irodori-TTS v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) | Voices | MIT |
| [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Colour and widescreen | Apache-2.0 |
| [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) | Video | LTX Community License |
| [Whisper](https://github.com/SYSTRAN/faster-whisper) | Checking the voices | MIT |

## What's next

1. Run the three-shot lip-sync test on a rented GPU.
2. Teach it to read a page on its own: panels, bubbles, who's speaking.
3. Make one full scene, start to finish.
4. After that, maybe fine-tune for anime-style motion.

The idea of writing a script and storyboard before generating any video comes from the [Manga2Animate](https://arxiv.org/abs/2610.26851) paper.

## Layout

```
config/       models and their licences
projects/     one folder per manga: rights, shot list (generated files stay out of git)
src/          the pipeline
tools/        demo scene, voice worker, rented-GPU setup
workflows/    ComfyUI jobs
tests/        tests
```

There's no licence on this code yet.
