import time
from functools import lru_cache

import torch, torchaudio
from chatterbox.tts import ChatterboxTTS
from django.conf import settings
from rest_framework.decorators import api_view
from rest_framework.response import Response

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=1)
def get_model():
    return ChatterboxTTS.from_pretrained(device=DEVICE)


@api_view(["GET"])
def info(request):
    model = get_model()
    reference = settings.BASE_DIR / "voiceover.mp3"

    start = time.time()
    wav = model.generate(
        "In the early 1980s, Gardner was trying to enter the world of finance in San Francisco. He was also raising his young son, Chris Jr., and for a period, the two experienced homelessness. During the day, Gardner pursued a place in a stockbroker training program. At night, he searched for somewhere they could safely stay.",
        audio_prompt_path=str(reference),
            exaggeration=0.3,   # emotional intensity, default 0.5
    cfg_weight=0.3,     # lower often gives slower pacing, default 0.5

    )
    seconds = time.time() - start

    torchaudio.save(str(settings.BASE_DIR / "test.wav"), wav.cpu(), model.sr)
    print(f"{DEVICE}: {seconds:.1f}s to make {wav.shape[-1] / model.sr:.1f}s of audio")
    return Response({"engine": "chatterbox", "device": DEVICE, "seconds": round(seconds, 1)})