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
    text = """
    He spent nearly fifty years in prison.

    And now...
    he was finally going home.

    But after decades behind bars,
    freedom wasn't exactly what he had imagined.

    The world had changed.

    And outside those prison gates,
    there might be no one waiting for him.

    No family.
    No ride.
    No phone.

    And no clear idea...
    of what would happen next.
    """

    wav = model.generate(
        text,
        audio_prompt_path=str(reference),
        exaggeration=0.25,
        cfg_weight=0.45,
    )
    seconds = time.time() - start

    torchaudio.save(str(settings.BASE_DIR / "test.wav"), wav.cpu(), model.sr)
    print(f"{DEVICE}: {seconds:.1f}s to make {wav.shape[-1] / model.sr:.1f}s of audio")
    return Response({"engine": "chatterbox", "device": DEVICE, "seconds": round(seconds, 1)})