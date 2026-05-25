from pathlib import Path
import sys

import torch
import torchaudio


text = sys.argv[1]
output = Path(sys.argv[2])
output.parent.mkdir(parents=True, exist_ok=True)

bundle = torchaudio.pipelines.TACOTRON2_WAVERNN_CHAR_LJSPEECH
processor = bundle.get_text_processor()
tacotron2 = bundle.get_tacotron2()
vocoder = bundle.get_vocoder()
tokens, lengths = processor(text)
with torch.inference_mode():
    spec, spec_lengths, _ = tacotron2.infer(tokens, lengths)
    waveforms, _ = vocoder(spec, spec_lengths)
torchaudio.save(str(output), waveforms.cpu(), sample_rate=22050)
print(str(output))
