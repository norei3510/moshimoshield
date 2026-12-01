"""Exercise the ML stack locally without downloading weights or recording audio.

Synthetic random models check API/forward/backward compatibility only.
This does not evaluate speech recognition, fraud detection, or GPU throughput.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform


def check(require_cuda: bool) -> dict:
    import numpy as np
    import torch
    from transformers import (
        BertConfig, BertForSequenceClassification,
        ModernBertConfig, ModernBertForSequenceClassification,
        WhisperConfig, WhisperForConditionalGeneration,
    )
    import accelerate, datasets, evaluate, fugashi, jiwer, librosa, peft
    import sentencepiece, sklearn, soundfile, unidic_lite

    torch.manual_seed(17)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    has_cuda = torch.cuda.is_available()
    if require_cuda and not has_cuda:
        raise RuntimeError('CUDA is unavailable. Check the server driver and PyTorch build.')
    device = torch.device('cuda' if require_cuda else 'cpu')
    checks = {}
    configurations = {
        'bert': (BertForSequenceClassification, BertConfig(
            vocab_size=128, hidden_size=32, num_hidden_layers=1,
            num_attention_heads=4, intermediate_size=64, num_labels=2)),
        'modernbert': (ModernBertForSequenceClassification, ModernBertConfig(
            vocab_size=128, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=4, intermediate_size=64, num_labels=2,
            max_position_embeddings=64, local_attention=8,
            pad_token_id=0, cls_token_id=1, sep_token_id=2,
            reference_compile=False)),
    }
    for name, (model_class, config) in configurations.items():
        config._attn_implementation = 'eager'
        model = model_class(config).to(device)
        tokens = torch.randint(3, 128, (2, 16), device=device)
        tokens[:, 0] = 1
        output = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                       labels=torch.tensor([0, 1], device=device))
        output.loss.backward()
        if not torch.isfinite(output.loss):
            raise RuntimeError(f'{name} produced non-finite loss')
        checks[f'{name}_forward_backward'] = True

    config = WhisperConfig(
        vocab_size=128, num_mel_bins=80, d_model=32,
        encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=4, decoder_attention_heads=4,
        encoder_ffn_dim=64, decoder_ffn_dim=64,
        max_source_positions=16, max_target_positions=16,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1,
        suppress_tokens=[], begin_suppress_tokens=[],
    )
    config._attn_implementation = 'eager'
    model = WhisperForConditionalGeneration(config).to(device)
    output = model(input_features=torch.randn(1, 80, 32, device=device),
                   labels=torch.tensor([[5, 6, 2]], device=device))
    output.loss.backward()
    if not torch.isfinite(output.loss):
        raise RuntimeError('whisper produced non-finite loss')
    checks['whisper_forward_backward'] = True
    # fugashi detects unidic-lite and quotes its path correctly on Windows.
    checks['japanese_tokenization'] = bool(fugashi.Tagger()('会話を確認する'))
    checks['cer_calculation'] = jiwer.cer('かいわ', 'かいわ') == 0.0
    audio_features = librosa.feature.melspectrogram(y=np.zeros(16000, dtype=np.float32), sr=16000)
    checks['audio_feature_extraction'] = bool(np.isfinite(audio_features).all())
    audio_status = {'recording_performed': False}
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        audio_status.update(input_devices=sum(d['max_input_channels'] > 0 for d in devices),
                            output_devices=sum(d['max_output_channels'] > 0 for d in devices))
    except Exception as exc:
        audio_status['enumeration_error'] = type(exc).__name__

    cuda_status = {'available': has_cuda, 'build': torch.version.cuda}
    if has_cuda:
        cuda_status.update(name=torch.cuda.get_device_name(0),
                           capability=list(torch.cuda.get_device_capability(0)),
                           compiled_arches=torch.cuda.get_arch_list(),
                           bf16_supported=torch.cuda.is_bf16_supported())
    return {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(), 'platform': platform.system(),
        'packages': {name: version(name) for name in (
            'torch', 'torchaudio', 'transformers', 'accelerate', 'peft', 'datasets',
            'evaluate', 'jiwer', 'scikit-learn', 'soundfile', 'sounddevice', 'librosa',
            'fugashi', 'unidic-lite', 'sentencepiece')},
        'execution_device': str(device), 'cuda': cuda_status,
        'checks': checks, 'audio': audio_status,
        'pretrained_weights_downloaded': False,
        'trained_fraud_detector': False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-cuda', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = check(args.require_cuda)
    result_text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result_text + '\n', encoding='utf-8')
    print(result_text)


if __name__ == '__main__':
    main()
