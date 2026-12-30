import math
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

BATCH = 3
MELS = 32
FRAMES = 12
HOP = 256
FFT = 1024
GROUP = 8
FLOWS = 6
EARLY_EVERY = 2
EARLY_SIZE = 2
LAYERS = 3
HIDDEN = 16
SIGMA = 0.65
STEPS = FRAMES * HOP // GROUP


def _inputs(seed):
    gen = torch.Generator(device='cpu')
    gen.manual_seed(int(seed))

    def randn(*shape):
        return torch.randn(shape, generator=gen, device='cpu', dtype=torch.float32)

    def uniform(*shape):
        return torch.rand(shape, generator=gen, device='cpu', dtype=torch.float32)

    sr = 22050.0
    samples = FFT + (FRAMES - 1) * HOP
    t = torch.arange(samples, dtype=torch.float32, device='cpu')[None, :] / sr
    pitch = 95.0 + 230.0 * uniform(BATCH, 1)
    sweep = 180.0 * randn(BATCH, 1)
    phase = 2.0 * math.pi * (pitch * t + 0.5 * sweep * t.square())
    signal = 0.012 * randn(BATCH, samples)
    for harmonic in range(1, 7):
        offset = 2.0 * math.pi * uniform(BATCH, 1)
        signal += (0.35 / harmonic) * torch.sin(harmonic * phase + offset)
    signal *= 0.75 + 0.2 * torch.sin(2.0 * math.pi * 5.0 * t + uniform(BATCH, 1))
    spectrum = torch.stft(signal, n_fft=FFT, hop_length=HOP,
                          win_length=FFT, window=torch.hann_window(FFT, device='cpu', dtype=torch.float32),
                          center=False, return_complex=True).abs()
    hz = torch.linspace(0.0, sr / 2.0, FFT // 2 + 1, device='cpu', dtype=torch.float32)
    mel_max = 2595.0 * math.log10(1.0 + 8000.0 / 700.0)
    edges = torch.linspace(0.0, mel_max, MELS + 2, device='cpu', dtype=torch.float32)
    edges = 700.0 * (torch.pow(10.0, edges / 2595.0) - 1.0)
    left = edges[:-2, None]
    mid = edges[1:-1, None]
    right = edges[2:, None]
    bank = torch.minimum((hz - left) / (mid - left), (right - hz) / (right - mid)).clamp_min(0.0)
    bank = bank / bank.sum(dim=1, keepdim=True)
    mel = torch.log((bank @ spectrum).clamp_min(1e-5)).contiguous()
    assert mel.shape == (BATCH, MELS, FRAMES)

    params = {}
    params['upsample.weight'] = randn(MELS, MELS, FFT) * (0.32 / math.sqrt(4 * MELS))
    params['upsample.bias'] = 0.015 * randn(MELS)

    def conv(name, cout, cin, kernel=1, gain=0.65):
        params[name + '.weight'] = randn(cout, cin, kernel) * (gain / math.sqrt(cin * kernel))
        params[name + '.bias'] = 0.015 * randn(cout)

    for k in range(FLOWS):
        channels = GROUP - (k // EARLY_EVERY) * EARLY_SIZE
        half = channels // 2
        q, _ = torch.linalg.qr(randn(channels, channels))
        if torch.linalg.det(q).item() < 0.0:
            q[:, 0].neg_()
        scale = torch.linspace(0.91, 1.09, channels, device='cpu', dtype=torch.float32)
        params[f'convinv.{k}.conv.weight'] = (q * scale[None, :]).unsqueeze(-1).contiguous()
        prefix = f'WN.{k}.'
        conv(prefix + 'start', HIDDEN, half)
        conv(prefix + 'cond_layer', 2 * HIDDEN * LAYERS, MELS * GROUP, gain=0.85)
        for j in range(LAYERS):
            conv(prefix + f'in_layers.{j}', 2 * HIDDEN, HIDDEN, kernel=3)
            cout = HIDDEN if j == LAYERS - 1 else 2 * HIDDEN
            conv(prefix + f'res_skip_layers.{j}', cout, HIDDEN)
        conv(prefix + 'end', channels, HIDDEN, gain=0.22)

    remaining = GROUP - ((FLOWS - 1) // EARLY_EVERY) * EARLY_SIZE
    noise = [randn(BATCH, remaining, STEPS)]
    for k in range(FLOWS - 1, 0, -1):
        if k % EARLY_EVERY == 0:
            noise.append(randn(BATCH, EARLY_SIZE, STEPS))
    return mel, params, noise


def _cpu_synthesis(mel, params, noise):
    # 输入为单条频谱，所有中间计算均使用 CPU FP64。
    frames = mel.shape[1]
    up_weight = params['upsample.weight']
    blocks = (mel.T @ up_weight.reshape(MELS, -1)).reshape(frames, MELS, FFT)
    length = (frames - 1) * HOP + FFT
    up = params['upsample.bias'][:, None].expand(MELS, length).clone()
    for i in range(frames):
        up[:, i * HOP:i * HOP + FFT] += blocks[i]
    up = up[:, :frames * HOP]
    cond = up.reshape(MELS, -1, GROUP).permute(1, 0, 2).reshape(-1, MELS * GROUP)

    def project(x, name, dilation=1):
        weight = params[name + '.weight']
        bias = params[name + '.bias']
        if weight.shape[-1] == 1:
            return x @ weight[:, :, 0].T + bias
        radius = dilation * (weight.shape[-1] // 2)
        padded = F.pad(x.T, (radius, radius))
        windows = padded.unfold(1, 2 * radius + 1, 1)[:, :, ::dilation]
        return torch.einsum('ctk,ock->to', windows, weight) + bias

    x = SIGMA * noise[0].T
    noise_index = 1
    for k in range(FLOWS - 1, -1, -1):
        prefix = f'WN.{k}.'
        a, b = x.chunk(2, dim=1)
        hidden = project(a, prefix + 'start')
        conditioning = project(cond, prefix + 'cond_layer').reshape(-1, LAYERS, 2 * HIDDEN)
        skip = torch.zeros_like(hidden)
        for j in range(LAYERS):
            gates = project(hidden, prefix + f'in_layers.{j}', 2 ** j) + conditioning[:, j, :]
            u, v = gates.chunk(2, dim=1)
            activation = torch.tanh(u) * torch.sigmoid(v)
            residual = project(activation, prefix + f'res_skip_layers.{j}')
            if j + 1 < LAYERS:
                delta, contribution = residual.chunk(2, dim=1)
                hidden = hidden + delta
                skip = skip + contribution
            else:
                skip = skip + residual
        shift, log_scale = project(skip, prefix + 'end').chunk(2, dim=1)
        coupled = torch.cat((a, (b - shift) * torch.exp(-log_scale)), dim=1)
        matrix = params[f'convinv.{k}.conv.weight'][:, :, 0]
        x = torch.linalg.solve(matrix, coupled.T).T
        if k > 0 and k % EARLY_EVERY == 0:
            x = torch.cat((SIGMA * noise[noise_index].T, x), dim=1)
            noise_index += 1
    assert noise_index == len(noise)
    return x.reshape(-1)


@torch.no_grad()
def reference(seed):
    mel, params, noise = _inputs(seed)
    params = {name: tensor.double() for name, tensor in params.items()}
    mel = mel.double()
    noise = [z.double() for z in noise]
    outputs = []
    for spect in (mel, mel.roll(1, dims=0)):
        batch = [_cpu_synthesis(spect[i], params, [z[i] for z in noise]) for i in range(BATCH)]
        outputs.append(torch.stack(batch))
    result = torch.stack(outputs)
    assert result.shape == (2, BATCH, FRAMES * HOP)
    assert torch.isfinite(result).all().item()
    assert not torch.allclose(result[0], result[1], rtol=0.001, atol=0.0001)
    return result


class _FixedNoise(TorchDispatchMode):
    def __init__(self, noise):
        super().__init__()
        self.noise = noise
        self.index = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is torch.ops.aten.normal_.default:
            dst = args[0]
            mean = args[1] if len(args) > 1 else kwargs.get('mean', 0.0)
            std = args[2] if len(args) > 2 else kwargs.get('std', 1.0)
            assert mean == 0.0 and std == 1.0
            assert self.index < len(self.noise)
            source = self.noise[self.index]
            assert dst.is_cuda and dst.device == source.device
            assert dst.dtype == source.dtype and dst.shape == source.shape
            self.index += 1
            dst.copy_(source)
            return dst
        return func(*args, **kwargs)


@torch.no_grad()
def candidate(seed):
    import glow
    assert Path(glow.__file__).resolve() == Path('src/glow.py').resolve()
    mel, params, noise = _inputs(seed)
    device = torch.device('cuda', torch.cuda.current_device())
    with torch.random.fork_rng(devices=[]):
        model = glow.WaveGlow(n_mel_channels=MELS, n_flows=FLOWS,
                              n_group=GROUP, n_early_every=EARLY_EVERY,
                              n_early_size=EARLY_SIZE,
                              WN_config={'n_layers': LAYERS, 'n_channels': HIDDEN, 'kernel_size': 3})
        model = glow.WaveGlow.remove_weightnorm(model)
    model.float()
    model.load_state_dict(params, strict=True)
    model.eval().to(device)
    mel = mel.to(device)
    noise = [z.to(device) for z in noise]
    expected_latent = SIGMA * torch.cat(list(reversed(noise)), dim=1)
    outputs = []
    for spect in (mel, mel.roll(1, dims=0)):
        mode = _FixedNoise(noise)
        with mode:
            waveform = model.infer(spect, sigma=SIGMA)
        assert mode.index == len(noise)
        assert waveform.is_cuda and waveform.device == device
        assert waveform.shape == (BATCH, FRAMES * HOP)
        assert torch.isfinite(waveform).all().item()
        recovered, _, _ = model((spect, waveform))
        torch.testing.assert_close(recovered.double(), expected_latent.double(), rtol=0.001, atol=0.0001)
        outputs.append(waveform)
    result = torch.stack(outputs).double()
    assert result.is_cuda and torch.isfinite(result).all().item()
    assert not torch.allclose(result[0], result[1], rtol=0.001, atol=0.0001)
    return result
