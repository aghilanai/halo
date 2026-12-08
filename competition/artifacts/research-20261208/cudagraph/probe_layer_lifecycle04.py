"""Deterministic FA4 eager A/A and graph A/B lifecycle control; no tolerance relaxation.
Random weights, actual Qwen3-4B decoder geometry, B1/S4096, four AdamWBF16SR updates.
Accumulation1 only; CPU preparation is available without initializing CUDA.
"""
import argparse
import copy
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, '/workspace')
import torch
from transformers import AutoConfig
from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen3
from halo.optimizers.adamw_bf16 import AdamWBF16

CHECKPOINT = '/runs/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554'
ROLES = ('eager_a', 'eager_b', 'graph')
STEPS = 4


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration():
    config = AutoConfig.from_pretrained(CHECKPOINT, local_files_only=True)
    config._attn_implementation = 'flash_attention_4'
    config.use_cache = False
    assert (config.hidden_size, config.intermediate_size, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim) == (2560, 9728, 32, 8, 128)
    assert config.attention_dropout == 0
    return config


class Adapter(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x, cos, sin, positions, cu, items):
        assert x.shape == (1, 4096, 2560)
        return self.layer(x, attention_mask=None, position_ids=positions, cache=None,
                          use_cache=False, position_embeddings=(cos, sin), cu_seq_lens_q=cu,
                          cu_seq_lens_k=cu, max_length_q=4096, max_length_k=4096,
                          num_items_in_batch=items)


class AttentionObservation:
    """Observe package exports used by HF and their cached aliases, without changing arguments."""
    def __init__(self):
        import flash_attn.cute as package
        import flash_attn.cute.interface as interface
        import transformers.modeling_flash_attention_utils as hf
        self.package, self.interface, self.hf = package, interface, hf
        self.originals = {}
        self.wrappers = {}
        self.phase = 'unset'
        self.calls = []

    def install(self):
        assert not self.originals
        for name in ('flash_attn_func', 'flash_attn_varlen_func'):
            original = getattr(self.interface, name)
            assert getattr(self.package, name) is original, 'Unexpected preexisting FA4 package adapter'
            self.originals[name] = original
            signature = inspect.signature(original)
            def make_wrapper(fn, sig, label):
                @functools.wraps(fn)
                def observed(*args, **kwargs):
                    bound = sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    assert bound.arguments['deterministic'] is True, bound.arguments.get('deterministic')
                    assert bound.arguments['causal'] is True
                    q, k, v = (bound.arguments[n] for n in ('q', 'k', 'v'))
                    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
                    assert q.shape[-2:] == (32, 128) and k.shape[-2:] == v.shape[-2:] == (8, 128)
                    self.calls.append({'phase': self.phase, 'entry': label, 'deterministic': True,
                                       'causal': True, 'q_shape': list(q.shape), 'kv_shape': list(k.shape)})
                    return fn(*args, **kwargs)
                return observed
            wrapper = make_wrapper(original, signature, name)
            self.wrappers[name] = wrapper
            setattr(self.interface, name, wrapper)
            setattr(self.package, name, wrapper)
        for cached_name, public_name in (('_flash_fn', 'flash_attn_func'),
                                         ('_flash_varlen_fn', 'flash_attn_varlen_func')):
            if getattr(self.hf, cached_name) is self.originals[public_name]:
                setattr(self.hf, cached_name, self.wrappers[public_name])

    def restore(self):
        # HF may have lazily cached our wrappers after install. Restore those to
        # their genuine original, keeping HF's already-loaded implementation valid.
        for cached_name, public_name in (('_flash_fn', 'flash_attn_func'),
                                         ('_flash_varlen_fn', 'flash_attn_varlen_func')):
            if public_name in self.wrappers and getattr(self.hf, cached_name) is self.wrappers[public_name]:
                setattr(self.hf, cached_name, self.originals[public_name])
        for name, original in self.originals.items():
            setattr(self.interface, name, original)
            setattr(self.package, name, original)


def clone_inputs(args):
    return tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in args)


def metric(a, b):
    af, bf = a.float(), b.float()
    delta = af - bf
    return {'exact': torch.equal(a, b), 'finite': bool(torch.isfinite(af).all() and torch.isfinite(bf).all()),
            'max_abs': float(delta.abs().max()),
            'relative_l2': float(delta.norm() / bf.norm().clamp_min(1e-30))}


def identity(module):
    return [(name, id(p), p.data_ptr(), tuple(p.shape), tuple(p.stride()), str(p.dtype), p.requires_grad)
            for name, p in module.named_parameters()]


def exact_metric(value):
    return value['exact'] and value['finite']


def compare(reference, other, a, b, oa, ob):
    result = {name: metric(other[name], reference[name]) for name in ('output', 'dx', 'norm')}
    result['parameters'] = {}
    for (name, pa), (other_name, pb) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert name == other_name
        sa, sb = oa.state[pa], ob.state[pb]
        state_keys = set(sa) | set(sb)
        scalar = {key: sa.get(key) == sb.get(key) for key in state_keys
                  if not isinstance(sa.get(key), torch.Tensor) and not isinstance(sb.get(key), torch.Tensor)}
        tensors = {key: metric(sb[key], sa[key]) for key in state_keys
                   if isinstance(sa.get(key), torch.Tensor) and isinstance(sb.get(key), torch.Tensor)}
        result['parameters'][name] = {
            'raw_gradient': metric(other['grads'][name], reference['grads'][name]),
            'clipped_gradient': metric(other['clipped'][name], reference['clipped'][name]),
            'weight': metric(pb, pa), 'state_keys_equal': set(sa) == set(sb),
            'tensor_state': tensors, 'scalar_state_equal': scalar}
    result['passed_exact'] = all(exact_metric(result[k]) for k in ('output', 'dx', 'norm')) and all(
        all(exact_metric(p[k]) for k in ('raw_gradient', 'clipped_gradient', 'weight'))
        and p['state_keys_equal'] and all(p['scalar_state_equal'].values())
        and all(exact_metric(value) for value in p['tensor_state'].values())
        for p in result['parameters'].values())
    return result


def cpu_check(output):
    apply_liger_kernel_to_qwen3()
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding
    config = configuration()
    with torch.device('meta'):
        module = Adapter(Qwen3DecoderLayer(config, 0))
        rope = Qwen3RotaryEmbedding(config)
    assert len(list(module.parameters())) > 0
    inspect.signature(module.layer.forward).bind(
        torch.empty((), device='meta'), attention_mask=None, position_ids=torch.empty((), device='meta'),
        cache=None, use_cache=False, position_embeddings=(None, None), cu_seq_lens_q=None,
        cu_seq_lens_k=None, max_length_q=4096, max_length_k=4096, num_items_in_batch=None)
    observer = AttentionObservation()
    before = {n: getattr(observer.interface, n) for n in ('flash_attn_func', 'flash_attn_varlen_func')}
    hf = observer.hf
    cache_names = ('_loaded_implementation', '_flash_fn', '_flash_varlen_fn', '_flash_with_kvcache_fn',
                   '_pad_fn', '_unpad_fn', '_process_flash_kwargs_fn', '_process_with_kvcache_kwargs_fn')
    saved_cache = {n: getattr(hf, n) for n in cache_names}
    try:
        hf._loaded_implementation = None
        hf._flash_fn = hf._flash_varlen_fn = None
        observer.install()
        cold, _ = hf.lazy_import_flash_attention('flash_attention_4')
        assert cold[0] is observer.wrappers['flash_attn_func']
        assert cold[1] is observer.wrappers['flash_attn_varlen_func']
        direct = hf._lazy_imports('flash_attention_4')
        assert direct[:2] == cold[:2]
        observer.restore()
        assert hf._flash_fn is before['flash_attn_func'] and hf._flash_varlen_fn is before['flash_attn_varlen_func']
        cached = AttentionObservation()
        cached.install()
        warm, _ = hf.lazy_import_flash_attention('flash_attention_4')
        assert warm[0] is cached.wrappers['flash_attn_func'] and warm[1] is cached.wrappers['flash_attn_varlen_func']
        cached.restore()
        assert all(getattr(observer.interface, n) is fn and getattr(observer.package, n) is fn for n, fn in before.items())
        # Exercise the real HF import route through our observer using a metadata-only
        # callee instead of launching FA4: preserve original signature via wraps.
        for name, original in before.items():
            def make_stub(fn):
                @functools.wraps(fn)
                def stub(*args, **kwargs):
                    return args[0] if args else kwargs['q']
                return stub
            stub = make_stub(original)
            setattr(observer.interface, name, stub)
            setattr(observer.package, name, stub)
        hf._loaded_implementation = None
        hf._flash_fn = hf._flash_varlen_fn = None
        probe = AttentionObservation()
        probe.phase = 'cpu_actual_hf_route'
        probe.install()
        functions, _ = hf.lazy_import_flash_attention('flash_attention_4')
        q = torch.empty(1, 4096, 32, 128, device='meta', dtype=torch.bfloat16)
        k = torch.empty(1, 4096, 8, 128, device='meta', dtype=torch.bfloat16)
        assert functions[0](q, k, k, causal=True, deterministic=True) is q
        assert len(probe.calls) == 1
        try:
            functions[0](q, k, k, causal=True, deterministic=False)
        except AssertionError:
            pass
        else:
            raise AssertionError('Nondeterministic FA4 was not rejected')
        probe.restore()
    finally:
        for name, original in before.items():
            setattr(observer.interface, name, original)
            setattr(observer.package, name, original)
        for name, value in saved_cache.items():
            setattr(hf, name, value)
    assert not torch.cuda.is_initialized()
    output.write_text(json.dumps({'passed': True, 'cuda_initialized': False, 'checks': [
        'actual config geometry and dropout', 'actual meta decoder and rotary constructors',
        'actual forward argument binding', 'actual HF _lazy_imports package aliases',
        'actual HF lazy_import_flash_attention cold and precached routes',
        'observer restore preserves original callable aliases',
        'metadata-only actual HF call route executes observer once',
        'nondeterministic argument rejected without override', 'no CUDA initialization'],
        'source_sha256': digest(__file__)}, indent=2) + '\n')


def main(output):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    assert os.environ.get('FLASH_ATTENTION_DETERMINISTIC') == '1'
    assert int(os.environ.get('WORLD_SIZE', '1')) == 1
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    torch.cuda.set_device(0)
    apply_liger_kernel_to_qwen3()
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding
    config = configuration()
    initial = Adapter(Qwen3DecoderLayer(config, 0)).cuda().bfloat16().train()
    with torch.no_grad():
        for _, p in initial.named_parameters():
            p.normal_(0, .02) if p.ndim > 1 else p.fill_(1)
    modules = {'eager_a': initial, 'eager_b': copy.deepcopy(initial), 'graph': copy.deepcopy(initial)}
    optimizers = {}
    for role, module in modules.items():
        named = list(module.named_parameters())
        optimizers[role] = AdamWBF16([{'params': [p for _, p in named],
            'param_names': ['model.layers.0.' + n.removeprefix('layer.') for n, _ in named]}],
            lr=2e-5, weight_decay=0)
    rope = Qwen3RotaryEmbedding(config).cuda()
    positions = torch.arange(4096, device='cuda')[None]
    cu = torch.tensor([0, 4096], device='cuda', dtype=torch.int32)
    def inputs(step):
        hidden = torch.randn(1, 4096, 2560, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        # Nonuniform position variation exercises changing RoPE values, not merely global translation.
        pos = positions + step * (positions // 1024)
        cos, sin = rope(hidden, pos)
        return hidden, cos, sin, pos, cu, torch.tensor(3331. + step, device='cuda')
    observation = AttentionObservation()
    observation.install()
    report = {'scope': __doc__, 'status': 'started', 'source_sha256': digest(__file__),
              'torch': torch.__version__, 'FA4_deterministic': True, 'steps': [], 'causal': {},
              'precision': 'BF16 real Liger/FA4; real named Halo AdamWBF16 stochastic rounding',
              'acceptance': 'Exact finite outputs/input/raw/clipped gradients/norm/weights/all optimizer state; A/A must pass first. No numerical tolerance.',
              'limitations': 'Random weights, one actual full-size decoder, accumulation1/noGC/noFSDP; no full-model quality or timing claim.'}
    def save():
        (output/'results.json').write_text(json.dumps(report, indent=2) + '\n')
    save()
    try:
        sample = inputs(0)
        observation.phase = 'graph_capture'
        start = time.perf_counter()
        torch.cuda.make_graphed_callables(modules['graph'], clone_inputs(sample))
        torch.cuda.synchronize()
        report['capture_seconds'] = time.perf_counter()-start
        assert any(c['phase'] == 'graph_capture' for c in observation.calls)
        identities = {r: identity(m) for r, m in modules.items()}
        for step in range(1, STEPS+1):
            shared = inputs(step)
            dy_master = torch.randn_like(shared[0]) * .01
            records = {}
            for role in ROLES:
                module, optimizer = modules[role], optimizers[role]
                optimizer.zero_grad(set_to_none=True)
                assert all(p.grad is None for p in module.parameters())
                args, dy = clone_inputs(shared), dy_master.detach().clone()
                before = tuple(t.detach().clone() for t in args)
                observation.phase = f'{role}_step{step}'
                value = module(*args)
                output_before_backward = value.detach().clone()
                value.backward(dy)
                raw = {n: p.grad.detach().clone() for n, p in module.named_parameters()}
                norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.)
                clipped = {n: p.grad.detach().clone() for n, p in module.named_parameters()}
                optimizer.step()
                records[role] = {'output': output_before_backward, 'dx': args[0].grad.detach().clone(),
                                 'grads': raw, 'clipped': clipped, 'norm': norm.detach().clone(),
                                 'inputs_unmutated': all(torch.equal(t, old) for t, old in zip(args, before)),
                                 'dy_unmutated': torch.equal(dy, dy_master),
                                 'output_unmutated_by_backward': torch.equal(value, output_before_backward),
                                 'parameter_identity_stable': identity(module) == identities[role]}
                del value, before, args, dy
            row = {'step': step, 'contracts': {r: {k: records[r][k] for k in (
                'inputs_unmutated', 'dy_unmutated', 'output_unmutated_by_backward', 'parameter_identity_stable')}
                for r in ROLES}}
            for label, role in (('eager_replay', 'eager_b'), ('graph_vs_eager', 'graph')):
                row[label] = compare(records['eager_a'], records[role], modules['eager_a'], modules[role],
                                     optimizers['eager_a'], optimizers[role])
            report['steps'].append(row)
            save()
            print('step', step, 'AA', row['eager_replay']['passed_exact'],
                  'graph', row['graph_vs_eager']['passed_exact'], flush=True)
            del records, shared, dy_master
        shared = inputs(9)
        for role in ROLES:
            module = modules[role]
            optimizers[role].zero_grad(set_to_none=True)
            args = clone_inputs(shared)
            observation.phase = f'{role}_causal_original'
            y = module(*args)
            prefix = y[:, :2048].detach().clone()
            y[:, :2048].float().sum().backward()
            future = float(args[0].grad[:, 2048:].abs().max())
            del y
            optimizers[role].zero_grad(set_to_none=True)
            altered = clone_inputs(shared)
            with torch.no_grad():
                altered[0][:, 2048:] += 3
            observation.phase = f'{role}_causal_perturbed'
            y2 = module(*altered)
            exact = torch.equal(y2[:, :2048], prefix)
            # Consume the graph before any subsequent replay; no outstanding graph forward.
            y2[:, :2048].float().sum().backward()
            report['causal'][role] = {'prefix_exact': exact, 'future_input_gradient_max_abs': future,
                                     'passed': exact and future == 0}
            del y2, args, altered, prefix
        report['attention_calls'] = observation.calls
        assert all(sum(c['phase'] == f'{role}_step{step}' for c in observation.calls) == 1
                   for role in ('eager_a', 'eager_b') for step in range(1, STEPS+1))
        assert not any(c['phase'].startswith('graph_step') for c in observation.calls)
        report['all_exact_gates_passed'] = all(
            step['eager_replay']['passed_exact'] and step['graph_vs_eager']['passed_exact']
            and all(all(c.values()) for c in step['contracts'].values()) for step in report['steps'])
        report['all_causal_gates_passed'] = all(c['passed'] for c in report['causal'].values())
        report['status'] = 'passed' if report['all_exact_gates_passed'] and report['all_causal_gates_passed'] else 'failed_exact_gates'
        save()
        assert report['status'] == 'passed', 'Exact gates failed; preserve metrics, no tolerance relaxation'
    except BaseException as exc:
        report['exception'] = f'{type(exc).__name__}: {exc}'
        if report['status'] == 'started':
            report['status'] = 'failed_harness_or_runtime'
        report['attention_calls'] = observation.calls
        save()
        raise
    finally:
        observation.restore()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu-check', action='store_true')
    args = parser.parse_args()
    if args.cpu_check:
        assert not args.output.exists()
        cpu_check(args.output)
    else:
        main(args.output)
