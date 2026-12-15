#!/usr/bin/env python3
"""Controlled SmolVLA precision comparison using the unchanged course trainer/evaluator.

original retains the original loading behavior; trainable_fp32 promotes only trainable
parameters BEFORE creating a fresh optimizer. Frozen VLM weights retain their dtype.
--from-base starts both arms from a pinned lerobot/smolvla_base snapshot and uses the
current dataset's normalization statistics, as in the course trainer. Without this
flag, continuation experiments preserve the starting checkpoint's normalization.
Both arms disable automatic mixed precision.
Training keeps the stock TF32 setting; this is not an all-model IEEE FP32 experiment.
The loader restores saved dtypes before copying weights, including during evaluation.
No installed source files are edited. Training/simulation run only on explicit commands.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.abc
import importlib.machinery
import json
import math
import os
from pathlib import Path
import re
import runpy
import struct
import subprocess
import sys
import time
from collections import Counter

PROJECT = Path('/home/muzin/lightwheel_rby1_transfer')
BASE = Path('/home/muzin/vla_lab_runs/smolvla_t1_t10/checkpoints/025000/pretrained_model')
PRETRAINED_REPO = 'lerobot/smolvla_base'
PRETRAINED_REVISION = '5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'
DATA = Path('/home/muzin/datasets/vla_lab/merged/RBY1-T1-T10-Oracle')
LOW6 = 'T2 T3 T4 T7 T9 T10'
META = 'precision_experiment.json'
MODULE = 'lerobot.policies.smolvla.modeling_smolvla'
RENAME = {f'observation.images.{a}': f'observation.images.camera{b}'
          for a, b in [('front', 1), ('left', 2), ('right', 3)]}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tensor_header(path):
    with Path(path).open('rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        require(0 < size < 100_000_000, 'Invalid safetensors header size')
        h = json.loads(f.read(size))
    return {k: v for k, v in h.items() if k != '__metadata__'}


def header_summary(path):
    counts = Counter()
    for v in tensor_header(path).values():
        counts[v['dtype']] += math.prod(v['shape'])
    return dict(counts)


def parameter_summary(model):
    result = {'trainable': Counter(), 'frozen': Counter()}
    for p in model.parameters():
        result['trainable' if p.requires_grad else 'frozen'][str(p.dtype)] += p.numel()
    return {k: dict(v) for k, v in result.items()}


def restore_saved_dtypes(model, model_file):
    """Prevent load_state_dict from rounding FP32 checkpoint values into BF16 modules."""
    import torch
    mapping = {'F32': torch.float32, 'BF16': torch.bfloat16, 'F16': torch.float16,
               'F64': torch.float64}
    state = model.state_dict(keep_vars=True)
    for name, info in tensor_header(model_file).items():
        require(name in state, f'Unknown saved tensor: {name}')
        tensor = state[name]
        require(list(tensor.shape) == info['shape'], f'Shape mismatch: {name}')
        if info['dtype'] in mapping:
            with torch.no_grad():
                tensor.data = tensor.data.to(dtype=mapping[info['dtype']])


def promote_trainable(model, mode):
    import torch
    before = parameter_summary(model)
    require(before['trainable'], 'No trainable parameters')
    if mode == 'trainable_fp32':
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
    after = parameter_summary(model)
    require(before['frozen'] == after['frozen'], 'Frozen parameter dtypes changed')
    if mode == 'trainable_fp32':
        require(set(after['trainable']) == {'torch.float32'}, 'FP32 conversion failed')
    return after


def install_loader(policy_class):
    if policy_class.__dict__.get('_precision_loader_installed', False):
        return
    stock = policy_class._load_as_safetensor

    @classmethod
    def load(cls, model, model_file, map_location, strict):
        restore_saved_dtypes(model, model_file)
        loaded = stock(model, model_file, map_location, True)
        print('PRECISION loaded ' + json.dumps(parameter_summary(loaded)), flush=True)
        return loaded

    policy_class._load_as_safetensor = load
    policy_class._precision_loader_installed = True


class PolicyImportHook(importlib.abc.MetaPathFinder):
    """Install the loader at the original import point, after Isaac Sim initialization."""
    def find_spec(self, fullname, path=None, target=None):
        if fullname != MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        require(spec is not None and spec.loader is not None, 'SmolVLA module not found')
        original = spec.loader

        class Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return original.create_module(spec)

            def exec_module(self, module):
                original.exec_module(module)
                install_loader(module.SmolVLAPolicy)

        spec.loader = Loader()
        return spec


def validate_inputs(checkpoint, dataset):
    checkpoint, dataset = Path(checkpoint).resolve(), Path(dataset).resolve()
    cfg = read_json(checkpoint / 'config.json')
    info = read_json(dataset / 'meta/info.json')
    require(cfg['type'] == 'smolvla' and cfg['n_obs_steps'] == 1,
            'Use a single-observation SmolVLA model for this precision-only experiment')
    require(cfg['freeze_vision_encoder'] and cfg['train_expert_only'] and cfg['train_state_proj'],
            'Expected frozen VLM and trainable action expert/state projection')
    require(cfg['chunk_size'] == cfg['n_action_steps'] == 50, 'Expected chunk/action steps 50/50')
    require(info['total_episodes'] == 500 and info['fps'] == 15, 'Expected original 500 demos at 15fps')
    for name in ('policy_preprocessor.json', 'policy_postprocessor.json', 'model.safetensors'):
        require((checkpoint / name).is_file(), f'Missing checkpoint file: {name}')
    return {'checkpoint': str(checkpoint), 'dataset': str(dataset), 'episodes': 500,
            'fps': 15, 'saved_parameters': header_summary(checkpoint / 'model.safetensors')}


def resolve_start(a):
    if a.from_base:
        require(a.policy_path is None, '--from-base cannot be combined with --policy-path')
        from huggingface_hub import snapshot_download
        a.policy_path = Path(snapshot_download(PRETRAINED_REPO, revision=PRETRAINED_REVISION,
                                              local_files_only=True))
    else:
        a.policy_path = a.policy_path or BASE
    a.policy_path = a.policy_path.resolve()
    a.dataset_root = a.dataset_root.resolve()


def training_defaults(a):
    defaults = ({'steps': 25000, 'lr': 1e-4, 'final_lr': 2.5e-6,
                 'warmup_steps': 1000, 'save_freq': 5000} if a.from_base else
                {'steps': 3000, 'lr': 2e-5, 'final_lr': 2e-6,
                 'warmup_steps': 200, 'save_freq': 1000})
    for key, value in defaults.items():
        if getattr(a, key, None) is None:
            setattr(a, key, value)


def training_args(a):
    return ['lerobot-train', f'--policy.path={a.policy_path}', '--policy.device=cuda',
            '--policy.push_to_hub=false', '--policy.use_amp=false',
            '--policy.n_obs_steps=1', '--policy.chunk_size=50', '--policy.n_action_steps=50',
            '--policy.freeze_vision_encoder=true', '--policy.train_expert_only=true',
            '--policy.train_state_proj=true', f'--policy.optimizer_lr={a.lr}',
            f'--policy.scheduler_decay_lr={a.final_lr}',
            f'--policy.scheduler_warmup_steps={a.warmup_steps}',
            f'--policy.scheduler_decay_steps={a.steps}',
            '--dataset.repo_id=local/RBY1-T1-T10-Oracle', f'--dataset.root={a.dataset_root}',
            '--rename_map=' + json.dumps(RENAME), f'--output_dir={a.output_dir}',
            f'--steps={a.steps}', f'--batch_size={a.batch_size}', f'--seed={a.seed}',
            f'--save_freq={min(getattr(a, "save_freq", 1000), a.steps)}',
            '--log_freq=100', '--num_workers=4',
            '--wandb.enable=false', '--resume=false']


def preserve_normalization(kwargs):
    kwargs = copy.deepcopy(kwargs)
    kwargs.pop('dataset_stats', None)
    for kind, registry in [('preprocessor_overrides', 'normalizer_processor'),
                           ('postprocessor_overrides', 'unnormalizer_processor')]:
        kwargs.get(kind, {}).get(registry, {}).pop('stats', None)
    return kwargs


def normalization_kwargs(from_base, kwargs):
    # The stock trainer overrides the pretrained model's six-joint statistics
    # with the RB-Y1 dataset statistics. Preserve that behavior for fresh runs.
    return kwargs if from_base else preserve_normalization(kwargs)


def normalizer_values(checkpoint):
    from safetensors.torch import load_file
    result = {}
    for kind, registry in [('preprocessor', 'normalizer_processor'),
                           ('postprocessor', 'unnormalizer_processor')]:
        steps = read_json(checkpoint / f'policy_{kind}.json')['steps']
        step = next(s for s in steps if s.get('registry_name') == registry)
        state = load_file(str(checkpoint / step['state_file']))
        features = ('action', 'observation.state') if kind == 'preprocessor' else ('action',)
        result[kind] = {f'{feature}.{stat}': state[f'{feature}.{stat}'].float().tolist()
                        for feature in features for stat in ('mean', 'std')}
    return result


def verify_baseline_data(checkpoint, dataset):
    import torch
    cfg = read_json(checkpoint / 'train_config.json')
    require(Path(cfg['dataset']['root']).resolve() == dataset.resolve(), 'Baseline dataset path differs')
    stats = read_json(dataset / 'meta/stats.json')
    for values in normalizer_values(checkpoint).values():
        for name, saved in values.items():
            feature, stat = name.rsplit('.', 1)
            require(saved == torch.tensor(stats[feature][stat], dtype=torch.float32).tolist(),
                    f'Current dataset statistics differ from baseline: {name}')
    return cfg


def verify_baseline_plan(a):
    require(a.from_base and a.precision == 'trainable_fp32',
            '--match-baseline requires --from-base --precision trainable_fp32')
    cfg = verify_baseline_data(a.match_baseline, a.dataset_root)
    require(cfg['policy']['pretrained_path'] == PRETRAINED_REPO and not cfg['resume'],
            'Baseline must start fresh from lerobot/smolvla_base')
    expected = {'steps': cfg['steps'], 'batch_size': cfg['batch_size'], 'seed': cfg['seed'],
                'lr': cfg['optimizer']['lr'], 'final_lr': cfg['scheduler']['decay_lr'],
                'warmup_steps': cfg['scheduler']['num_warmup_steps']}
    for key, value in expected.items():
        require(getattr(a, key) == value, f'Baseline mismatch: {key} must be {value}')
    return {'checkpoint': str(a.match_baseline.resolve()),
            'train_config_sha256': digest(a.match_baseline / 'train_config.json'),
            'settings': expected}


def train(a):
    info = validate_inputs(a.policy_path, a.dataset_root)
    require(not a.output_dir.exists(), f'Output already exists: {a.output_dir}')
    require(0 <= a.warmup_steps < a.steps and a.batch_size > 0 and a.save_freq > 0,
            'Invalid training budget')
    require(0 < a.max_vram_gb <= 15, 'PyTorch cap must leave room below the 16 GiB project limit')
    require(int(os.environ.get('WORLD_SIZE', '1')) == 1, 'Single GPU comparison only')
    matched_baseline = verify_baseline_plan(a) if a.match_baseline else None
    os.environ['ACCELERATE_MIXED_PRECISION'] = 'no'
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    import lerobot.scripts.lerobot_train as trainer
    if not a.from_base:
        install_loader(SmolVLAPolicy)
    audit = {**info, 'precision': a.precision, 'training_args': training_args(a),
             'checkpoint_sha256': digest(a.policy_path / 'model.safetensors'),
             'helper_sha256': digest(__file__),
             'start_mode': 'pretrained_base' if a.from_base else 'trained_checkpoint',
             'normalization': ('current dataset statistics, stock trainer behavior' if a.from_base
                               else 'preserved from starting checkpoint'),
             'optimizer': 'fresh for both arms', 'amp': 'no', 'status': 'starting',
             'matched_baseline': matched_baseline}
    audit['comparison_settings'] = {
        'starting_weights_sha256': audit['checkpoint_sha256'],
        'start_mode': audit['start_mode'],
        'normalization': audit['normalization'],
        'training_args_without_output': [s for s in training_args(a) if not s.startswith('--output_dir=')],
        'max_vram_gb': a.max_vram_gb,
        'dataset_info_sha256': digest(a.dataset_root / 'meta/info.json'),
        'dataset_stats_sha256': digest(a.dataset_root / 'meta/stats.json'),
        'helper_sha256': audit['helper_sha256'],
    }
    audit_path = Path(str(a.output_dir) + '.precision.json')
    a.output_dir.parent.mkdir(parents=True, exist_ok=True)
    write_json(audit_path, audit)
    stock_make = trainer.make_policy
    stock_processors = trainer.make_pre_post_processors
    stock_update = trainer.update_policy
    stock_save = SmolVLAPolicy._save_pretrained

    def make(*args, **kwargs):
        model = stock_make(*args, **kwargs)
        audit['parameters'] = promote_trainable(model, a.precision)
        require(audit['parameters']['frozen'].get('torch.bfloat16', 0) > 0, 'Expected frozen BF16 VLM')
        if a.precision == 'original':
            require(audit['parameters']['trainable'].get('torch.bfloat16', 0) > 0, 'Control lacks BF16 parameters')
        print('PRECISION ' + json.dumps(audit['parameters']), flush=True)
        write_json(audit_path, audit)
        return model

    def processors(*args, **kwargs):
        return stock_processors(*args, **normalization_kwargs(a.from_base, kwargs))

    def update(*args, **kwargs):
        require(kwargs['accelerator'].mixed_precision == 'no', 'Automatic mixed precision must be disabled')
        result = stock_update(*args, **kwargs)
        if 'optimizer_state' not in audit:
            optimizer = args[3]
            counts = Counter()
            for param, state in optimizer.state.items():
                for key in ('exp_avg', 'exp_avg_sq'):
                    if key in state:
                        counts[str(state[key].dtype)] += state[key].numel()
                        if a.precision == 'trainable_fp32':
                            require(param.dtype == state[key].dtype == torch.float32,
                                    'Optimizer was not created with FP32 parameters')
            require(counts, 'Optimizer did not initialize')
            audit['optimizer_state'] = dict(counts)
            audit['train_tf32_matmul'] = torch.backends.cuda.matmul.allow_tf32
            write_json(audit_path, audit)
            print('PRECISION optimizer ' + json.dumps(dict(counts)), flush=True)
        return result

    def save(model, save_directory):
        stock_save(model, save_directory)
        write_json(Path(save_directory) / META,
                   {'precision': a.precision, 'starting_checkpoint': str(a.policy_path),
                    'parameters': parameter_summary(model), 'helper_sha256': audit['helper_sha256'],
                    'comparison_settings': audit['comparison_settings'],
                    'matched_baseline': matched_baseline,
                    'checkpoint_step': Path(save_directory).parent.name,
                    'loader': 'smolvla_precision_support.py eval restores saved dtypes'})

    trainer.make_policy, trainer.make_pre_post_processors, trainer.update_policy = make, processors, update
    SmolVLAPolicy._save_pretrained = save
    sys.argv = [str(PROJECT / 'vla_lab/scripts/train_smolvla.py'), '--max-vram-gb',
                str(a.max_vram_gb), '--', *training_args(a)[1:]]
    start = time.monotonic()
    try:
        runpy.run_path(sys.argv[0], run_name='__main__')
        audit['status'] = 'complete'
    except BaseException as exc:
        audit['status'] = 'failed'
        audit['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        audit['wall_seconds'] = time.monotonic() - start
        write_json(audit_path, audit)


def eval_task(a):
    require(not (a.output / a.task).exists(), f'Task output already exists: {a.output / a.task}')
    sys.meta_path.insert(0, PolicyImportHook())
    sys.argv = [str(PROJECT / 'vla_lab/scripts/eval_smolvla.py'), '--policy-path', str(a.policy_path),
                '--output', str(a.output), '--task', a.task, '--episodes', str(a.episodes),
                '--n-action-steps', '50']
    runpy.run_path(sys.argv[0], run_name='__main__')


def evaluate(a):
    require(not a.output.exists(), f'Evaluation output already exists: {a.output}')
    require(1 <= a.episodes <= 50, 'Use 1..50 public evaluation seeds')
    metadata = read_json(a.policy_path / META)
    tasks = a.tasks.split()
    require(len(tasks) == len(set(tasks)) and all(t in [f'T{i}' for i in range(1, 11)] for t in tasks),
            'Invalid/duplicate tasks')
    a.output.mkdir(parents=True)
    start = time.monotonic()
    for task in tasks:
        cmd = [str(PROJECT / 'run_python.sh'), str(Path(__file__).resolve()), '_eval-task',
               '--policy-path', str(a.policy_path), '--output', str(a.output), '--task', task,
               '--episodes', str(a.episodes)]
        with (a.output / f'{task}.full.log').open('w') as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                if re.search(r'^(POLICY|PRECISION|\[T\d|TASK_SUMMARY)|Traceback|Error', line):
                    print(line, end='', flush=True)
            code = proc.wait()
        require(code == 0, f'{task} failed (exit {code}); see {a.output / (task + ".full.log")}')
        episodes = read_json(a.output / task / 'episodes.json')
        require(len(episodes) == a.episodes, f'Incomplete evaluation for {task}')
    write_json(a.output / 'precision_evaluation.json',
               {'checkpoint': str(a.policy_path), 'precision': metadata['precision'], 'tasks': tasks,
                'episodes_per_task': a.episodes, 'n_action_steps': 50,
                'wall_seconds_including_startup': time.monotonic() - start})
    for name, flag in [('eval_summary.py', '--output'), ('failure_analysis.py', '--eval')]:
        subprocess.run([str(PROJECT / 'run_python.sh'), str(PROJECT / 'vla_lab/scripts' / name),
                        flag, str(a.output)], check=True)


def historical_evaluation(root, checkpoint, tasks, episodes):
    """Read original evaluation evidence without adding metadata to historical folders."""
    log = (root / 'eval.log').read_text()
    recorded, current = {}, None
    for line in log.splitlines():
        match = re.fullmatch(r'POLICY (.+) loaded in [\d.]+ s; chunk (\d+), '
                             r'n_action_steps (\d+); horizon (\d+) steps', line)
        if match:
            current = match.groups()
        elif line.startswith('TASK_SUMMARY '):
            summary = json.loads(line[len('TASK_SUMMARY '):])
            task = summary['task']
            require(current is not None and task not in recorded, f'Ambiguous log evidence: {task}')
            recorded[task] = (current, summary)
            current = None
    horizons = read_json(PROJECT / 'vla_lab/eval_horizons.json')
    for task in tasks:
        require(task in recorded, f'No logged policy settings for {task}')
        (path, chunk, actions, horizon), logged = recorded[task]
        require(Path(path).resolve() == checkpoint.resolve() and chunk == actions == '50',
                f'Historical policy/action settings differ: {task}')
        summary = read_json(root / task / 'summary.json')
        require(summary == logged, f'Historical summary differs from log: {task}')
        require(Path(summary['policy_path']).resolve() == checkpoint.resolve(), 'Checkpoint mismatch')
        require(int(horizon) == summary['horizon_steps'] == horizons[task], f'Horizon mismatch: {task}')
        rows = read_json(root / task / 'episodes.json')
        seeds = read_json(PROJECT / f'vla_lab/eval_seeds/{task}.json')['seeds'][:episodes]
        require(len(rows) == summary['episodes'] == episodes and [r['seed'] for r in rows] == seeds,
                f'Historical episode count/seeds differ: {task}')
        require(sum(r['success'] for r in rows) == summary['successes'], f'Success count mismatch: {task}')
    return {'checkpoint': str(checkpoint.resolve()), 'precision': 'original', 'tasks': tasks,
            'episodes_per_task': episodes, 'n_action_steps': 50,
            'wall_seconds_including_startup': None, 'historical': True}


def training_signature(cfg):
    # Exclude output/reporting locations and normalize the equivalent local HF snapshot path.
    keys = ('steps', 'batch_size', 'seed', 'resume', 'num_workers', 'tolerance_s',
            'dataset', 'optimizer', 'scheduler', 'rename_map', 'peft', 'use_policy_training_preset',
            'use_rabc', 'rabc_progress_path', 'rabc_kappa', 'rabc_epsilon', 'rabc_head_mode')
    result = {key: copy.deepcopy(cfg.get(key)) for key in keys}
    policy = copy.deepcopy(cfg['policy'])
    for key in ('device', 'push_to_hub', 'repo_id', 'private', 'tags', 'license'):
        policy.pop(key, None)
    source = str(policy['pretrained_path'])
    if source.endswith(f'models--lerobot--smolvla_base/snapshots/{PRETRAINED_REVISION}'):
        policy['pretrained_path'] = PRETRAINED_REPO
    result['policy'] = policy
    return result


def verify_historical_training(control_checkpoint, fp32_checkpoint):
    old, new = [read_json(p / 'train_config.json') for p in (control_checkpoint, fp32_checkpoint)]
    left, right = training_signature(old), training_signature(new)
    mismatches = [key for key in left if left[key] != right[key]]
    require(not mismatches, 'Training conditions differ: ' + ', '.join(mismatches))
    require(control_checkpoint.parent.name == fp32_checkpoint.parent.name,
            'Checkpoint training steps differ')
    require(normalizer_values(control_checkpoint) == normalizer_values(fp32_checkpoint),
            'Saved normalization statistics differ')
    require(header_summary(control_checkpoint / 'model.safetensors').get('BF16', 0) > 0,
            'Historical baseline lacks BF16 weights')
    return {'verified': 'saved training settings, checkpoint step, normalization and evaluation records',
            'limitations': 'Historical run did not record pretrained revision, dataset/code hashes or '
                          'Accelerate runtime settings. Historical timings may reflect different GPU load.'}


def failure_table(root, tasks):
    if (root / 'failure_analysis.json').exists():
        return [r for r in read_json(root / 'failure_analysis.json')['table'] if r['task'] in tasks]
    import numpy as np
    analyzer = runpy.run_path(str(PROJECT / 'vla_lab/scripts/failure_analysis.py'))
    table = []
    for task in tasks:
        rows = read_json(root / task / 'episodes.json')
        counts = {key: 0 for key in analyzer['STAGE_KO']}
        for row in rows:
            if row['success']:
                continue
            with np.load(root / task / f'episode_seed{row["seed"]}.npz') as trace_file:
                trace = [json.loads(value) for value in trace_file['trace']]
                marks = json.loads(str(trace_file['landmarks'])) if 'landmarks' in trace_file else {}
            stage, _ = analyzer['classify'](task, trace, marks) if trace else ('approach', 'no steps')
            counts[stage] = counts.get(stage, 0) + 1
        table.append({'task': task, 'episodes': len(rows), 'failures': sum(counts.values()), **counts,
                      'videos': read_json(root / task / 'summary.json').get('videos', {})})
    return table


def compare(a):
    mb = read_json(a.fp32 / 'precision_evaluation.json')
    legacy = getattr(a, 'legacy_control', False)
    ma = (historical_evaluation(a.control, a.control_policy_path, mb['tasks'], mb['episodes_per_task'])
          if legacy else read_json(a.control / 'precision_evaluation.json'))
    for key in ('tasks', 'episodes_per_task', 'n_action_steps'):
        require(ma[key] == mb[key], f'Comparison mismatch: {key}')
    require(ma['precision'] == 'original' and mb['precision'] == 'trainable_fp32', 'Incorrect arm labels')
    if legacy:
        verification = verify_historical_training(Path(ma['checkpoint']), Path(mb['checkpoint']))
    else:
        ca, cb = [read_json(Path(m['checkpoint']) / META) for m in (ma, mb)]
        require(ca['comparison_settings'] == cb['comparison_settings'],
                'Training conditions differ; use the same start, data, budget, seed and helper')
        require(ca['checkpoint_step'] == cb['checkpoint_step'], 'Checkpoint training steps differ')
        verification = {'verified': 'matching experiment metadata'}
    results = []
    print('| Task | 기존 | FP32 학습부 | 변화(%p) | 실패→성공 | 성공→실패 |')
    print('|---|---:|---:|---:|---:|---:|')
    for task in ma['tasks']:
        summaries = [read_json(p / task / 'summary.json') for p in (a.control, a.fp32)]
        require(summaries[0]['horizon_steps'] == summaries[1]['horizon_steps'], f'Horizon mismatch: {task}')
        left, right = [{r['seed']: r for r in read_json(p / task / 'episodes.json')}
                       for p in (a.control, a.fp32)]
        require(left.keys() == right.keys() and len(left) == ma['episodes_per_task'], 'Seed pairing mismatch')
        n = len(left)
        sa, sb = sum(r['success'] for r in left.values()), sum(r['success'] for r in right.values())
        gain = sum(not left[s]['success'] and right[s]['success'] for s in left)
        loss = sum(left[s]['success'] and not right[s]['success'] for s in left)
        row = {'task': task, 'episodes': n, 'original_successes': sa, 'fp32_successes': sb,
               'delta_pp': 100 * (sb - sa) / n, 'failure_to_success': gain, 'success_to_failure': loss,
               'original_episode_seconds': sum(r['wall_seconds'] for r in left.values()),
               'fp32_episode_seconds': sum(r['wall_seconds'] for r in right.values())}
        results.append(row)
        print(f'| {task} | {sa}/{n} | {sb}/{n} | {row["delta_pp"]:+.1f} | {gain} | {loss} |')
    n = sum(r['episodes'] for r in results)
    sa = sum(r['original_successes'] for r in results)
    sb = sum(r['fp32_successes'] for r in results)
    print(f'Total: {sa}/{n} ({100*sa/n:.1f}%) -> {sb}/{n} ({100*sb/n:.1f}%)')
    report = {'control': str(a.control), 'fp32': str(a.fp32), 'tasks': results,
              'original_failure_stages': failure_table(a.control, ma['tasks']),
              'fp32_failure_stages': failure_table(a.fp32, mb['tasks']),
              'verification': verification,
              'evaluation_wall_seconds': [ma['wall_seconds_including_startup'], mb['wall_seconds_including_startup']],
              'note': 'Single pilot run; paired seeds do not remove renderer nondeterminism.'}
    write_json(a.fp32 / 'precision_comparison.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    check = subs.add_parser('check', help='Read checkpoint/dataset headers only; no training or CUDA')
    train_parser = subs.add_parser('train')
    for p in (check, train_parser):
        p.add_argument('--from-base', action='store_true',
                       help='Start fresh from pinned lerobot/smolvla_base with dataset normalization')
        p.add_argument('--policy-path', type=Path,
                       help='Starting trained checkpoint; incompatible with --from-base')
        p.add_argument('--dataset-root', type=Path, default=DATA)
    train_parser.add_argument('--precision', choices=['original', 'trainable_fp32'], required=True)
    train_parser.add_argument('--output-dir', type=Path, required=True)
    train_parser.add_argument('--steps', type=int)
    train_parser.add_argument('--batch-size', type=int, default=8)
    train_parser.add_argument('--seed', type=int, default=1000)
    train_parser.add_argument('--lr', type=float)
    train_parser.add_argument('--final-lr', type=float)
    train_parser.add_argument('--warmup-steps', type=int)
    train_parser.add_argument('--save-freq', type=int)
    train_parser.add_argument('--max-vram-gb', type=float, default=7.0)
    train_parser.add_argument('--match-baseline', type=Path,
                              help='Require full training budget and dataset stats to match this baseline')
    baseline_check = subs.add_parser('check-baseline', help='Read historical baseline/evaluation evidence only')
    baseline_check.add_argument('--policy-path', type=Path, default=BASE)
    baseline_check.add_argument('--dataset-root', type=Path, default=DATA)
    baseline_check.add_argument('--evaluation', type=Path, required=True)
    baseline_check.add_argument('--tasks', default=LOW6)
    baseline_check.add_argument('--episodes', type=int, default=10)
    ev = subs.add_parser('eval')
    task = subs.add_parser('_eval-task', help=argparse.SUPPRESS)
    for p in (ev, task):
        p.add_argument('--policy-path', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--episodes', type=int, default=10)
    ev.add_argument('--tasks', default=LOW6)
    task.add_argument('--task', required=True)
    comp = subs.add_parser('compare')
    comp.add_argument('--control', type=Path, required=True)
    comp.add_argument('--fp32', type=Path, required=True)
    comp.add_argument('--legacy-control', action='store_true',
                      help='Reuse historical baseline evaluation; verify saved config and original eval log')
    comp.add_argument('--control-policy-path', type=Path, default=BASE)
    a = parser.parse_args()
    if a.command in ('check', 'train'):
        resolve_start(a)
    if a.command == 'train':
        training_defaults(a)
    if a.command == 'check':
        print(json.dumps(validate_inputs(a.policy_path, a.dataset_root), indent=2, ensure_ascii=False))
    elif a.command == 'check-baseline':
        validate_inputs(a.policy_path, a.dataset_root)
        cfg = verify_baseline_data(a.policy_path, a.dataset_root)
        evidence = historical_evaluation(a.evaluation, a.policy_path, a.tasks.split(), a.episodes)
        print(json.dumps({'training': {k: cfg[k] for k in ('steps', 'batch_size', 'seed')},
                          'evaluation': evidence, 'dataset_normalization_matches': True}, indent=2))
    else:
        {'train': train, 'eval': evaluate, '_eval-task': eval_task, 'compare': compare}[a.command](a)


if __name__ == '__main__':
    main()
