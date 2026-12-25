"""Check the four published plans and exercise the local SFT → RL pipeline on CPU."""
import json
import subprocess
from pathlib import Path

import pytest

from src.hypergrid.summary import summarize
from src.hypergrid.train import prepare, run_stage
from src.hypergrid.utils.grid import Grid

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / 'src' / 'hypergrid' / 'tasks'


@pytest.mark.parametrize('name, sft, rl', [
    ('single_task/learning_curves', 1, 3), ('single_task/comparison', 10, 50),
    ('single_task/group_size', 10, 100), ('two_task/comparison', 10, 50)
])
def test_experiment_plan(tmp_path, name, sft, rl):
    task, experiment = name.replace('_', '-').split('/')
    options = [] if experiment == 'comparison' else ['--experiment', experiment]
    root = tmp_path / 'runs/hypergrid' / (task if not options else f'{task}-{experiment}')
    subprocess.run([ROOT / 'scripts/run-hypergrid.sh', task, *options, '--prepare-only'], cwd=tmp_path, check=True)
    plan = json.loads((root / 'plan.json').read_text())
    assert plan['task'] == task.replace('-', '_')
    assert not (root / 'sft').exists() and not (root / 'rl').exists()
    assert len(list(root.glob('demonstrations_*.json'))) == len(plan['tasks'])
    grids = [Grid(**spec) for spec in plan['tasks']]
    dual = plan['task'] == 'two_task'
    assert [grid.prompt_token for grid in grids] == ([3, 5] if dual else [3])
    assert any(m['name'] == 'maxrl' for m in plan['methods']) == dual
    assert grids[0].reward_map()[2, 2] == 2.6
    if dual:
        assert grids[1].reward_map()[1, 4] == 2.6
        assert grids[1].reward_map()[2, 2] != 2.6
    assert len(plan['sft_tasks']) == sft
    assert len(plan['rl_tasks']) == rl
    assert [job['seed'] for job in plan['rl_tasks']] == plan['seeds'] * (rl // sft)


def test_two_task_excludes_single_task_sweeps(tmp_path):
    result = subprocess.run([ROOT / 'scripts/run-hypergrid.sh', 'two-task', '--experiment', 'group-size',
                             '--prepare-only'], cwd=tmp_path, capture_output=True)
    assert result.returncode == 2 and not list(tmp_path.iterdir())


def small_config(path):
    config = json.loads((TASKS / path).read_text())
    config['model'].update(width=16, feedforward=32, layers=1)
    config['seeds'] = [31]
    config['sft'].update(updates=1, interval=1, batch_size=8)
    config['rl'].update(updates=1, interval=1, group_size=16)
    return config


def test_single_prompt_maxrl_warns_and_runs(tmp_path):
    config = small_config('single_task/learning_curves.json')
    config['methods'] = [{'name': 'maxrl'}]
    path = tmp_path / 'one.json'
    path.write_text(json.dumps(config))
    root = tmp_path / 'one'
    with pytest.warns(UserWarning, match='cannot reweight across prompts'):
        prepare(path, root)
    run_stage(root, 'sft', 0)
    run_stage(root, 'rl', 0)
    assert next(summarize(root))['method'] == config['methods'][0]


def test_local_run(tmp_path):
    config = small_config('two_task/comparison.json')
    (tmp_path / 'test.json').write_text(json.dumps(config))
    subprocess.run([ROOT / 'scripts/run-hypergrid.sh', 'test.json', 'small run'], cwd=tmp_path, check=True)
    root = tmp_path / 'small run'
    sft = json.loads((root / 'sft/seed_31/eval_0001.json').read_text())
    results = list(summarize(root))
    assert [r['method'] for r in results] == config['methods']
    for i, result in enumerate(results):
        initial = json.loads((root / f'rl/task_{i:03d}/eval_0000.json').read_text())
        assert initial['actor_sha256'] == sft['actor_sha256']
        assert 0 <= result['peaks_kept']['mean'] <= 8
        assert result['terminal_kl']['mean'] >= -1e-9
        assert result['terminal_kl']['std'] is None
    assert all(r['step'] == 0 for r in summarize(root, target=0))
    missed = list(summarize(root, target=3))
    assert len(missed) == len(results)
    assert all(r['step'] == 1 and not r['target_reached'] for r in missed)


def test_group_size_uses_common_step_and_sample_deviation(tmp_path):
    config = small_config('single_task/learning_curves.json')
    config['seeds'] = [31, 32]
    config['methods'] = [{'name': 'beta-bpo', 'beta': 1, 'ridge': 0.24}]
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    root = tmp_path / 'ablation'
    prepare(path, root)
    for i, (initial, kl) in enumerate([(2.60, 0.5), (2.50, 1.5)]):
        directory = root / f'rl/task_{i:03d}'
        directory.mkdir(parents=True, exist_ok=True)
        for step, reward in enumerate([initial, 2.59]):
            record = dict(mean_expected_reward=reward, task_a=dict(
                terminal_kl=kl, peak_probabilities=[0.05, 0.04, 0.10, 0.20]))
            (directory / f'eval_{step:04d}.json').write_text(json.dumps(record))
    result, = summarize(root, target=2.59)
    assert result['step'] == 1
    assert result['target_reached']
    assert result['peaks_kept'] == {'mean': 3, 'std': 0}
    assert result['terminal_kl'] == {'mean': 1, 'std': pytest.approx(2 ** -0.5)}
