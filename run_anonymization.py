# We need to set CUDA_VISIBLE_DEVICES before we import Pytorch, so we will read all arguments directly on startup
from argparse import ArgumentParser
import os
parser = ArgumentParser()

def _str_to_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.lower() in ('true', 'yes', '1')
    return bool(v)

parser.add_argument('--config', default='anon_config.yaml')
parser.add_argument('--gpu_ids', default='0')
parser.add_argument('--force_compute', default='false', type=str)
args = parser.parse_args()
args.force_compute = _str_to_bool(args.force_compute)

if 'CUDA_VISIBLE_DEVICES' not in os.environ:  # do not overwrite previously set devices
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_ids
# CUDA_VISIBLE_DEVICES is more important than the gpu_ids arg. torch renumbers the visible GPUs from 0, so
# --gpu_ids 2 (CUDA_VISIBLE_DEVICES=2) is cuda:0 in this process; cuda:2 would be an invalid device ordinal.
args.gpu_ids = ",".join([str(i) for i, _ in enumerate(os.environ['CUDA_VISIBLE_DEVICES'].split(","))])

from pathlib import Path
import subprocess
import sys
import torch

# Apply torchaudio compatibility patch before importing speechbrain
import torchaudio
if not hasattr(torchaudio, 'list_audio_backends'):
    def list_audio_backends():
        return ['soundfile', 'sox', 'ffmpeg']
    torchaudio.list_audio_backends = list_audio_backends

# Offline cluster: torch.hub repos are pre-placed in <repo>/.cache/torch/hub (health/cluster/offline/apply_offline_bundle.sh).
# Default TORCH_HOME there when the caller did not set it (health/setup/cache_env.sh does), and load hub repos
# that exist in that cache from disk (source='local'), so torch.hub never needs to contact github.com.
_repo_torch_home = Path(__file__).resolve().parent / '.cache' / 'torch'
if (_repo_torch_home / 'hub').is_dir():  # only on machines that use the in-repo offline cache
    os.environ.setdefault('TORCH_HOME', str(_repo_torch_home))
    # The pipeline install.sh scripts run below rm -rf their exp/*_models folder when the script's hash
    # changed (env.sh trigger_new_install); offline, nothing can be re-downloaded. Same default as
    # health/setup/cache_env.sh, for runs started without sourcing it.
    os.environ.setdefault('NEW_INSTALL_TRIGGER', 'no')
# Without an explicit ref, torch.hub first asks github.com whether the repo has a 'main' branch, even when
# the cache exists. It only falls back to the cache on a URLError; a dropped connection
# (http.client.RemoteDisconnected) crashes instead, so these repos must never take the 'github' path.
_LOCAL_HUB_REPOS = {'snakers4/silero-vad', 'deep-privacy/SA-toolkit'}
_torch_hub_load = torch.hub.load


def _hub_load_prefer_local(repo_or_dir, model, *args, source='github', **kwargs):
    if source == 'github' and isinstance(repo_or_dir, str):
        repo, _, ref = repo_or_dir.partition(':')
        if repo in _LOCAL_HUB_REPOS:
            base = Path(torch.hub.get_dir()) / repo.replace('/', '_')
            candidates = [f'{base}_{ref}'] if ref else [f'{base}_main', f'{base}_master']
            for local_dir in candidates:
                if Path(local_dir, 'hubconf.py').is_file():
                    return _torch_hub_load(local_dir, model, *args, source='local', **kwargs)
            print(f'WARNING: no cached copy of {repo_or_dir} in {torch.hub.get_dir()}; '
                  f'torch.hub will try to download it from GitHub')
    return _torch_hub_load(repo_or_dir, model, *args, source=source, **kwargs)


torch.hub.load = _hub_load_prefer_local

from utils import parse_yaml, get_datasets, check_dependencies, setup_logger

logger = setup_logger(__name__)

def shell_run(cmd):
    if subprocess.run(['bash', cmd]).returncode != 0:
        logger.error(f'Failed to bash execute: {cmd}')
        sys.exit(1)


def check_dependencies_in_venv(requirements_file, venv_dir):
    """Run check_dependencies using the given venv's Python (for pipelines with isolated venv)."""
    venv_python = Path(venv_dir) / 'bin' / 'python'
    if not venv_python.exists():
        venv_python = Path(venv_dir) / 'Scripts' / 'python.exe'
    if not venv_python.exists():
        raise FileNotFoundError(f'Python not found in venv: {venv_dir}')
    code = f"import sys; sys.path.insert(0, '.'); from utils import check_dependencies; check_dependencies('{requirements_file}')"
    result = subprocess.run([str(venv_python), '-c', code], cwd=Path(__file__).parent)
    if result.returncode != 0:
        sys.exit(result.returncode)

if __name__ == '__main__':

    config = parse_yaml(Path(args.config))

    # For isolated-venv pipelines: run install first (creates venv), then re-exec with that venv
    if config['pipeline'] in ('sttts', 'sttts_multi'):
        install_script = 'anonymization/pipelines/sttts/install.sh' if config['pipeline'] == 'sttts' else 'anonymization/pipelines/sttts_multi/install.sh'
        shell_run(install_script)
        venv_name = 'venv_sttts' if config['pipeline'] == 'sttts' else 'venv_sttts_multi'
        venv_python = Path(__file__).parent / venv_name / 'bin' / 'python'
        if venv_python.exists() and Path(sys.executable).resolve() != venv_python.resolve():
            os.execv(str(venv_python), [str(venv_python)] + sys.argv)

    datasets = get_datasets(config)

    gpus = args.gpu_ids.split(',')

    devices = []
    if torch.cuda.is_available():
        for gpu in gpus:
            devices.append(torch.device(f'cuda:{gpu}'))
    else:
        devices.append(torch.device('cpu'))

    if config['pipeline'] == "mcadams":
        from anonymization.pipelines.mcadams import McAdamsPipeline as pipeline
    elif config['pipeline'] == "sttts":
        shell_run('anonymization/pipelines/sttts/install.sh')
        check_dependencies_in_venv('anonymization/pipelines/sttts/requirements.txt',
                                   Path(__file__).parent / 'venv_sttts')
        if "download_precomputed_intermediate_repr" in config and config["download_precomputed_intermediate_repr"]:
            shell_run('anonymization/pipelines/sttts/download_precomputed_intermediate_repr.sh')
        venv_dir = Path(__file__).parent / 'venv_sttts'
        os.environ['ESPEAK_DATA_PATH'] = str(venv_dir / 'share' / 'espeak-ng-data')
        os.environ['PHONEMIZER_ESPEAK_LIBRARY'] = str(venv_dir / 'lib' / 'libespeak-ng.so')
        from anonymization.pipelines.sttts import STTTSPipeline as pipeline
    elif config['pipeline'] == "sttts_multi":
        shell_run('anonymization/pipelines/sttts_multi/install.sh')
        check_dependencies_in_venv('anonymization/pipelines/sttts_multi/requirements.txt',
                                   Path(__file__).parent / 'venv_sttts_multi')
        if "download_precomputed_intermediate_repr" in config and config["download_precomputed_intermediate_repr"]:
            shell_run('anonymization/pipelines/sttts_multi/download_precomputed_intermediate_repr.sh')
        venv_dir = Path(__file__).parent / 'venv_sttts_multi'
        os.environ['ESPEAK_DATA_PATH'] = str(venv_dir / 'share' / 'espeak-ng-data')
        os.environ['PHONEMIZER_ESPEAK_LIBRARY'] = str(venv_dir / 'lib' / 'libespeak-ng.so')
        from anonymization.pipelines.sttts_multi import STTTSMultiPipeline as pipeline
    elif config['pipeline'] == "nac":
        shell_run('anonymization/pipelines/nac/install.sh')
        sys.path.append(os.path.join(os.path.dirname(__file__), 'anonymization/modules/nac/coqui_tts/'))
        if devices[0] == torch.device('cpu'):
            from anonymization.pipelines.nac.nac_pipeline import NACPipeline as pipeline
        else:
            from anonymization.pipelines.nac.nac_pipeline_accelerate import NACPipeline as pipeline
    elif config['pipeline'] == "asrbn":
        shell_run('anonymization/pipelines/asrbn/install.sh')
        check_dependencies('anonymization/pipelines/asrbn/requirements.txt')
        from anonymization.pipelines.asrbn import ASRBNPipeline as pipeline
    elif config['pipeline'] == "ssl":
        shell_run('anonymization/pipelines/ssl/install.sh')
        check_dependencies('anonymization/pipelines/ssl/requirements.txt')
        from anonymization.pipelines.ssl.ssl_pipeline import SSLPipeline as pipeline
    elif config['pipeline'] == "knnvc":
        # kNN-VC and the resynthesis-only control (health study; code and models from
        # health/anonymize/knnvc/apply_knnvc_bundle.sh, no installer)
        from anonymization.pipelines.knnvc import KnnVCPipeline as pipeline
    elif config['pipeline'] == "template":
        from anonymization.pipelines.template import TemplatePipeline as pipeline
    else:
        raise ValueError(f"Pipeline {config['pipeline']} not defined/imported")

    logger.info(f'Running pipeline: {config["pipeline"]}')
    p = pipeline(config=config, force_compute=args.force_compute, devices=devices)
    p.run_anonymization_pipeline(datasets)
