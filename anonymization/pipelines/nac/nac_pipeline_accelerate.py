from ...pipelines.pipeline import Pipeline
from ...modules.nac.anonymizer import Anonymizer as NACAnonymizer
from .data import (nac_voice_mapping, nac_ds_type, mapping_stamp, prepare_output_dir,
                   write_kaldi_dir)
from utils import setup_logger
import subprocess

import os
import soundfile as sf
from librosa import resample

logger = setup_logger(__name__)


class NACPipeline(Pipeline):
    def __init__(self, config: dict, force_compute: bool = False, devices: list = [0]):
        """
        Initialize NAC model.

        Args:
            config: dictionary of various configurations.
            force_compute: delete the existing outputs and regenerate them (otherwise an interrupted run
                resumes, see data.prepare_output_dir).
            devices: list of devices to use. They should be cuda devices.
        """
        self.devices = devices
        self.config = config
        self.force_compute = force_compute

        # just instantiate the model once to download the checkpoints if needed
        NACAnonymizer(checkpoint_dir=os.path.expanduser(self.config['modules']['model']['checkpoint_dir']))



    def run_anonymization_pipeline(self, datasets):
        logger.info('Running NAC with Accelerate...')
        model_cfg = self.config['modules']['model']
        checkpoint_dir = os.path.expanduser(model_cfg['checkpoint_dir'])
        voice_dir = model_cfg['voice_dir']  # only one voice dir for now
        results_dir = self.config['data_dir']
        anon_suffix = self.config['anon_suffix']

        # create result folder if needed
        if not os.path.isdir(results_dir):
            os.makedirs(results_dir)

        for i, (dataset_name, dataset_path) in enumerate(datasets.items()):
            logger.info(f"{i + 1}/{len(datasets)}: Processing {dataset_name}...")

            scp_file = os.path.join(dataset_path, 'wav.scp')
            root = '.'

            # Voices (data.nac_voice_mapping, shared with the CPU pipeline): VPC datasets keep the upstream
            # behaviour (no mapping -> a random voice per utterance), so B4 baseline numbers stay comparable;
            # other datasets (e.g. the health corpora) get a generated mapping (default one voice per
            # utterance, mapping_level: spk for one per speaker), computed once here so every GPU process
            # uses the same one.
            mapping_file, utt2spk_file = nac_voice_mapping(dataset_name, dataset_path, model_cfg)

            # create individual result folder for dataset; inference.py skips outputs that already exist, so
            # outputs from a run with another mapping are refused (or deleted with force_compute) first
            ds_out_dir = os.path.join(results_dir, f'{dataset_name}{anon_suffix}')
            ds_out_folder = os.path.join(ds_out_dir, 'wav')
            prepare_output_dir(ds_out_folder, mapping_stamp(mapping_file, utt2spk_file, voice_dir),
                               self.force_compute)

            args_to_run = [
                'accelerate', 'launch',
                '--config_file', 'anonymization/modules/nac/accelerate_config.yaml',
                f'--num_processes={len(self.devices)}',
            ]

            if len(self.devices) > 1:
                # accelerate sets the workers' CUDA_VISIBLE_DEVICES to these ids, while torch numbers only the
                # GPUs visible here (cuda:0..n-1), so map them back to the entries of our CUDA_VISIBLE_DEVICES
                visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
                gpu_ids = [visible[dv.index] if dv.index < len(visible) and visible[dv.index] else str(dv.index)
                           for dv in self.devices]
                args_to_run.append('--gpu_ids=' + ','.join(gpu_ids))

            args_to_run.extend([
                'anonymization/pipelines/nac/inference.py', scp_file, ds_out_folder, checkpoint_dir,
                '--data_root', root,
                '--voice_dir', str(voice_dir),
                '--ds_type', nac_ds_type(dataset_name),
                '--target_rate', '16000'
            ])
            if mapping_file:
                logger.info(f'Speaker mapping: {mapping_file}')
                args_to_run.extend(['--mapping_file', mapping_file, '--utt2spk', utt2spk_file])

            if subprocess.run(args_to_run).returncode != 0:
                exit(1)
            n_listed, n_missing = write_kaldi_dir(dataset_path, ds_out_dir)
            logger.info(f'{ds_out_dir}: wav.scp with {n_listed} utterances ({n_missing} without an output file)')
            logger.info('Done.')
