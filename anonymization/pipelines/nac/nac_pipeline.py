from ...pipelines.pipeline import  Pipeline
from ...modules.nac.anonymizer import Anonymizer as NACanonymizer
from .data import (SCPPathDataset, nac_voice_mapping, nac_ds_type, mapping_stamp, prepare_output_dir,
                   output_wav_name, write_kaldi_dir)
from utils import setup_logger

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
            devices: for now, we only support single-GPU inference, so only the first element of the list will be used.
                If you really want to make your GPUs go brrrr, consider checking out the original repo of the system.
        """
        self.device = devices[0]  # completely ignoring what comes afterward
        self.force_compute = force_compute
        checkpoint_dir = os.path.expanduser(config['modules']['model']['checkpoint_dir'])
        voice_dirs = [config['modules']['model']['voice_dir']]  # only one voice dir for now

        logger.info('Instantiating anonymizer model...')
        self.anonymizer = NACanonymizer(
            checkpoint_dir=checkpoint_dir,
            voice_dirs=voice_dirs
        ).to(self.device)
        logger.info('Done.')

        # keep the config-ball (i literally just made up that name) for later
        self.config = config


    def run_anonymization_pipeline(self, datasets):
        logger.info('Running NAC (normal pipeline)...')
        model_cfg = self.config['modules']['model']
        voice_dir = model_cfg['voice_dir']
        # Same voices, output layout (<data_dir>/<ds><suffix>/wav/<stem>.wav + a Kaldi dir) and resume rule as
        # the GPU pipeline (nac_pipeline_accelerate.py), so CPU and GPU runs give the same kind of B4 output.
        results_dir = self.config['data_dir']

        for i, (dataset_name, dataset_path) in enumerate(datasets.items()):
            logger.info(f"{i + 1}/{len(datasets)}: Processing {dataset_name}...")

            # VPC datasets: a random voice from voice_dir per utterance (upstream); others: generated mapping
            mapping_file, utt2spk_file = nac_voice_mapping(dataset_name, dataset_path, model_cfg)
            logger.info(f'Speaker mapping: {mapping_file or "random voice per utterance"}')
            scp_dataset = SCPPathDataset(
                scp_file=os.path.join(dataset_path, "wav.scp"),
                root='.',  # this assumes that the method is always called by the main script
                ds_type=nac_ds_type(dataset_name),
                voice_folder=voice_dir,  # only used when there is no mapping file
                speaker_level=False,
                mapping_file=mapping_file,
                utt2spk_file=utt2spk_file,
            )

            # create individual result folder for dataset (refuses outputs of a run with another mapping)
            ds_out_dir = os.path.join(results_dir, f'{dataset_name}{self.config["anon_suffix"]}')
            ds_out_folder = os.path.join(ds_out_dir, 'wav')
            prepare_output_dir(ds_out_folder, mapping_stamp(mapping_file, utt2spk_file, voice_dir),
                               self.force_compute)

            # barbarically loop through dataset, anonymize, write to disk
            # could be sped up by using multiple jobs or sharing across gpus
            # this implementation is more basic, see original repo to run across multiple gpus with Accelerate
            tot_files = len(scp_dataset)
            for j, (utt_id, file_path, basename, proxy_speaker) in enumerate(scp_dataset, start=1):
                out_path = os.path.join(ds_out_folder, output_wav_name(basename))
                if os.path.exists(out_path):  # resume, like inference.py
                    continue
                logger.info(f'[{j}/{tot_files}] Anonymizing {utt_id}\t| proxy spk {proxy_speaker}')

                anon_wav = self.anonymizer(file_path, target_voice_id=proxy_speaker)
                # encodec operates at 24k, needs resampling
                anon_wav_16k = resample(anon_wav, orig_sr=self.anonymizer.model.config.sample_rate, target_sr=16000)

                logger.info(f'Saving to {out_path}')
                sf.write(out_path, anon_wav_16k, samplerate=16000)

            n_listed, n_missing = write_kaldi_dir(dataset_path, ds_out_dir)
            logger.info(f'{ds_out_dir}: wav.scp with {n_listed} utterances ({n_missing} without an output file)')
            logger.info('Done.')
