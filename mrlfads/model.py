"""
Multi-Regional Latent Factor Analysis via Dynamical Systems (MR-LFADS).

This module implements MR-LFADS, a sequential autoencoder for jointly modeling
neural population activity from multiple brain regions, as well as communication
between the regions.

Architecture:
- MRLFADS: Coordinates multiple SRLFADS instances with inter-regional communication
  - SRLFADS (per region): Readin → Encoder → Decoder → Readout
    - Readin: Session-specific input embedding
    - Encoder: Initial condition (IC) and controller input (CI) inference
    - Decoder: Controller RNN → Generator RNN → Factor projection
    - Readout: Session-specific neural activity reconstruction
  - Communicator: Inter-regional message passing between areas

Reference:
    Liu, Sacks & Golub. "Accurate Identification of Communication Between Multiple
    Interacting Neural Populations." ICML 2025.
    https://arxiv.org/abs/2506.19094 (OpenReview: https://openreview.net/forum?id=O14GjxDAt3)
"""
import os
import torch
import numpy as np
import pytorch_lightning as pl
from torch import nn
from typing import Dict, List, Tuple

import config.paths as path
from .blocks.encoder import SREncoder, BiEncoder
from .blocks.decoder import SRDecoder
from .blocks.communicator import Communicator
from .blocks.globalvars import EmptyGlobalVar
from .blocks.processors import CommunicatorProcessor, DecoderProcessor, ReadoutProcessor
from .utils.common_utils import Batch, SaveVariables, HoldoutNeuron, get_insert_func, HParams, pad_by_index, deep_clone_tensors, CoordinatedDropout
from .utils.torch_utils import MLPBase, EMAMetric, det

class MRLFADS(pl.LightningModule):
    def __init__(
        self,
        # ----- main parameters ---------------------- #
        areas_params: dict,                                   # contains area-specific parameters
        num_other_areas: int,                                 # number of other areas (total areas - 1)
        seq_len: int,                                         # sequence length of data
        ic_enc_seq_len: int,                                  # sequence length for i.c. encoder
        
        # ----- regularization parameters ------------ #
        # `start_epoch` determines when the penalty begins to apply
        # `increase_epoch` determines the amount of epoch it takes for the penalty to ramp up to max value
        # `scale` determines the penalty max value
        l2_start_epoch: int,
        l2_increase_epoch: int,
        l2_scale: float,
        kl_start_epoch_co: int,
        kl_increase_epoch_co: int,
        kl_co_scale: float,
        kl_start_epoch_com: int,
        kl_increase_epoch_com: int,
        kl_com_scale: float,
        kl_ic_scale: float,                                   # shares same ramp schedule as kl_co
        
        kl_co_scale_init: float = 0.0,                        # kl_co starts at this value
        kl_start_epoch_gv: int = 0,                           # for global module (optional)
        kl_increase_epoch_gv: int = 1,
        kl_gv_scale: float = 0.0,
        
        # ----- learning rate related parameters ----- #
        lr_scheduler_type: str = 'ReduceLROnPlateau',         # deprecated, only default supported
        lr_init: float = 4.0e-3,
        lr_stop: float = 1.0e-5,
        lr_decay: float = 0.95,
        lr_patience: int = 6,
        lr_adam_beta1: float = 0.9,
        lr_adam_beta2: float = 0.99,
        lr_adam_epsilon: float = 1.0e-8,
        lr_pct_start: float = 0.2,
        weight_decay: float = 0.0,
        
        # ----- global modules ----------------------- #
        global_area = None,
        global_encoder = None,
        
        # ----- misc parameters ---------------------- #
        # Train/validation parameters
        dropout_rate: float = 0.3,
        cd_rate: float = None,                                # coordinated dropout
        cell_clip: float = 5.0,
        hn_indices: dict = {},                                # holdout neuron indices
        detach_hn = True,
        do_compile: bool = True,                              # use torch.compile
        save_full_output: bool = False,                       # save readout prediction for all sessions
        
        # Overrides
        kl_com_scale_override: dict = {},                     # kl_com specifications
        
        # Alternative model architecture types
        multi_session_comm_type: str = 'zero_pad',            # 'zero_pad', 'no_pad_detach', 'no_pad_no_detach'
        model_type: str = 'rate',
        
        # For ragged sequences
        ragged: bool = False,
        ragged_args: dict = {},
    ):
        """Initialize the MR-LFADS model with multi-regional configuration."""
        super().__init__()
        
        # ----- Hyperparameters -------------- #
        self.save_hyperparameters(
            ignore = [
                "global_area", "global_encoder", "kl_gv_scale", 
                "do_compile", "save_full_output", "ragged_args",
            ]
        )
        hps = self.hparams  
        self.fit_metric = EMAMetric(momentum=0.3) 
        hps.kl_gv_scale = kl_gv_scale
        self.do_compile = do_compile
        self.save_full_output = save_full_output
        hps.ragged_args = ragged_args

        # ----- Other Setups ----------------- #
        
        # Build global area (defaults to placeholder `EmptyGlobalVar`)
        if isinstance(global_area, type(None)): self.global_area = EmptyGlobalVar(hps.areas_params)
        else: self.global_area = global_area
        hps.gv_dim = self.global_area.hparams.gv_dim
        
        # Build all the areas (SR-LFADS)
        self.area_names = list(areas_params.keys())
        self._build_areas(areas_params)
        
        # Build global encoder (defaults to None)
        # Has to be after SR-LFADS build
        if not isinstance(global_encoder, type(None)):
            self.global_encoder = global_encoder
        else:
            self.global_encoder = None
            
        # Build heldout validation for pre- and post-processing
        self.holdout = HoldoutNeuron(self.hparams)
        # Build coordinated dropout
        self.coor_dropout = CoordinatedDropout(self.hparams)
        
        # Build parallel processors
        self._build_processors(self.do_compile)

    def forward(
        self,
        batch: dict,
        sample: bool = False,
    ):
        """
        Notes for time indexing:
            Decoding step: f_{t-1, o} → u_{t, s} + m_{t, s} → f_{t, s} → r_{t, s}
        """
        hps = self.hparams
        
        # ----- Initial Setups --------------- #
        # Calculate total batch_size
        sessions = sorted(batch.keys())
        batch_sizes = [batch[s].encod_data[ list(batch[s].encod_data.keys())[0] ].size(0) for s in sessions]
        batch_size = sum(batch_sizes)
        self._build_save_var(batch_sizes)
        
        # Concatenate external inputs
        ext_inputs = []
        for ia, (area_name, area) in enumerate(self.areas.items()):
            ahps = area.hparams
            
            temp = []
            for s in sessions:
                if area_name in batch[s].ext_input.keys():
                    temp.append(batch[s].ext_input[area_name])
                else:
                    temp.append(torch.zeros(batch_sizes[s], hps.seq_len, 0, device=self.device))
                
            ext_input = torch.cat(temp)
            ext_inputs.append(ext_input.float())
        ext_inputs = tuple(ext_inputs)
        
        # Build area data dict first (before global encoder)
        area_data_dict = {} # store data processed by readin
        for ia, (area_name, area) in enumerate(self.areas.items()):
            ahps = area.hparams
            data = torch.cat([area.readin[s](batch[s].encod_data[area_name].float()) for s in sessions])
            area_data_dict[area_name] = data
        
        # Build global encoder
        if self.global_encoder:
            self.global_encoder.build(
                area_data_dict,
                hps,
                {an: area.ic_prior for an, area in self.areas.items()}
            )
            
        # Mask held-out neurons
        if hps.model_type == 'rate':
            mask_hn = (len(hps.hn_indices) > 0)
        else:
            mask_hn = False
        
        # ----- Run ENCODE ------------------- #
        emission_states = []
        for ia, (area_name, area) in enumerate(self.areas.items()):
            
            ahps = area.hparams
            encoder = area.encoder if area.encoder else self.global_encoder
            
            # readin --> encoder --> icsampler (controller, generator and factors)
            data = area_data_dict[area_name]
            (ic_params, ci), (con_init, gen_init, factor_init) = encoder(
                data.float(), sample=sample, area_name=area_name,
            )
            rates_init = {s: area.readout[s](factor_init) for s in sessions}
            
            # Save the results
            state = torch.cat([torch.tile(con_init, (batch_size, 1)), gen_init, factor_init], dim=1)
            self.save_var[area_name].states[:,0,:] = state # this causes state to have +1 length
            self.save_var[area_name].inputs[..., :area.hparams.ci_dim] = ci
            self.save_var[area_name].ic_params = ic_params
            
            # Save <...> as emission according to model type
            rates_init = self._build_emission_states(rates_init, area, batch_sizes, sessions)
            if hps.model_type == 'rate':
                emission_states.append( rates_init )
            elif hps.model_type == 'factor':
                emission_states.append( factor_init )
            elif hps.model_type == 'generator':
                emission_states.append( gen_init )
            else:
                raise ValueError()
            
        self.global_area.build(
            self.current_info,
            self.current_batch,
            area_data_dict,
            hps,
        ) # build global area based on data/metadata
            
        # ----- Run DECODE ------------------- #
        for t in range(hps.seq_len - hps.ic_enc_seq_len):
            
            # ----- Global signals -------------- # 
            # Global area input
            gv_params, gv_samp = self.global_area(
                t + hps.ic_enc_seq_len, # time is adjusted here
                sample=sample,
                emission_states=emission_states,
            )
            for ia, area_name in enumerate(self.area_names):
                self.save_var[area_name].gv_params[:,t,:] = gv_params
            
            # ----- Communicator ----------------- # 
            # Build noise for communicator sampling
            com_noise = []
            for ia, (area_name, area) in enumerate(self.areas.items()):
                ahps = area.hparams
                eps = torch.randn(batch_size, ahps.com_dim * hps.num_other_areas, device=data.device)
                com_noise.append(eps)
            
            # Communicator step (parallel)
            com_kwargs = {'batch_sizes': batch_sizes}
            if gv_samp.shape[-1] > 0: com_kwargs.update({'gv_samp': gv_samp, 't': t})

            com_outputs, com_params = self.cprocessor(
                emission_states,
                sample=sample,
                mask_hn=mask_hn,
                com_noise = tuple(com_noise),
                **com_kwargs,
            )
            
            # Store communicator outputs for all areas
            for ia, area_name in enumerate(self.area_names):
                ahps = self.areas[area_name].hparams
                if com_outputs[ia] is not None:
                    self.save_var[area_name].inputs[:, t, ahps.ci_dim: ahps.ci_dim + ahps.com_dim * ahps.num_other_areas] = com_outputs[ia]
                    self.save_var[area_name].com_params[:, t, :] = com_params[ia]
               
            # ----- External Inputs -------------- # 
            # Manual input (sequential)
            ext_inputs_dict = {}
            for ia, area_name in enumerate(self.area_names):
                
                # Modify so that ext_input accounts for hps.ic_enc_seq_len
                ext_input = ext_inputs[ia][:, hps.ic_enc_seq_len + t]
                self.save_var[area_name].ext_inputs[:,t,:] = ext_input.detach()
                ext_inputs_dict[area_name] = ext_input
                
            # ----- Decoder ---------------------- # 
            # Prepare inputs for all areas' decoders
            decoder_inputs = []
            decoder_states = []

            for area_name in self.area_names:
                ahps = self.areas[area_name].hparams
                states = self.save_var[area_name].states[:, t, :].clone()
                inputs = self.save_var[area_name].inputs[:, t, :].clone()
                ext_input = ext_inputs_dict[area_name]
                inputs = torch.cat([inputs, ext_input], dim=1)

                decoder_inputs.append( inputs )
                decoder_states.append( states )
                
            # Decoder noise
            dec_noise = []
            for ia, (area_name, area) in enumerate(self.areas.items()):
                ahps = area.hparams
                eps = torch.randn(batch_size, ahps.co_dim, device=data.device)
                dec_noise.append(eps)
                
            # Decoder step (parallel)
            new_states, co_params, con_outputs = self.dprocessor(
                tuple(decoder_inputs),
                tuple(decoder_states),
                sample=sample,
                dec_noise=tuple(dec_noise),
            )
            
            # Store decoder outputs
            for ia, area_name in enumerate(self.area_names):
                ahps = self.areas[area_name].hparams
                new_state = new_states[ia]
                self.save_var[area_name].states[:, t+1, :] = new_state
                self.save_var[area_name].co_params[:, t, :] = co_params[ia]
                if con_outputs[ia] is not None:
                    self.save_var[area_name].inputs[:, t, -ahps.co_dim:] = con_outputs[ia]
                    
            # ----- Readout ---------------------- # 
            outputs_tuple = self.rprocessor(
                new_states,
                batch_sizes,
            )
            
            # Store readout outputs and compute emissions
            emission_states = []
            for ia, (area_name, area) in enumerate(self.areas.items()):
                ahps = self.areas[area_name].hparams
                rates_cat_dict = {}
                for s in sessions:
                    self.outputs[area_name][s][:, t, :] = outputs_tuple[ia][s]
                    full_rates = area.readout[s](new_states[ia][..., -ahps.fac_dim:]) # output using readout for session s for all trials
                    rates_cat_dict[s] = full_rates
                    # full_rates itself is needed either way (it feeds
                    # _build_emission_states below), but retaining it for every
                    # session is only useful to cross-session analyses, so it is
                    # gated on save_full_output. See _build_save_var.
                    if self.save_full_output:
                        self.full_outputs[area_name][s][:, t, :] = full_rates.clone().detach()

                # Append to emission for next timestep
                if hps.model_type == 'rate':
                    rates_cat = self._build_emission_states(rates_cat_dict, area, batch_sizes, sessions)
                elif hps.model_type == 'factor':
                    rates_cat = new_states[ia][..., -ahps.fac_dim:]
                elif hps.model_type == 'generator':
                    rates_cat = new_states[ia][..., ahps.con_dim:-ahps.fac_dim]
                else:
                    raise ValueError()
                    
                emission_states.append( rates_cat )
            
            emission_states = tuple(emission_states)
                
            # ----- Heldout ------------------- # 
            if len(self.hparams.hn_indices) > 0:
                for ia, area_name in enumerate(self.area_names):
                    ahps = self.areas[area_name].hparams
                    new_state = new_states[ia]
                    factor_state_split = torch.split(new_state[..., -ahps.fac_dim:], batch_sizes)

                    for s in sessions:
                        if hps.detach_hn:
                            preds = self.areas[area_name].predictor[s](
                                factor_state_split[s].clone().detach()
                            )
                        else:
                            preds = self.areas[area_name].predictor[s](factor_state_split[s].clone())
                        self.preds[area_name][s][:, t, :] = preds
                
        return self.outputs

    def _shared_step(self, batch, batch_idx, step_type):
        """Run preprocessing, forward pass, loss computation, and logging for train/val/predict."""
        
        hps = self.hparams
        num_areas = len(self.areas)

        # ----- Preprocessing steps -------- #
        # store data
        sessions = sorted(batch.keys())
        self.current_info = {s: b[1] for s, b in batch.items()} 
        batch = {s: b[0] for s, b in batch.items()} # ignore info, only data is relevant
        self.raw_batch = {
            s: Batch(
                encod_data=deep_clone_tensors(batch[s].encod_data),
                ext_input=deep_clone_tensors(batch[s].ext_input),
            )
            for s in sessions
        } # stores data before heldout neurons are masked
        
        # holdout neuron, cd masking
        mfuncs =  [self.holdout.mask_data]
        if step_type == 'train': mfuncs += [self.coor_dropout.mask_data]
        batch = {s: self._mask_functions(batch[s], s, funcs=mfuncs) for s in sessions}
        
        # batch size calculation
        batch_sizes = [batch[s].encod_data[ list(batch[s].encod_data.keys())[0] ].size(0) for s in sessions]
        self.batch_size = batch_size = sum(batch_sizes)
        self.current_batch = batch
        
        # ----- Forward pass ----------------- # 
        self.forward(
            batch,
            sample = (step_type == "train"),
        )
        
        # ----- LOSS Calculation ------------- #
        # Compute ramping coefficients
        l2_ramp = self._compute_ramp(hps.l2_start_epoch, hps.l2_increase_epoch) # l1 shares this ramp
        kl_ramp_u = self._compute_ramp(hps.kl_start_epoch_co, hps.kl_increase_epoch_co, init=hps.kl_co_scale_init)
        kl_ramp_m = self._compute_ramp(hps.kl_start_epoch_com, hps.kl_increase_epoch_com)
        kl_ramp_g = self._compute_ramp(hps.kl_start_epoch_gv, hps.kl_increase_epoch_gv)
        
        # Calculate all losses
        mr_loss, mr_recon, mr_hn_loss = 0, 0, 0
        mr_kl_u, mr_kl_m, mr_kl_g, mr_r2 = 0, 0, 0, 0
        
        if self.global_encoder:
            mr_l2 = self.global_encoder.l2(hps.l2_scale)
        else:
            mr_l2 = 0
        
        for area_name, area in self.areas.items():
            
            ahps = area.hparams
            
            # ===== Reconstruction Loss ========== #
            rates_split = self.outputs[area_name]
            recon_all = [area.output_dist(
                    self.raw_batch[s].encod_data[area_name][:,hps.ic_enc_seq_len:],
                    rates_split[s]
                )
                for s in sessions
            ]
            # holdout neuron, cd masking
            mfuncs = [self.coor_dropout.mask_loss] if step_type == 'train' else []
            mfuncs += [self.holdout.mask_holdout]
            recon_all = [self._mask_functions(
                recon_all[s],
                area_name,
                s,
                funcs=mfuncs,
            )
            for s in sessions]
            
            # Handle ragged batches
            if hps.ragged:
                for s in sessions:
                    trial_lens = self.current_info[s][hps.ragged_args['ragged_info_name']]
                    recon_all[s] = self._mask_ragged_batches(recon_all[s], trial_lens)
            
            recon_all = [torch.sum(ra, dim=(1, 2)) for ra in recon_all] # uses sum except batch dim
            sess_recon = [ra.mean() for ra in recon_all]
            recon = torch.mean(torch.stack(sess_recon))
            mr_recon += recon
            
            # ===== Holdout Neuron Loss ========== #
            if len(hps.hn_indices) > 0:
                hn_loss = [self.holdout.compute_holdout(
                    area_name,
                    self.preds[area_name][s],
                    area.output_dist,
                    s)
                for s in sessions]
                
                # Handle ragged batches
                if hps.ragged:
                    for s in sessions:
                        trial_lens = self.current_info[s][hps.ragged_args['ragged_info_name']]
                        hn_loss[s] = self._mask_ragged_batches(hn_loss[s], trial_lens)
                
                hn_loss = [torch.sum(hnl, dim=(1, 2)) for hnl in hn_loss] # uses sum, not mean (except batch dim)
                hn_loss= [hnl.mean() for hnl in hn_loss]
                hn_loss = torch.mean(torch.stack(hn_loss))
            else:
                hn_loss = 0.0
                
            mr_hn_loss += hn_loss
            
            # ===== R-Square ===================== #
            r2_all = [area.output_dist.pseudo_r2(
                    self.raw_batch[s].encod_data[area_name][:,hps.ic_enc_seq_len:],
                    rates_split[s])
                for s in sessions
            ]
            r2 = np.mean(r2_all)
            
            # ===== L2 Loss ====================== #
            l2 = area.l2()
            mr_l2 += l2
            
            # ===== KL Loss ====================== #
            # Initial condition
            ic_mean, ic_std = torch.split(self.save_var[area_name].ic_params, area.hparams.ic_dim, dim=1)
            ic_kl = area.ic_prior(ic_mean, ic_std) * area.hparams.kl_ic_scale

            u_kl = ic_kl
            
            # Handle ragged batches by appending trial_lens
            if hps.ragged:
                trial_lens = []
                for s in sessions:
                    trial_lens += self.current_info[s][hps.ragged_args['ragged_info_name']]

            # Inferred inputs
            if area.hparams.use_con:
                co_mean, co_std = torch.split(self.save_var[area_name].co_params, area.hparams.co_dim, dim=2)
                # Handle ragged batches
                if not hps.ragged:
                    co_kl = area.co_prior(co_mean, co_std)
                else:
                    co_kl = area.co_prior.kl_divergence_by_component(co_mean, co_std, area.hparams.co_dim, tpe="all")[0] # list of one element, which has shape (batch, time)
                    co_kl = self._mask_ragged_batches(co_kl, trial_lens)
                    co_kl = co_kl.sum() / co_kl.shape[0]

                co_kl = co_kl * area.hparams.kl_co_scale
                u_kl = u_kl + co_kl
            else:
                co_kl = 0
            mr_kl_u += u_kl

            if hps.num_other_areas > 0:
                com_mean, com_std = torch.split(self.save_var[area_name].com_params, area.hparams.com_dim * (num_areas-1), dim=2)

                if hps.kl_com_scale_override == {}:
                    
                    # Handle ragged baches
                    if not hps.ragged:
                        com_kl = area.com_prior(com_mean, com_std)
                    else:
                        com_kl = area.com_prior.kl_divergence_by_component(
                            com_mean, com_std, 
                            area.hparams.com_dim * (num_areas-1), 
                            tpe="all"
                        )[0]  
                        com_kl = self._mask_ragged_batches(com_kl, trial_lens)
                        com_kl = com_kl.sum() / com_kl.shape[0]

                    com_kl = com_kl * area.hparams.kl_com_scale
                    mr_kl_m += com_kl

                else:
                    raise NotImplementedError()
                    com_kl = area.com_prior.kl_divergence_by_component(com_mean, com_std, 1, tpe="seq")

            else:
                com_kl = 0

            # Global area, only include if it is variational
            if self.global_area.variational:
                gv_mean, gv_std = torch.split(self.save_var[area_name].gv_params, area.hparams.gv_dim, dim=2)
                scale = torch.as_tensor(hps.kl_gv_scale, device=gv_mean.device, dtype=gv_mean.dtype)

                if not hps.ragged:
                    gv_kl = self.global_area.gv_prior(gv_mean, gv_std) * scale
                    gv_kl = torch.sum(gv_kl)
                else: 
                    raise NotImplementedError() # this implementation could be in conflict with list-like gv_kl
                    gv_kl = self.global_area.gv_prior.kl_divergence_by_component(gv_mean, gv_std, self.global_area.hparams.gv_dim, tpe="all")[0]
                    gv_kl = self._mask_ragged_batches(gv_kl, trial_lens)
                    gv_kl = (gv_kl.sum() / gv_kl.shape[0]) * scale

            else:
                gv_kl = 0
            mr_kl_g += gv_kl
                
            # ===== Final Loss =================== #
            sr_loss = recon\
                    + l2_ramp * l2\
                    + kl_ramp_u * u_kl\
                    + kl_ramp_m * com_kl\
                    + kl_ramp_g * gv_kl\
                    + hn_loss
            mr_loss += sr_loss
            mr_r2 += r2
            
            # Log area-speific information when on validation
            if step_type == "valid":
                area_metrics = {
                    f"{step_type}/{area_name}/recon": recon.detach(),
                    f"{step_type}/{area_name}/l2": l2.detach(),
                    f"{step_type}/{area_name}/kl/ic": ic_kl.detach(),
                    f"{step_type}/{area_name}/kl/co": det(co_kl),
                    f"{step_type}/{area_name}/kl/com": det(com_kl),
                    f"{step_type}/{area_name}/kl/gv": det(gv_kl),
                    f"{step_type}/{area_name}/r2": det(r2),
                    f"{step_type}/{area_name}/hn": det(hn_loss),
                }
                self.log_dict(
                    area_metrics,
                    on_step=False,
                    on_epoch=True,
                    batch_size=sum(batch_sizes),
                )
            
        # ----- Log scalar metrics ----------- #
        metrics = {
            f"{step_type}/loss": mr_loss.detach() / num_areas,
            f"{step_type}/recon": mr_recon.detach() / num_areas,
            f"{step_type}/l2": mr_l2.detach() / num_areas,
            f"{step_type}/kl/u": det(mr_kl_u) / num_areas,
            f"{step_type}/kl/m": det(mr_kl_m) / num_areas,
            f"{step_type}/kl/g": det(mr_kl_g) / num_areas,
            f"{step_type}/r2": det(mr_r2) / num_areas,
            f"{step_type}/hn": det(mr_hn_loss) / num_areas,
            
            f"{step_type}/l2/ramp": l2_ramp,
            f"{step_type}/kl/ramp/u": kl_ramp_u,
            f"{step_type}/kl/ramp/m": kl_ramp_m,
        }
        
        if step_type == "valid":
            self.fit_metric.update(mr_recon / num_areas, batch_size)
            metrics.update(
                {
                    "valid/recon_ema": self.fit_metric,
                    "hp_metric": mr_recon,
                    "cur_epoch": float(self.current_epoch),
                }
            )
            for area in self.areas.values():
                area.run_timed_func(self.current_epoch)
            
        if step_type != "predict":
            self.log_dict(
                metrics,
                on_step=False,
                on_epoch=True,
                batch_size=sum(batch_sizes),
            )
        
        # Allowing algorithm to not error out
        if torch.isnan(mr_loss): return None
        return mr_loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        """Validation step wrapper."""
        return self._shared_step(batch, batch_idx, "valid")

    def predict_step(self, batch, batch_idx, sample=False):
        """Prediction step wrapper."""
        return self._shared_step(batch, batch_idx, "predict")
    
    def configure_optimizers(self):
        """Configure AdamW optimizer and learning rate scheduler."""
        hps = self.hparams
        
        # Create an optimizer
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=hps.lr_init,
            betas=(hps.lr_adam_beta1, hps.lr_adam_beta2),
            eps=hps.lr_adam_epsilon,
            weight_decay=hps.weight_decay,
        )
        
        # Create a scheduler to reduce the learning rate over time
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer,
            mode="min",
            factor=hps.lr_decay,
            patience=hps.lr_patience,
            threshold=0.0,
            min_lr=hps.lr_stop,
            verbose=True,
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
            "monitor": "valid/recon_ema",
        }

    def _build_areas(self, areas_params):
        """Build all SRLFADS instances for each brain area."""
        # MR hyperparameters to copy into SR hyperparameters
        hps = self.hparams
        hps_to_copy = ["seq_len", "ic_enc_seq_len","num_other_areas", "hn_indices", 
                      "dropout_rate", "cell_clip", "l2_scale", "gv_dim"]
        mr_hps_dict = {key: self.hparams[key] for key in hps_to_copy}
        
        # Other area specific hyperparameters to copy into SR-LFADS hyperparameters
        other_area_hps = ['data_dim', 'num_neurons'] 
        other_area_hps_dict = {
            area_name: {k: area_kwargs[k] for k in other_area_hps}
            for area_name, area_kwargs in areas_params.items()
        }
        mr_hps_dict.update({"other_area_hps_dict": other_area_hps_dict})
        
        # Get total factor dimension for communication
        if hps.model_type == 'rate':
            total_ems_dim_dict = {area_name: sum(area_kwargs["num_neurons"].values()) for area_name, area_kwargs in areas_params.items()}
        elif hps.model_type == 'factor':
            total_ems_dim_dict = {area_name: area_kwargs["fac_dim"] for area_name, area_kwargs in areas_params.items()}
        elif hps.model_type == 'generator':
            total_ems_dim_dict = {area_name: area_kwargs["gen_dim"] for area_name, area_kwargs in areas_params.items()}
        else:
            raise ValueError()
            
        mr_hps_dict.update({"total_ems_dim_dict": total_ems_dim_dict,
                            "area_names": self.area_names})
        
        # Build all SR-LFADS instances
        self.areas = nn.ModuleDict()
        for area_name, area_kwargs in areas_params.items():
            area_kwargs.update(mr_hps_dict)
            self.areas[area_name] = SRLFADS(area_name, **area_kwargs)
            
    def _build_save_var(self, batch_sizes):
        """Allocate buffers for saving states, inputs, parameters, and outputs during forward pass."""
        self.save_var = {}
        self.outputs = {}
        self.preds = {}
        self.full_outputs = {}
        
        batch_size = sum(batch_sizes)
        target_len = self.hparams.seq_len - self.hparams.ic_enc_seq_len
        num_other_areas = len(self.area_names) - 1 # number of other areas
        
        for area_name, area in self.areas.items():
            ahps = self.areas[area_name].hparams
            self.save_var[area_name] = SaveVariables(
                # states has 1 extra time in the beginning
                states = torch.empty(batch_size, target_len+1, ahps.con_dim + ahps.gen_dim + ahps.fac_dim, device=self.device),
                inputs = torch.empty(batch_size, target_len, ahps.ci_dim + ahps.com_dim * num_other_areas + ahps.co_dim, device=self.device),
                ext_inputs = torch.empty(batch_size, target_len, ahps.ext_input_dim, device=self.device),
                ic_params = torch.empty(batch_size, 2 * ahps.ic_dim, device=self.device),
                co_params = torch.empty(batch_size, target_len, 2 * ahps.co_dim, device=self.device),
                com_params = torch.empty(batch_size, target_len, 2 * ahps.com_dim * num_other_areas, device=self.device),  
                gv_params = torch.empty(batch_size, target_len, 2 * ahps.gv_dim, device=self.device),
            )
            
            self.outputs[area_name] = []
            for i_sess in range(len(ahps.num_neurons)):
                self.outputs[area_name].append(
                torch.empty(batch_sizes[i_sess], target_len, ahps.num_neurons[i_sess] * area.output_dist.n_params, device=self.device)
                )
                
            if len(self.hparams.hn_indices) > 0:
                self.preds[area_name] = []
                for i_sess in range(len(ahps.num_neurons)):
                    self.preds[area_name].append(
                    torch.empty(batch_sizes[i_sess], target_len, area.n_heldout[i_sess] * area.output_dist.n_params, device=self.device)
                    )
                    
            # full_outputs holds every session's readout applied to the *whole*
            # concatenated batch, so it costs
            #     batch_size * target_len * sum_over_sessions(num_neurons) * 4 B
            # which is quadratic in the number of sessions and is the largest
            # single buffer here (e.g. 5.6 GB for proj16 apn_ca1_mrn_top25 at
            # batch_size 16). Nothing in the training or validation path reads
            # it -- only cross-session analyses --
            # so it is only allocated when save_full_output is set. When it is
            # not set, self.full_outputs stays empty and indexing it raises
            # KeyError, which is the intended signal to turn the flag on.
            
            if self.save_full_output:
                self.full_outputs[area_name] = {
                    s: torch.empty(batch_size, target_len, ahps.num_neurons[s] * area.output_dist.n_params)
                    for s in range(len(batch_sizes))
                }
                    
    def _build_processors(self, do_compile=True):
        """Build and optionally compile the parallel processors for communication, decoder, and readout."""

        cprocessor = CommunicatorProcessor(self.areas)
        self.cprocessor = torch.compile(
            cprocessor,
            mode="default",  
            fullgraph=False,
            backend="eager" if not do_compile else "inductor",
        )
        dprocessor = DecoderProcessor(self.areas)
        self.dprocessor = torch.compile(
            dprocessor,
            mode="default",
            fullgraph=False,
            backend="eager" if not do_compile else "inductor",
        )
        rprocessor = ReadoutProcessor(self.areas)
        self.rprocessor = torch.compile(
            rprocessor,
            mode="default",
            fullgraph=False,
            backend="eager" if not do_compile else "inductor",
        )
        
    def _build_emission_states(self, rates_dict, area, batch_sizes, sessions):
        """Build emission states for communication based on multi_session_comm_type."""
        hps = self.hparams
        n_params = area.output_dist.n_params
        num_neurons = area.hparams.num_neurons
        batch_sizes_cumsum = np.cumsum([0] + list(batch_sizes))
        
        if hps.model_type in ['factor', 'generator']:
            return rates_dict

        # Readout modules of session s only handle trials corresponding to session s 
        if hps.multi_session_comm_type == 'zero_pad':
            rates_list = []
            for s in range(len(batch_sizes)):
                start = batch_sizes_cumsum[s]
                end = batch_sizes_cumsum[s+1]
                rates_list.append(
                    rates_dict[s][start:end]
                )
            return pad_by_index(rates_list, num_neurons, n_params)

        # Readout modules of session s predicts all trials, regardless of session
        elif 'no_pad' in hps.multi_session_comm_type:
            total_neurons = sum(num_neurons)

            # Split rates into means only for each session
            means_per_session = []
            for s_idx, rates in rates_dict.items():
                # For each session, extract the means (first num_neurons[s_idx] values)
                n_neurons_sess = num_neurons[s_idx]
                means = rates[..., :n_neurons_sess]
                
                # Detach trials that don't belong to this session
                if hps.multi_session_comm_type == 'no_pad_detach':
                    start = batch_sizes_cumsum[s_idx]
                    end = batch_sizes_cumsum[s_idx + 1]
                    mask = torch.zeros(means.shape[0], dtype=torch.bool, device=means.device)
                    mask[start:end] = True
                    mask = mask[:, None]
                    means = torch.where(mask, means, means.detach())
                means_per_session.append(means)
                
            return torch.cat(means_per_session, dim=1)

        else:
            raise ValueError(f"Unknown multi_session_comm_type: {hps.multi_session_comm_type}")
            
    def _mask_functions(self, data, *args, funcs=[]):
        """Apply a sequence of masking functions to data."""
        for f in funcs:
            data = f(data, *args)
        return data
            
    def _mask_ragged_batches(self, tensor, trial_lens):
        """Apply time-based masking for variable-length trials."""
        batch_size, time_size = tensor.shape[:2]
        trial_lens = torch.tensor(trial_lens, device=tensor.device, dtype=torch.long)
        time_indices = torch.arange(time_size, device=tensor.device)
        mask = time_indices.unsqueeze(0) < trial_lens.unsqueeze(1)
        if mask.ndim < tensor.ndim:
            mask = mask.unsqueeze(-1)
        mask = mask.expand_as(tensor)
        return tensor * mask

    def _compute_ramp(self, start, increase, init=0.0):
        """Compute the current value of a linearly ramping coefficient based on epoch."""
        return self.compute_ramp_inner(self.current_epoch, start, increase, init=init)

    @staticmethod
    def compute_ramp_inner(epoch, start, increase, init=0.0):
        """Compute ramping schedule: ramps from init to 1.0 over specified epochs."""
        # Compute base ramp from 0 → 1
        ramp = (epoch + 1 - start) / (increase + 1)
        ramp = torch.clamp(torch.tensor(ramp), 0.0, 1.0)

        # Scale ramp so it starts at `init`
        return init + (1.0 - init) * ramp

class SRLFADS(nn.Module):
    """Single-region Latent Factor Analysis via Dynamical Systems.

    A single-region LFADS module that handles encoding, decoding, and readout
    for one brain area within the MR-LFADS framework.
    """
    def __init__(
        self,
        area_name: str,
        ic_prior: nn.Module,
        co_prior: nn.Module,
        com_prior: nn.Module,
        readin: nn.ModuleList,
        readout: nn.ModuleList,
        output_dist: nn.ModuleList,
        **kwargs,
    ):
        """Initialize a single-region LFADS module.

        Args:
            area_name: Name or identifier of the brain area.
            ic_prior: Prior module for the initial condition latent variables.
            co_prior: Prior module for inferred inputs.
            com_prior: Prior module for communication messages.
            readin: One read-in layer per session (nn.ModuleList), mapping that
                session's neurons to `data_dim`.
            readout: One read-out layer per session (nn.ModuleList), mapping
                factors to that session's output parameters
                (`num_neurons[s] * output_dist.n_params`).
            output_dist: Output distribution object (`torch_utils.Poisson` or
                `torch_utils.Gaussian`) over neuronal activity.

        Keyword Args:
            num_neurons (dict): Session key -> number of neurons in this area for
                that session (converted to a list in session order).
            data_dim (int): Dimensionality of the read-in embedding.
            ext_input_dim (int): Dimensionality of external inputs.
            co_dim (int): Dimensionality of inferred inputs.
            ic_dim (int): Dimensionality of the initial condition latent state.
            fac_dim (int): Dimensionality of latent factors.
            com_dim (int): Dimensionality of each incoming communication channel
                (one channel per other area).

            ic_enc_dim (int): Hidden size of the bidirectional GRU used for
                encoding the initial condition.
            ci_enc_dim (int): Hidden size of the GRU that encodes controller
                inputs (split in half per direction when `ci_enc_type` is
                'bidirectional').
            ci_enc_type (str): 'unidirectional' (default, causal) or 'bidirectional'.
            ci_lag (int): Time steps by which controller inputs are delayed.
            con_dim (int): Hidden size of the controller network.
            gen_dim (int): Hidden size of the generator network.

            seq_len (int): Length of the input data sequences (trial duration).
            ic_enc_seq_len (int): Number of leading time steps used only to infer
                the initial condition; outputs cover the remaining
                `seq_len - ic_enc_seq_len` steps. If 0, the whole trial is used
                (acausal initial-condition inference).

            kl_ic_scale (float): KL divergence weight for initial condition
                latents.
            kl_co_scale (float): KL divergence weight for inferred inputs.
            kl_com_scale (float): KL divergence weight for communication messages.
            l2_scale (float): L2 weight on recurrent GRU kernels.
        """
        super().__init__()
        
        hparam_keys = [
            # Basic parameters
            "total_fac_dim", "data_dim", "seq_len", "ic_enc_seq_len", "ext_input_dim", 
            "ic_enc_dim", "ci_enc_dim", "ci_lag", "con_dim", "gen_dim", "fac_dim",
            "ic_dim", "co_dim", "com_dim", "gv_dim", 
            "dropout_rate", "cell_clip", "num_neurons", "other_area_hps_dict",
            "ic_post_var_min", "co_post_var_min", "com_post_var_min", 
            "kl_ic_scale", "kl_co_scale", "kl_com_scale", "l2_scale", 
            
            # Additional modulations
            "ci_enc_type", "ci_dim", "ci_linear_type",
            "use_fac_feedback", 
        ]
        
        # Defaults
        hparam_dict = {key: None for key in hparam_keys}
        hparam_dict["ci_enc_type"] = "unidirectional"
        hparam_dict["use_fac_feedback"] = True
        hparam_dict["detach_factor"] = False
        hparam_dict["communicator_type"] = "linear"
        hparam_dict["ci_linear_type"] = "identity"
        
        # Update defaults
        hparam_dict.update(kwargs)
        hparam_dict["num_neurons"] = list(hparam_dict["num_neurons"].values())
        hps = self.hparams = HParams(hparam_dict)
        self.hparams.add("co_prior", co_prior)
        self.name = area_name
        assert len(readin) == len(readout)
        if not hps.ci_dim: hps.ci_dim = hps.ci_enc_dim

        # Set up model components
        hps.use_con = all([self.hparams.ci_enc_dim > 0, self.hparams.con_dim > 0, self.hparams.co_dim > 0])
        self.readin = readin
        if hps.ci_enc_type == "unidirectional":
            self.encoder = SREncoder(self.hparams, ic_prior)
        elif hps.ci_enc_type == "bidirectional":
            assert hps.ci_enc_dim % 2 == 0 # ensure divisible by 2
            self.encoder = BiEncoder(self.hparams, ic_prior)
        elif hps.ci_enc_type == None:
            self.encoder = None
        else:
            raise ValueError()
        self.decoder = SRDecoder(self.hparams)
        self.readout = readout
        self.output_dist = output_dist
        self.ic_prior = ic_prior
        self.co_prior = co_prior
        self.com_prior = com_prior
        
        if hps.communicator_type == "linear": com_class = Communicator
        else: raise NotImplementedError()
        
        if self.hparams.num_other_areas != 0:
            self.communicator = com_class(hps, com_prior, area_name)
        else:
            self.communicator = None
            
        if len(hps.hn_indices) > 0:
            self.predictor = nn.ModuleList()
            self.n_heldout = []
            for s in range(len(readin)):
                n_heldout = len(hps.hn_indices[self.name][s])
                self.predictor.append( MLPBase([[hps.fac_dim, n_heldout * self.output_dist.n_params, None]]) )
                self.n_heldout.append(n_heldout)
                
        self.registered_funcs = {}

    def forward(self):
        """Not implemented for SRLFADS (components called directly by MRLFADS)."""
        raise NotImplementedError

    def l2(self):
        """Compute the L2 penalty on recurrent GRU kernels, normalized by their size.

        Covers the generator, the controller, and the IC and CI encoder GRUs (as in
        the paper, only recurrent weights are penalized). The communicator's `l2()`
        currently returns 0, so communication weights are not penalized.
        """
        hps = self.hparams
        
        recurrent_kernels_and_weights = [
            (self.decoder.gen_cell.weight_hh, hps.l2_scale),
        ]
        
        if self.encoder:
            recurrent_kernels_and_weights.extend([
                (self.encoder.ic_enc.fwd_gru.cell.weight_hh, hps.l2_scale),
                (self.encoder.ic_enc.bwd_gru.cell.weight_hh, hps.l2_scale),
            ])

        if hps.co_dim > 0:
            recurrent_kernels_and_weights.extend([
                (self.decoder.con_cell.weight_hh, hps.l2_scale),
            ])
            
        if hps.co_dim > 0 and self.encoder:
            if hps.ci_enc_type == "unidirectional":
                recurrent_kernels_and_weights.extend(
                    [
                        (self.encoder.ci_enc.cell.weight_hh, hps.l2_scale),
                    ]
                )
            else:
                recurrent_kernels_and_weights.extend(
                    [
                        (self.encoder.ci_enc.fwd_gru.cell.weight_hh, hps.l2_scale),
                        (self.encoder.ci_enc.bwd_gru.cell.weight_hh, hps.l2_scale),
                    ]
                )

        recurrent_penalty = 0.0
        recurrent_size = 0
        for kernel, weight in recurrent_kernels_and_weights:
            if weight > 0:
                recurrent_penalty += weight * 0.5 * torch.norm(kernel, 2) ** 2
                recurrent_size += kernel.numel()
        recurrent_penalty /= recurrent_size + 1e-8

        com_penalty = self.communicator.l2() if self.hparams.num_other_areas > 0 else 0.0

        return recurrent_penalty + com_penalty

    def run_timed_func(self, current_epoch):
        """Execute registered functions that are triggered at specific epochs."""
        for name, (trigger, kwargs) in self.registered_funcs.items():
            if current_epoch != trigger: continue # only trigger once
            func = getattr(self, name)
            func(**kwargs)

    def toggle(self, components, requires_grad: bool, verbose: bool = False):
        """Enable or disable gradient computation for specified model components."""
        for comp in components:
            module = getattr(self, comp, None)
            if module is None:
                raise ValueError(f"Component '{comp}' not found in {self.__class__.__name__}")

            for name, p in module.named_parameters():
                p.requires_grad_(requires_grad)

                if verbose:
                    print(f"[toggle] {comp}.{name} requires_grad -> {requires_grad}")