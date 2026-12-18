#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 18 11:34:35 2025

@author: sshenoy

This is the class that can be used to run the procedures list in WFC3 ISR 
2021-10 to generate a WFC3 IR D-Flat.
"""

import os
import sys
import yaml
import shutil
import logging
import warnings
import subprocess
import multiprocessing
from importlib import resources

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from scipy import stats
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.time import Time

from wfc3tools import calwf3, wf3ir
from astroquery.mast import Observations

from pywfc3 import utils 

class MakeDFlat(object):
    """Class to generate WFC3 IR D-flat"""

    TVB_FILTERS = ('F105W', 'F110W')

    wfc3_dum_files = {'F098M': {'pflat': '4ac1921ji_1s_pfl.fits', 
                                'dflat': '4ac1829li_1s_dfl.fits'}, 
                      'F105W': {'pflat': '4ac19225i_1s_pfl.fits', 
                                'dflat': '4ac1816oi_1s_dfl.fits'}, 
                      'F110W': {'pflat': '4ac1921ri_1s_pfl.fits', 
                                'dflat': '4ac18192i_1s_dfl.fits'}, 
                      'F125W': {'pflat': '4ac1921ii_1s_pfl.fits', 
                                'dflat': '4ac1825si_1s_dfl.fits'}, 
                      'F140W': {'pflat': '4ac19224i_1s_pfl.fits', 
                                'dflat': '4ac18187i_1s_dfl.fits'}, 
                      'F160W': {'pflat': '4ac1921li_1s_pfl.fits', 
                                'dflat': '4ac18231i_1s_dfl.fits'}
                      }
    
    def __init__(self, cl_args=None):
        
        if cl_args is not None:
            self.params = self.get_pipeline_params(cl_args)
            
        self.df = None
        
        self._setup_main_logger()
        
        # Set class-level attributes for multiprocessing safety
        self.__class__.params = self.params
        self.__class__.logger = self.logger
        
        
    
    def get_pipeline_params(self, cl_args):
        
        params = {}
        
        # 1. Start with Default JSON
        try:
            default_param_dir = resources.files('pywfc3.parameters')
            default_param_file = default_param_dir.joinpath('dflat.yaml')
            with resources.as_file(default_param_file) as p_file:
                try:
                    with open(p_file, 'r', encoding='utf-8') as f:
                        params.update(yaml.safe_load(f))
                except yaml.YAMLError as exc:
                    warn_msg = f"ERROR reading default YAML file.\n{exc}"
                    if getattr(self, 'logger', None):
                        self.logger.info(warn_msg)
                    warnings.warn(warn_msg)
        except ModuleNotFoundError:
            warn_msg = (
                "WARNING: Could not find pywfc3.parameters module. "
                "Default parameters not loaded."
            )
            if getattr(self, 'logger', None):
                self.logger.info(warn_msg)
            warnings.warn(warn_msg)
            
        
        
        # 2. Layer User-Provided JSON (Medium Priority)
        if cl_args.yamlfile is not None:
            usr_cfg_file = Path(cl_args.yamlfile).resolve()
            if usr_cfg_file.is_file():
                try:
                    with open(usr_cfg_file, 'r', encoding='utf-8') as f:
                        # params.update(json.load(f))
                        params.update(yaml.safe_load(f))
                # except json.JSONDecodeError as e:
                except yaml.YAMLError as exc:
                    warn_msg = (
                        f"ERROR reading user parameter file "
                        f"{usr_cfg_file.name}: \n{exc}"
                    )
                    if getattr(self, 'logger', None):
                        self.logger.info(warn_msg)
                    warnings.warn(warn_msg)
                    
        
        # 3. Layer CLI Overrides (Highest Priority)
        # Only update keys if the user actually passed them via command line
        for key, value in vars(cl_args).items():
            if value is not None:
                cl_overrides = {key: value}
                params.setdefault('files', {}).update(cl_overrides)
        
        # 4. Expand tilde and environment variables for all paths
        if 'paths' in params:
            for key, val in params['paths'].items():
                if val and isinstance(val, str):
                    params['paths'][key] = os.path.expandvars(os.path.expanduser(val))
        
        return params
    
    
    def _setup_main_logger(self):
        """Sets up the unique session master log and console output."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if not hasattr(self, "params"):
            self.params = {}
            log_directory = Path('./logs')
            log_directory.mkdir(parents=True, exist_ok=True)
            self.params['paths']['logdir'] = log_directory
            
        #Check if log directory exists, if not create it.
        log_directory = Path(self.params['paths']['logdir']).resolve()
        if not log_directory.is_dir():
            log_directory.mkdir(parents=True, exist_ok=True)
        
        self.main_log_path =  log_directory / f"dflat_{timestamp}.log"
        
        self.logger = logging.getLogger("DFlat_Pipe")
        self.logger.setLevel(logging.INFO)
        
        # Clear old handlers (crucial for Jupyter)
        if self.logger.handlers:
            self.logger.handlers.clear()
        
        fmt = logging.Formatter('%(name)s %(asctime)s: %(message)s', 
                                datefmt='%H:%M:%S')
        
        # Handler 1: Master File
        fh = logging.FileHandler(self.main_log_path)
        self.logger.addHandler(fh)
        
        # Handler 2: Console (Screen)
        ch = logging.StreamHandler()
        self.logger.addHandler(ch)
        
        # Print start pipeline message.
        self.logger.info("\n \t Starting DFlat pipeline.\n")
        
        # Now set the correct format.
        fh.setFormatter(fmt)
        ch.setFormatter(fmt)
            
        
    @classmethod
    def _init_worker(cls, params):
        """Initializes class attributes in the pool worker processes."""
        cls.params = params
        cls.logger = logging.getLogger("DFlat_Pipe")
        cls.logger.setLevel(logging.INFO)
        if not cls.logger.handlers:
            ch = logging.StreamHandler()
            ch.setFormatter(logging.Formatter('%(name)s %(asctime)s: %(message)s', datefmt='%H:%M:%S'))
            cls.logger.addHandler(ch)
    
    
    
    def setup_directories(self):
        """
        Check if the input and data directories exist and create the output
        directory if it does not exist.

        Parameters
        ----------
        params : dict
            Dictionary of parameters.

        Returns
        -------
        None.

        """
        
        if hasattr(self, 'params'):
            # Check for input directory
            inpath = utils.check_directory(self.params['paths']['input'])
            self.params['paths']['input'] = str(inpath)
            self.logger.info(f"Found Input Directory: \n    {inpath}\n")
            
            # Check for data directory
            datadir = utils.check_directory(self.params['paths']['data'], 
                                            data_dir=True)
            self.params['paths']['data'] = str(datadir)
            self.logger.info(f"Found Data Directory: \n    {datadir}\n")
            
            # Set output directory
            if self.params['processing']['save']:
                # Set output directory
                outpath = utils.get_output_directory(name=self.
                                                     params['paths']['output'])
                self.logger.info("Setting Output Directory: "
                                 f"\n    {outpath}\n") 
                self.params['paths']['output'] = outpath
                
                # Define and create calwf3 calibration subdirectory early
                calwf3_dir = Path(outpath) / 'calwf3_pipe'
                calwf3_path = utils.get_output_directory(name=calwf3_dir)
                self.logger.info("Setting calwf3 Directory: "
                                 f"\n    {calwf3_path}\n")
                self.params['paths']['calwf3_dir'] = calwf3_path
                
                # Set CSV directory
                csvdir = Path(self.params['paths']['output']) / 'csv_files'
                csvpath = utils.get_output_directory(name=csvdir)
                self.logger.info("Setting CSV Directory: "
                                 f"\n    {csvpath}\n")
                self.params['paths']['csvdir'] = csvpath
            
            
            
    def read_manifest(self, manifest):
        """ Read the input manifest and generate a list of files
        to process."""
        
        self.logger.info("Reading input manifest: ")
        try:
            input_manifest = Path(manifest).resolve(strict=True)
            
            with input_manifest.open() as f:
                flist = [line.strip() for line in f if not line.lstrip().startswith("#")]
            
            if len(flist) == 0:
                sys.exit(f"    Input manifest, {manifest}, is empty.")
            else:
                flist.sort()
                filelist = flist
            
            self.params['files']['manifest'] = str(input_manifest)
        except FileNotFoundError:
            sys.exit(f"    Input manifest, {manifest}, does not exist.")
            
        self.params['files']['input'] = filelist
        
        self.logger.info(f"    Found {len(filelist)} files.\n")
        
        return filelist
    
    
    
    def make_dataframe(self, filelist):
        """Read the filelist and genarate a data frame with the 
        filenames and all the relevent metadata."""
        
        meta_data = {'FILEPATH': [],
                     'FILENAME': [],
                     'INSTRUME': [],
                     'OBSTYPE': [],
                     'FILTER': [],
                     'DETECTOR': [],
                     'SAMP_SEQ': [],
                     'NSAMP': [],
                     'DATE-OBS': [],
                     'EXPSTART': []
                     }
        
        self.logger.info("Generating Pandas DataFrame ...")
        self.logger.info(f"Number of files to process: {len(filelist)}")
        self.logger.info("This may take a while if you are on VPN!")
        
        for file in filelist:
            try:
                hdr = fits.getheader(file)
                meta_data['FILEPATH'].append(Path(file).resolve(strict=True))
                for key in meta_data.keys():
                    if not key == 'FILEPATH':
                        meta_data[key].append(hdr[key])    
                
            except (OSError, FileNotFoundError) as error:
                self.logger.info("WARNING: File maybe missing or corrupted.")
                self.logger.info(f"WARNING: {error}\n")
        
        input_df = pd.DataFrame(meta_data)
        
        self.df = input_df
        
        return self.df
        
    
    
    def is_wfc3_band(self, band, mode='IR'):
        
        if band is None:
            self.logger.info("Filter is set to None. Returning False.\n")
            return False
        else:
            u_band = band.upper()
            
        if mode is None:
            self.logger.info("None is not a valid WFC3 detector. Returning False.\n")
            return False
        else:
            u_mode = mode.upper()
        
        self.band = u_band
        self.mode = u_mode
        
        valid_modes = ['IR', 'UVIS']
        
        if u_mode not in valid_modes:
            self.logger.info(f"The requested detector {u_mode} is not a "
                             "valid WFC3 detector. Returing False.\n")
            return False
        
        if u_mode == 'IR':
            valid_filters = ['F105W', 'F110W', 'F125W', 'F140W', 'F160W', 
                             'F098M', 'F127M', 'F139M', 'F153M', 
                             'F126N', 'F128N', 'F130N', 'F132N', 'F164N', 
                             'F167N']
            if u_band in valid_filters:
                yes_no = True
            else:
                yes_no = False
        elif u_mode == 'UVIS':
            valid_filters = ['Add uvis filters here.']
            if u_band in valid_filters:
                yes_no = True
            else:
                yes_no = False
            
        return yes_no
    
    
    
    def validate_df(self, input_df, band=None):
        
        if band is None:
            msg = "FILTER/band is undefined. Will look in the data "
            msg = msg + "header for FILTER value.\n"
            self.logger.info(msg)
            if not 'FILTER' in input_df.columns:
                sys.exit("FILTER column is not found in the input " +
                      " dataframe. Exiting ......\n")
            else:
                barr = np.unique(input_df['FILTER'])
                self.logger.info(f"Found {barr} filter/s in the input data.\n")
                if len(barr) > 1:
                    self.logger.info("Multiple filter values found in the "
                                     f"input data. Processing only {barr[0]} "
                                     "filter.\n")
            
            band = barr[0]
        
        if self.is_wfc3_band(band):
            self.band = band
            self.params.setdefault('instrument', {})['filter'] = self.band
        else:
            err_msg = f"Filter, {band}, is not a part of WFC3 IR " + \
                        "filter suite.\n"
            sys.exit(err_msg)
        
        orig_len = input_df.shape[0]
        
        tmp_df = input_df.copy()
        
        tmp_df = tmp_df.drop(tmp_df[tmp_df['INSTRUME']!='WFC3'].index)
        tmp_df = tmp_df.drop(tmp_df[tmp_df['OBSTYPE']!='IMAGING'].index)
        tmp_df = tmp_df.drop(tmp_df[tmp_df['DETECTOR']!='IR'].index)
        tmp_df = tmp_df.drop(tmp_df[tmp_df['FILTER']!=band].index)
        
        new_len = tmp_df.shape[0]
        
        if orig_len != new_len and orig_len > new_len:
            self.logger.info(f"{orig_len - new_len} invlid datafiles were "
                             "excluded from procesing.\n")
        elif new_len > orig_len:
            self.logger.info(f"Original number of files: {orig_len}")
            self.logger.info(f"After validate number of files: {new_len}")
            sys.exit("Something is wrong here. Validation added " +
                     "additional data.\n")
            
        self.df = tmp_df.copy()
        
        return self.df
        
    
    
    @staticmethod
    def _stats_meta():
        stats_hdr = {'FILENAME': None, 'TotPix': None, 'NegCnt': None, 
                     'Min': None, 'Max': None, 'Mean': None, 'MeanUnc': None, 
                     'Var': None, 'Skew': None, 'Kurt': None, 'Mode': None, 
                     'OutlierSigma': None, 'SCS_Mean': None, 
                     'SCS_Median': None, 'SCS_Std': None, 'BiasSigma': None, 
                     'SourceSigma': None, 'BiasThres': None, 
                     'SourceThres':None, 'NanCount': None, 'GoodCount':None, 
                     '%Good': None}
        
        return stats_hdr
    
        
    
    def mask_single_file(self, args):
        
        filename, ext_id, thresholds = args
        
        file_stats = self._stats_meta()
        
        file_stats['FILENAME'] = Path(filename).name
        
        if (thresholds is None) or (len(thresholds) < 3):
            outlier_sigma, \
            bias_sigam, \
            source_sigma = self.params['processing']['thresholds']
        else:
            outlier_sigma, bias_sigam, source_sigma = thresholds
    
        file_stats['OutlierSigma'] = outlier_sigma
        file_stats['BiasSigma'] = bias_sigam
        file_stats['SourceSigma'] = source_sigma 
    
        hdul = fits.open(filename)
        
        # Compute descriptive statistics on the SCI extension
        data_stats = stats.describe(hdul['SCI', 1].data, axis=None)
        sem = stats.sem(hdul['SCI', 1].data, axis=None)
        mode = stats.mode(hdul['SCI', 1].data, axis=None).mode
        men, med, std = sigma_clipped_stats(hdul['SCI', 1].data,
                                            sigma=outlier_sigma)
        
        bias_thre = med - bias_sigam * std
        source_thre = med + source_sigma * std
        
        # Generate boolean masks for outlier pixels
        bias_mask = (hdul['SCI', 1].data < bias_thre)
        source_mask = (hdul['SCI', 1].data > source_thre)
        
        # Apply NaN masking to SCI and ERR extensions
        hdul['SCI', 1].data[bias_mask] = np.nan
        hdul['SCI', 1].data[source_mask] = np.nan
        
        hdul['ERR', 1].data[bias_mask] = np.nan
        hdul['ERR', 1].data[source_mask] = np.nan
        
        # Reset and update the DQ extension with outlier flags
        hdul['DQ', 1].data[:, :] = 0
        
        hdul['DQ', 1].data[bias_mask] = 1
        hdul['DQ', 1].data[source_mask] = 1
        
        nan_cnt = np.count_nonzero(np.isnan(hdul['SCI', 1].data))
        good_cnt = np.count_nonzero(~np.isnan(hdul['SCI', 1].data))
    
        per_good = 100 * good_cnt / data_stats.nobs
        
        file_stats['TotPix'] = data_stats.nobs
        file_stats['NegCnt'] = (hdul['SCI', 1].data < 0).sum()
        file_stats['Min'] = data_stats.minmax[0]
        file_stats['Max'] = data_stats.minmax[1]
        file_stats['Mean'] = data_stats.mean
        file_stats['Var'] = data_stats.variance
        file_stats['Skew'] = data_stats.skewness
        file_stats['Kurt'] = data_stats.kurtosis
        
        file_stats['MeanUnc'] = sem
        
        file_stats['Mode'] = mode
    
        file_stats['SCS_Mean'] = men
        file_stats['SCS_Median'] = med
        file_stats['SCS_Std'] = std
        
        file_stats['BiasThres'] = bias_thre
        file_stats['SourceThres'] = source_thre
        
        file_stats['NanCount'] = nan_cnt
        file_stats['GoodCount'] = good_cnt
        file_stats['%Good'] = per_good
        
        calwf3_dir = self.params['paths'].get('calwf3_dir')
        masked_path = Path(calwf3_dir) if calwf3_dir else Path(self.params['paths']['output'])
        masked_filename = Path(filename).name.replace('flt', 'msk')
        masked_fullpath = masked_path / masked_filename
        
        file_stats['Source Mask'] = str(masked_fullpath)
        
        if self.params['processing']['save']:
            hdul.writeto(masked_fullpath, overwrite=True)
        
        hdul.close()
        
        return file_stats
    
    
    
    def mask_outliers(self, clean_df, thresholds=None, ncores=1):
        
        self.logger.info("Masking outliers, bias and source pixels.")
        
        if (thresholds is None) or (len(thresholds)<3):
            thresholds = self.params['processing']['thresholds']
        
        if 'FILEPATH' in clean_df.columns:
            ext_id = 'sci'
            worker_args = [(file, ext_id, thresholds) \
                           for file in clean_df['FILEPATH']]
            
        with multiprocessing.Pool(processes=ncores) as pool:
            masked_data = pool.map(self.mask_single_file, worker_args)
        
        masked_df = pd.DataFrame(list(masked_data))
        
        merged_df = pd.merge(clean_df, masked_df, on='FILENAME', how='left')
        
        self._write_intermediate_csv(merged_df)
            
        self.df = merged_df
        
        return self.df

    def _write_intermediate_csv(self, df):
        """Helper method to save intermediate DataFrame columns to a single consolidated CSV file.

        Parameters
        ----------
        df : pd.DataFrame
            The DataFrame to save.
        """
        if self.params.get('processing', {}).get('save', True):
            csv_path = Path(self.params['paths']['csvdir']).resolve()
            filt = self.params['instrument']['filter']
            csv_filename = f"{filt}_intermediate_file_info.csv"
            full_path = csv_path / csv_filename
            try:
                df.to_csv(full_path, index=False)
                self.logger.info(f"Saved intermediate file info to CSV: {full_path}")
            except Exception as e:
                self.logger.error(f"Failed to save intermediate CSV file: {e}")
        
    def _set_crds_env(self):
        """Configures CRDS environment variables for STScI servers and local cache."""
        os.environ['CRDS_SERVER_URL'] = 'https://hst-crds.stsci.edu'
        os.environ['CRDS_SERVER'] = 'https://hst-crds.stsci.edu'
        os.environ['CRDS_PATH'] = os.path.expandvars('${HOME}/crds_cache')
        
    def update_crds_bestrefs(self, files):
        """Runs the CRDS bestrefs command to download and update best references for the FITS files."""
        # Ensure CRDS environment variables are configured
        self._set_crds_env()
        
        valid_files = [f for f in files if Path(f).is_file()]
        if not valid_files:
            return
            
        self.logger.info(f"Running CRDS bestrefs to download and update headers for {len(valid_files)} files...")
        
        # Chunk size of 200 files balances command line limits and CRDS initialization overhead
        chunk_size = 200
        for i in range(0, len(valid_files), chunk_size):
            chunk = valid_files[i:i + chunk_size]
            self.logger.info(f"Processing CRDS bestrefs chunk {i // chunk_size + 1} ({len(chunk)} files)...")
            
            try:
                cmd = ['crds', 'bestrefs', '--files'] + chunk + ['--sync-references=1', '--update-bestrefs']
                self.logger.info(f"Executing command: {' '.join(cmd)}")
                result = subprocess.run(cmd, capture_output=True, text=True, check=True)
                self.logger.info(f"Chunk {i // chunk_size + 1} processed successfully.")
                if result.stdout:
                    self.logger.info(f"CRDS stdout:\n{result.stdout}")
                if result.stderr:
                    self.logger.info(f"CRDS stderr:\n{result.stderr}")
            except Exception as e:
                self.logger.error(f"CRDS bestrefs failed on chunk {i // chunk_size + 1}: {e}")
                if hasattr(e, 'stderr') and e.stderr:
                    self.logger.error(f"CRDS error output:\n{e.stderr}")
    
    def get_raw_data(self, masked_df, max_retries=3):
        
        raw_df = masked_df.copy()
        
        # 1. Generate RAW with dummy strings (Assumes Source Mask is already str)
        raw_df['RAW with dummy'] = raw_df['Source Mask'].str.replace('msk', 
                                                                     'raw', 
                                                                     case=False)
        
        # 2. Get unique files to avoid redundant network/disk checks
        unique_raw_files = raw_df['RAW with dummy'].unique()
        
        # 3. Retry loop
        for attempt in range(1, max_retries + 1):
            # Identify what is currently missing on disk
            missing_files = [f for f in unique_raw_files \
                             if not Path(f).exists()]
            
            if not missing_files:
                self.logger.info("Verification Complete: "
                                      "All raw files are downloaded.")
                break
            
            self.logger.info(f"Attempt {attempt}/{max_retries}: "
                                  f"{len(missing_files)} files missing. "
                                  "Starting download...")
            
            for raw_path_str in missing_files:
                raw_path_obj = Path(raw_path_str)
                mast_url = f"mast:hst/product/{raw_path_obj.name}"
                
                try:
                    Observations.download_file(
                        mast_url, 
                        local_path=str(raw_path_obj), 
                        cache=True
                    )
                except Exception as e:
                    self.logger.error("Download failed for "
                                           f"{raw_path_obj.name}: {e}")
        
        # 4. Final check after all retries
        final_missing = [f for f in unique_raw_files if not Path(f).exists()]
        if final_missing:
            self.logger.warning("Final Count Mismatch: "
                                     f"{len(final_missing)} files still "
                                     f"missing after {max_retries} attempts.")
        
        # 5. Run CRDS bestrefs to update headers and download standard references
        self.update_crds_bestrefs(unique_raw_files)
        
        self.df = raw_df
        
        return self.df
                
        
        
    @classmethod
    def _is_tvb_enabled(cls, band):
        """Return True when processing.tvb_corr is enabled and band is F105W/F110W."""
        tvb_corr = bool(cls.params.get('processing', {}).get('tvb_corr', True))
        return tvb_corr and isinstance(band, str) and band.strip().upper() in cls.TVB_FILTERS

    @classmethod
    def update_dummy_in_raw(cls, raw_file):
        """Updates PFLTFILE, DFLTFILE, ASN_TAB, and CRCORR (for TVB filters) headers in raw files."""
        
        band = fits.getval(raw_file, 'FILTER', ext=0).strip().upper()
        
        pflat_name = cls.wfc3_dum_files[band]['pflat']
        dflat_name = cls.wfc3_dum_files[band]['dflat']
        
        pflat_value = "nref$"+pflat_name
        dflat_value = "nref$"+dflat_name
            
        fits.setval(raw_file, 'PFLTFILE', value=pflat_value, ext=0)
        fits.setval(raw_file, 'DFLTFILE', value=dflat_value, ext=0)
        fits.setval(raw_file, 'ASN_TAB', value='N/A', ext=0)

        # For F105W/F110W TVB flatten-ramp prep (when tvb_corr=True), omit CRCORR on the initial pass
        if cls._is_tvb_enabled(band):
            fits.setval(raw_file, 'CRCORR', value='OMIT', ext=0)
        
        return raw_file, pflat_name, dflat_name
    
    @classmethod
    def _ensure_dummy_flats(cls, pflat, dflat):
        """Ensure dummy P-flat and D-flat reference files exist in nref or CWD."""
        nref_dir = os.environ.get('nref')
        if nref_dir:
            pflat_path = Path(nref_dir) / pflat
            dflat_path = Path(nref_dir) / dflat
        else:
            pflat_path = Path(pflat)
            dflat_path = Path(dflat)
        
        ref_path = resources.files('pywfc3.data')
        
        if not pflat_path.is_file():
            pref_file = ref_path.joinpath(pflat)
            if pref_file.is_file():
                shutil.copy2(pref_file, pflat_path)
            else:
                cls.logger.info(f"Dummy reference flat {pflat} not found in {ref_path}")
        
        if not dflat_path.is_file():
            dref_file = ref_path.joinpath(dflat)
            if dref_file.is_file():
                shutil.copy2(dref_file, dflat_path)
            else:
                cls.logger.info(f"Dummy reference flat {dflat} not found in {ref_path}")

    @classmethod
    def _apply_tvb_correction(cls, ima_path, out_ima_path):
        """Apply the flatten-ramp TVB correction to an IMA file and set CRCORR=PERFORM."""
        # Statistics region excluding the 5-pixel reference border
        sly = slice(5, 1014)
        slx = slice(5, 1014)

        out_ima_path = Path(out_ima_path)
        out_ima_path.parent.mkdir(parents=True, exist_ok=True)

        with fits.open(ima_path) as ima:
            nsamp = ima[0].header['NSAMP']
            total_countrate = np.median(ima['SCI', 1].data[sly, slx])

            # Shift each sample (excluding the zeroth read at extver=NSAMP) to total_countrate
            for i in range(nsamp - 1):
                sci_data = ima['SCI', i + 1].data
                med = np.median(sci_data[sly, slx])
                delta = sci_data.dtype.type(total_countrate - med)
                sci_data += delta

            # Re-enable ramp fitting / cosmic-ray rejection for the second calwf3 run
            ima[0].header['CRCORR'] = 'PERFORM'
            ima[0].header.add_history('Applied TVB flatten-ramp correction in MakeDFlat.')
            ima.writeto(out_ima_path, overwrite=True)

        cls.logger.info(f"Saved TVB-corrected IMA file: {out_ima_path}")
        return out_ima_path

    @classmethod
    def _run_calwf3_file(cls, file_path, use_wf3ir=False):
        """Run calwf3 (on RAW) or wf3ir (on IMA) using a relative path (<95 chars)."""
        rel_path = os.path.relpath(file_path)
        if len(rel_path) >= 95:
            cls.logger.warning(
                f"Relative path passed to calwf3/wf3ir is {len(rel_path)} chars (>= 95): {rel_path}"
            )
        if use_wf3ir:
            wf3ir(rel_path, verbose=True, log_func=cls.logger.info)
        else:
            calwf3(rel_path, save_tmp=True, verbose=True, log_func=cls.logger.info)

    @classmethod
    def _run_tvb_calw3(cls, raw_path):
        """Execute two-pass calwf3 with TVB flatten-ramp correction for F105W/F110W."""
        calwf3_dir = raw_path.parent
        prefix = (
            raw_path.name[:-len('_raw.fits')]
            if raw_path.name.endswith('_raw.fits')
            else raw_path.stem.replace('_raw', '')
        )

        ima_path = calwf3_dir / f"{prefix}_ima.fits"
        flt_path = calwf3_dir / f"{prefix}_flt.fits"
        pretvb_ima_path = calwf3_dir / f"{prefix}_pretvb_ima.fits"
        pretvb_flt_path = calwf3_dir / f"{prefix}_pretvb_flt.fits"

        tvb_dir = calwf3_dir / 'tvb_corrected'
        tvb_dir.mkdir(parents=True, exist_ok=True)
        tvb_ima_path = tvb_dir / f"{prefix}_ima.fits"
        tvb_out_ima_path = tvb_dir / f"{prefix}_ima_ima.fits"
        tvb_out_flt_path = tvb_dir / f"{prefix}_ima_flt.fits"

        if flt_path.is_file() and tvb_out_flt_path.is_file():
            cls.logger.info(
                f"Found existing TVB-corrected {flt_path.name} and "
                f"{tvb_out_flt_path.name}. Skipping TVB calwf3 rerun."
            )
            final_ima = (
                str(tvb_out_ima_path) if tvb_out_ima_path.is_file()
                else (str(pretvb_ima_path) if pretvb_ima_path.is_file() else None)
            )
            return str(flt_path), final_ima

        # 1. Run initial calwf3 with CRCORR=OMIT and rename outputs to *_pretvb_*.fits
        if not pretvb_ima_path.is_file():
            if not ima_path.is_file():
                if flt_path.is_file():
                    flt_path.unlink()
                cls._run_calwf3_file(raw_path)
            if ima_path.is_file():
                shutil.move(str(ima_path), str(pretvb_ima_path))
                cls.logger.info(f"Renamed {ima_path.name} -> {pretvb_ima_path.name}")
            if flt_path.is_file():
                shutil.move(str(flt_path), str(pretvb_flt_path))
                cls.logger.info(f"Renamed {flt_path.name} -> {pretvb_flt_path.name}")

        if not pretvb_ima_path.is_file():
            raise FileNotFoundError(
                f"Expected pre-TVB IMA file not found after initial calwf3 run: {pretvb_ima_path}"
            )

        # 2. Apply flatten-ramp correction and save updated IMA in tvb_corrected/
        if not tvb_ima_path.is_file():
            cls._apply_tvb_correction(pretvb_ima_path, tvb_ima_path)

        # 3. Run wf3ir on the TVB-corrected IMA (produces *_ima_ima.fits and *_ima_flt.fits)
        if not tvb_out_flt_path.is_file():
            if tvb_out_ima_path.is_file():
                tvb_out_ima_path.unlink()
            cls._run_calwf3_file(tvb_ima_path, use_wf3ir=True)

        # 4. Copy final TVB-corrected *_ima_flt.fits back to calwf3_pipe/*_flt.fits
        if tvb_out_flt_path.is_file():
            shutil.copy2(tvb_out_flt_path, flt_path)
            cls.logger.info(f"Copied {tvb_out_flt_path} -> {flt_path}")

        final_flt = str(flt_path) if flt_path.is_file() else None
        final_ima = (
            str(tvb_out_ima_path) if tvb_out_ima_path.is_file()
            else (str(pretvb_ima_path) if pretvb_ima_path.is_file() else None)
        )
        return final_flt, final_ima

    @classmethod
    def _run_single_calw3(cls, args): 
        
        unflattened_flt = {'RAW with dummy': None, 'Unflattened FLT': None, 'Unflattened IMA': None}
        
        raw_file, pflat, dflat = cls.update_dummy_in_raw(args)
        cls._ensure_dummy_flats(pflat, dflat)

        raw_path = Path(raw_file)
        band = fits.getval(raw_file, 'FILTER', ext=0).strip().upper()
        
        try:
            if cls._is_tvb_enabled(band):
                final_flt, final_ima = cls._run_tvb_calw3(raw_path)
                unflattened_flt['RAW with dummy'] = raw_file
                unflattened_flt['Unflattened FLT'] = final_flt
                unflattened_flt['Unflattened IMA'] = final_ima
            else:
                flt_path = raw_file.replace('_raw', '_flt')
                ima_path = raw_file.replace('_raw', '_ima')
                
                if not Path(flt_path).is_file() and not Path(ima_path).is_file():
                    cls._run_calwf3_file(raw_file)
                else:
                    file_found_msg = f"""Found {Path(flt_path).name} or 
                        {Path(ima_path).name}. Check flat file keywords in the 
                        header to ensure dummy flat was used in the reduction."""
                    cls.logger.info(file_found_msg)
            
                unflattened_flt['RAW with dummy'] = raw_file
                unflattened_flt['Unflattened FLT'] = flt_path \
                    if Path(flt_path).is_file() else None
                unflattened_flt['Unflattened IMA'] = ima_path \
                    if Path(ima_path).is_file() else None
        except Exception as e:
            cls.logger.error(f"calwf3 execution failed for {raw_file}: {e}")
            
            unflattened_flt['RAW with dummy'] = raw_file
            unflattened_flt['Unflattened FLT'] = None
            unflattened_flt['Unflattened IMA'] = None
            
        return unflattened_flt
    
    
    
    def setup_calibration_env(self):
        """Sets up calibration environment variables (CRDS, iref, nref) and verifies that the reference directories exist."""
        # 1. CRDS environment setup
        self._set_crds_env()
        
        # 2. Process and set iref
        iref_path = self.params['paths']['iref']
        if iref_path:
            abs_path = str(Path(iref_path).resolve())
            if len(abs_path) < 95:
                iref_path = abs_path
            else:
                iref_path = os.path.relpath(iref_path)
            if not iref_path.endswith('/'):
                iref_path += '/'
        os.environ['iref'] = iref_path
        
        # 3. Process and set nref
        new_ref_path = utils.get_output_directory(self.params['paths']['nref'])
        if new_ref_path:
            abs_path = str(Path(new_ref_path).resolve())
            if len(abs_path) < 95:
                new_ref_path = abs_path
            else:
                new_ref_path = os.path.relpath(new_ref_path)
            if not new_ref_path.endswith('/'):
                new_ref_path += '/'
        os.environ['nref'] = new_ref_path

        # 4. Verify directory and reference file existence
        check_iref = Path(self.params['paths']['iref']).resolve()
        check_nref = Path(utils.get_output_directory(self.params['paths']['nref'])).resolve()
        
        self.logger.info("=== Calibration Reference Files Check ===")
        self.logger.info(f"iref path: {check_iref} (exists: {check_iref.is_dir()})")
        self.logger.info(f"nref path: {check_nref} (exists: {check_nref.is_dir()})")
        
        if not check_iref.is_dir():
            err_msg = f"CRITICAL ERROR: The iref directory '{check_iref}' does not exist!"
            self.logger.error(err_msg)
            print(err_msg, file=sys.stderr)
            raise FileNotFoundError(err_msg)
            
        if not check_nref.is_dir():
            err_msg = f"CRITICAL ERROR: The nref directory '{check_nref}' does not exist!"
            self.logger.error(err_msg)
            print(err_msg, file=sys.stderr)
            raise FileNotFoundError(err_msg)
        
        band = self.params['instrument']['filter']
        dummy_pflat = self.wfc3_dum_files[band]['pflat']
        dummy_dflat = self.wfc3_dum_files[band]['dflat']
        
        real_pflat = dummy_pflat.replace('_1s_pfl.fits', '_pfl.fits')
        real_dflat = dummy_dflat.replace('_1s_dfl.fits', '_dfl.fits')
        
        # Ensure dummy flats exist in nref before spawning worker processes
        self._ensure_dummy_flats(dummy_pflat, dummy_dflat)

        # Check dummy files in nref
        dp_path = check_nref / dummy_pflat
        dd_path = check_nref / dummy_dflat
        self.logger.info(f"Dummy P-flat: {dp_path} (exists: {dp_path.is_file()})")
        self.logger.info(f"Dummy D-flat: {dd_path} (exists: {dd_path.is_file()})")
        
        # Check real files in iref
        rp_path = check_iref / real_pflat
        rd_path = check_iref / real_dflat
        self.logger.info(f"Real P-flat: {rp_path} (exists: {rp_path.is_file()})")
        self.logger.info(f"Real D-flat: {rd_path} (exists: {rd_path.is_file()})")
        self.logger.info("=========================================")

        return check_iref, check_nref
    
    
    def run_calw3_pipe(self, input_df, outdir=None, ncores=1):
        
        if outdir is None:
            outpath = self.params['paths']['output']
        else:
            outpath = utils.get_output_directory(name=outdir)
            self.params['paths']['output'] = outpath
            
        # Define and create calwf3 calibration subdirectory
        calwf3_outdir = Path(outpath) / 'calwf3_pipe'
        calwf3_outdir.mkdir(parents=True, exist_ok=True)

        band = self.params.get('instrument', {}).get('filter') or getattr(self, 'band', '')
        if self._is_tvb_enabled(band):
            tvb_outdir = calwf3_outdir / 'tvb_corrected'
            tvb_outdir.mkdir(parents=True, exist_ok=True)
            self.logger.info(
                f"TVB correction enabled for filter {band.strip().upper()}. "
                f"Using subdirectory: {tvb_outdir}"
            )
        elif isinstance(band, str) and band.strip().upper() in self.TVB_FILTERS:
            self.logger.info(
                f"TVB correction disabled (tvb_corr=False) for filter {band.strip().upper()}. "
                "Using standard single-pass calwf3."
            )
            
        # 1. Get unique parent paths from the RAW with dummy column
        unique_parents = {Path(f).resolve().parent for f in input_df['RAW with dummy']}
        
        # 2. Safety check: Ensure there is only one parent path
        if len(unique_parents) > 1:
            self.logger.warning("Multiple source directories detected: "
                                f"{unique_parents}")
        
        # Get the existing parent (using the first one found)
        current_parent = next(iter(unique_parents))
        
        # 3. Verify that raw files are located under calwf3_outdir
        if current_parent != calwf3_outdir.resolve():
            self.logger.warning(
                f"Warning: RAW with dummy parent path {current_parent} "
                f"does not match expected calwf3_pipe subdirectory {calwf3_outdir.resolve()}. "
                "Reconstructing paths."
            )
            input_df['RAW with dummy'] = input_df['RAW with dummy'].apply(
                lambda x: str(calwf3_outdir / Path(x).name)
            )
        
        # 4. Get dummy flats (set up calibration environment and check path existence)
        self.setup_calibration_env()

        worker_args = [file for file in input_df['RAW with dummy']]
        
        with multiprocessing.Pool(processes=ncores, 
                                  initializer=self.__class__._init_worker, 
                                  initargs=(self.params,)
                                  ) as pool:
            unflt_data = pool.map(self._run_single_calw3, worker_args)
        
        unflt_df = pd.DataFrame(list(unflt_data))
        
        merged_df = pd.merge(input_df, unflt_df, on='RAW with dummy', how='left')
        
        self._write_intermediate_csv(merged_df)
        
        return merged_df
    
    
    
    def update_mask(self, unflattened_df, save=None):
        """Combine DQ extensions from Unflattened FLT and Source Mask into a
        single combined mask using bitwise OR.

        Parameters
        ----------
        unflattened_df : pd.DataFrame
            Output from run_calw3_pipe. Must contain 'Unflattened FLT' and
            'Source Mask' columns.
        save : bool, optional
            If True, save the combined mask as a copy of the unflattened FLT file
            with the DQ extension replaced. Defaults to
            self.params['processing']['save'].

        Returns
        -------
        tuple of (pd.DataFrame, dict)
            updated_df : DataFrame with 'Combined Mask' column added
                (paths to *_cmf.fits files if save=True, else None).
            mask_dict : Dictionary mapping filename IDs
                (e.g. 'idjb10xvq_flt.fits') to combined DQ arrays.
        """

        if save is None:
            save = self.params['processing']['save']

        # Get maskbits from parameters and calculate bitmask
        maskbits = self.params.get('processing', {}).get('maskbits', None)
        bitmask = None
        if maskbits is not None:
            if isinstance(maskbits, (int, float)):
                bitmask = int(maskbits)
            elif isinstance(maskbits, list):
                bitmask = 0
                for bit in maskbits:
                    bitmask |= int(bit)
            elif isinstance(maskbits, str):
                if ',' in maskbits:
                    bitmask = 0
                    for bit in maskbits.split(','):
                        bitmask |= int(bit.strip())
                else:
                    bitmask = int(maskbits)

        if bitmask is not None:
            self.logger.info(f"Filtering DQ array using maskbits (bitmask sum: {bitmask})")

        mask_dict = {}
        cmf_paths = []

        for idx, row in unflattened_df.iterrows():
            flt_file = row.get('Unflattened FLT')
            msk_file = row.get('Source Mask')

            # Skip rows where calwf3 failed (Unflattened FLT is None)
            if flt_file is None or pd.isna(flt_file):
                self.logger.warning(
                    f"Skipping row {idx}: Unflattened FLT is None "
                    f"(Source Mask: {msk_file}). calwf3 may have failed."
                )
                cmf_paths.append(None)
                continue

            # Skip rows where Source Mask is also missing
            if msk_file is None or pd.isna(msk_file):
                self.logger.warning(
                    f"Skipping row {idx}: Source Mask is None "
                    f"(Unflattened FLT: {flt_file})."
                )
                cmf_paths.append(None)
                continue

            flt_path = Path(flt_file)
            file_id = flt_path.name  # e.g., idjb10xvq_flt.fits

            # Read DQ extension from the unflattened flt file
            with fits.open(flt_file) as flt_hdul:
                flt_dq = flt_hdul['DQ', 1].data.copy()

            # Read DQ extension from the outlier-masked file
            with fits.open(msk_file) as msk_hdul:
                msk_dq = msk_hdul['DQ', 1].data.copy()

            # Validate that both DQ arrays have the same shape
            if flt_dq.shape != msk_dq.shape:
                self.logger.warning(
                    f"Skipping {file_id}: DQ shape mismatch "
                    f"(flt: {flt_dq.shape}, msk: {msk_dq.shape})."
                )
                cmf_paths.append(None)
                continue

            # Combine masks using bitwise OR (filtering flt_dq if bitmask is specified)
            if bitmask is not None:
                filtered_flt_dq = np.bitwise_and(flt_dq, bitmask)
                combined_dq = np.bitwise_or(filtered_flt_dq, msk_dq)
            else:
                combined_dq = np.bitwise_or(flt_dq, msk_dq)

            # Store combined mask in dictionary keyed by filename ID
            mask_dict[file_id] = combined_dq

            if save:
                # Save as a copy of flt with DQ replaced by combined mask
                cmf_name = flt_path.name.replace('_flt', '_cmf')
                calwf3_dir = self.params['paths'].get('calwf3_dir')
                cmf_fullpath = (Path(calwf3_dir) if calwf3_dir else Path(self.params['paths']['output'])) / cmf_name

                with fits.open(flt_file) as cmf_hdul:
                    cmf_hdul['DQ', 1].data = combined_dq
                    cmf_hdul.writeto(cmf_fullpath, overwrite=True)

                cmf_paths.append(str(cmf_fullpath))
                self.logger.info(f"Combined mask saved: {cmf_name}")
            else:
                cmf_paths.append(None)

        # Add Combined Mask column to a copy of the dataframe
        updated_df = unflattened_df.copy()
        updated_df['Combined Mask'] = cmf_paths

        # Save updated dataframe to CSV if requested
        if save:
            self._write_intermediate_csv(updated_df)

        self.df = updated_df

        self.logger.info(
            f"Combined masks generated for {len(mask_dict)} files."
        )

        return self.df, mask_dict
    
    
    def get_blob_info(self):
        """Read active blobs from both the external blobfile and the parameter file.

        Returns
        -------
        dict
            A dictionary containing the blobs to process, keyed by blob ID.
        """
        blobs_dict = {}

        # 1. Read from external blobfile if specified and exists
        blob_file = None
        if 'files' in self.params:
            blob_file = self.params['files'].get('blobfile')

        if blob_file:
            blob_path = Path(blob_file)
            # Resolve relative paths with respect to the input directory if needed
            if not blob_path.is_absolute() and 'paths' in self.params:
                inpath = self.params['paths'].get('input')
                if inpath:
                    trial_path = Path(inpath) / blob_path
                    if trial_path.is_file():
                        blob_path = trial_path

            blob_path = blob_path.resolve()
            if blob_path.is_file():
                self.logger.info(f"Reading active blobs from blobfile: {blob_path}")
                try:
                    with open(blob_path, 'r', encoding='utf-8') as f:
                        for line in f:
                            stripped = line.strip()
                            if not stripped or stripped.startswith('#'):
                                continue
                            parts = stripped.split()
                            # Expect: N, X, Y, RADIUS, COLOR, FLUX, APPEARED
                            if len(parts) >= 7:
                                try:
                                    b_id = int(parts[0])
                                    b_x = float(parts[1])
                                    b_y = float(parts[2])
                                    b_rad = float(parts[3])
                                    b_app = float(parts[6])

                                    blobs_dict[b_id] = {
                                        'id': b_id,
                                        'x': b_x,
                                        'y': b_y,
                                        'radius': b_rad,
                                        'appeared': b_app
                                    }
                                except ValueError as ve:
                                    self.logger.warning(
                                        f"Skipping line due to parse error: '{line.strip()}' - {ve}"
                                    )
                except Exception as e:
                    self.logger.error(f"Error reading blobfile {blob_path}: {e}")
            else:
                self.logger.warning(f"Blobfile not found: {blob_path}")

        # 2. Read from blobs keyword in parameters (YAML file)
        param_blobs = None
        if 'blobs' in self.params:
            param_blobs = self.params['blobs']
        elif 'processing' in self.params and 'blobs' in self.params['processing']:
            param_blobs = self.params['processing']['blobs']

        if param_blobs:
            self.logger.info("Reading blobs from parameter file")
            if not isinstance(param_blobs, list):
                self.logger.error("The 'blobs' parameter must be a list in the parameter file.")
            else:
                for b_entry in param_blobs:
                    if not isinstance(b_entry, dict):
                        self.logger.warning(f"Skipping non-dict blob entry: {b_entry}")
                        continue

                    # Case-insensitive mapping of keys
                    lower_entry = {k.lower(): v for k, v in b_entry.items()}

                    id_val = lower_entry.get('id') or lower_entry.get('n')
                    x_val = lower_entry.get('x')
                    y_val = lower_entry.get('y')
                    rad_val = lower_entry.get('radius')
                    app_val = lower_entry.get('appeared')

                    # Validate required fields
                    missing_fields = []
                    if id_val is None:
                        missing_fields.append('id/N')
                    if x_val is None:
                        missing_fields.append('x')
                    if y_val is None:
                        missing_fields.append('y')
                    if rad_val is None:
                        missing_fields.append('radius')
                    if app_val is None:
                        missing_fields.append('appeared')

                    if missing_fields:
                        self.logger.error(
                            f"Blob entry {b_entry} is missing required keys: {', '.join(missing_fields)}"
                        )
                        continue

                    try:
                        b_id = int(id_val)
                        blobs_dict[b_id] = {
                            'id': b_id,
                            'x': float(x_val),
                            'y': float(y_val),
                            'radius': float(rad_val),
                            'appeared': float(app_val)
                        }
                    except ValueError as ve:
                        self.logger.error(
                            f"Could not cast values to numeric types in blob entry {b_entry}: {ve}"
                        )

        self.logger.info(f"Loaded {len(blobs_dict)} blobs to process: {list(blobs_dict.keys())}")
        return blobs_dict

    def _write_ds9_region_file(self, blobs, output_path, color='green'):
        """Writes a list/dict of blobs to a DS9 region file at the specified output path.

        Parameters
        ----------
        blobs : dict or list or single blob dict
            The blobs to include in the region file.
            Can be the master blobs dict, a single blob dictionary, or a list of blob dicts.
        output_path : Path or str
            The complete absolute path (including filename) to save the .reg file.
        color : str, optional
            The color of the circles in DS9. Defaults to 'green'.
        """
        # 1. Normalize input to a dictionary of blob entries keyed by ID
        blobs_dict = {}
        if isinstance(blobs, dict):
            if 'id' in blobs or 'x' in blobs:
                # It's a single blob dictionary, wrap it
                b_id = blobs.get('id', blobs.get('x'))
                blobs_dict[b_id] = blobs
            else:
                # It's already a dictionary of blobs keyed by ID
                blobs_dict = blobs
        elif isinstance(blobs, list):
            for b in blobs:
                if isinstance(b, dict):
                    b_id = b.get('id', b.get('x'))
                    blobs_dict[b_id] = b

        if not blobs_dict:
            self.logger.warning(f"No blobs to write for region file: {output_path}")
            return

        # 2. Write the DS9 region file
        try:
            out_p = Path(output_path).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, 'w', encoding='utf-8') as rf:
                rf.write("# Region file format: DS9 version 4.1\n")
                rf.write("global color=green select=1 highlite=1 edit=1 move=1 delete=1 include=1 fixed=0 source=1\n")
                rf.write("image\n")
                for b_id, b_info in blobs_dict.items():
                    x = b_info.get('x')
                    y = b_info.get('y')
                    radius = b_info.get('radius')
                    if x is not None and y is not None and radius is not None:
                        # DS9 circles use 1-based indexing coordinates (x, y are already 1-based)
                        rf.write(f"circle({x:.1f}, {y:.1f}, {radius:.1f}) # color={color} text=\"Blob {b_id}\"\n")
            self.logger.info(f"Saved DS9 region file at: {out_p}")
        except Exception as e:
            self.logger.error(f"Failed to write DS9 region file to {output_path}: {e}")

    def generate_flat(self, input_df, blobs=None, method="mean"):
        """Generate master flat field(s). If active blobs are present, stacks
        are generated for each blob for exposures taken both before and after
        the blob's appearance date.

        Parameters
        ----------
        input_df : pd.DataFrame
            DataFrame containing paths to files to process.
        blobs : dict, optional
            Dictionary of active blobs keyed by ID. If None, queries get_blob_info().
        method : str, optional
            Stacking method ("mean" or "median"). Default is "mean".

        Returns
        -------
        dict or tuple
            If blobs are processed, returns the updated blobs dictionary containing the
            stacked 'flat', 'flat_unc', and 'mask' arrays (corresponding to Post-appearance)
            for each active blob, as well as the 'flat_pre', 'flat_unc_pre', and 'mask_pre'
            arrays for Pre-appearance. Otherwise, returns a single (flat, flat_unc, mask) tuple.
        """
        # Determine observation MJDs
        if 'EXPSTART' in input_df.columns:
            obs_mjds = pd.to_numeric(input_df['EXPSTART'])
        else:
            from astropy.time import Time
            obs_mjds = input_df['DATE-OBS'].apply(lambda x: Time(x).mjd)

        # Get active blobs if not explicitly passed
        if blobs is None:
            blobs = self.get_blob_info()

        # Generate a DS9 region file for all resolved active blobs (requested)
        filt = self.params['instrument']['filter']
        reg_path = Path(self.params['paths']['output']) / f"HST_WFC3_IR_{filt}_requested_blobs.reg"
        self._write_ds9_region_file(blobs, reg_path, color='green')

        # If there are no active blobs, generate the standard master flat field
        if not blobs:
            self.logger.info("No active blobs to process. Generating standard master flat.")
            flat, flat_unc, mask = self._stack_flat_subset(input_df, obs_mjds, method=method)
            return flat, flat_unc, mask

        # If there are active blobs, generate time-dependent flats for each
        for b_id, b_info in blobs.items():
            b_app = b_info['appeared']
            
            # --- 1. Post-appearance stack (obs_mjds >= b_app) ---
            subset_mask_post = (obs_mjds >= b_app)
            subset_df_post = input_df[subset_mask_post]

            self.logger.info(
                f"Blob {b_id} (appeared: {b_app}): Stacking {len(subset_df_post)} files "
                f"observed after appearance MJD (Post)."
            )

            flat_post, flat_unc_post, mask_post = None, None, None
            if len(subset_df_post) == 0:
                self.logger.warning(
                    f"No files found observed after MJD {b_app} for blob {b_id} (Post). Skipping Post stack."
                )
            else:
                flat_post, flat_unc_post, mask_post = self._stack_flat_subset(
                    subset_df_post,
                    obs_mjds[subset_mask_post],
                    method=method,
                    blob_id=b_id,
                    blob_appeared=b_app,
                    suffix=f"Post_{b_id}"
                )
                
            # --- 2. Pre-appearance stack (obs_mjds < b_app) ---
            subset_mask_pre = (obs_mjds < b_app)
            subset_df_pre = input_df[subset_mask_pre]

            self.logger.info(
                f"Blob {b_id} (appeared: {b_app}): Stacking {len(subset_df_pre)} files "
                f"observed before appearance MJD (Pre)."
            )

            flat_pre, flat_unc_pre, mask_pre = None, None, None
            if len(subset_df_pre) == 0:
                self.logger.warning(
                    f"No files found observed before MJD {b_app} for blob {b_id} (Pre). Skipping Pre stack."
                )
            else:
                flat_pre, flat_unc_pre, mask_pre = self._stack_flat_subset(
                    subset_df_pre,
                    obs_mjds[subset_mask_pre],
                    method=method,
                    blob_id=b_id,
                    blob_appeared=b_app,
                    suffix=f"Pre_{b_id}"
                )

            # Store the results in blobs dictionary
            # Downstream logic expects 'flat', 'flat_unc', and 'mask' to refer to post-appearance
            b_info['flat'] = flat_post
            b_info['flat_unc'] = flat_unc_post
            b_info['mask'] = mask_post
            
            b_info['flat_pre'] = flat_pre
            b_info['flat_unc_pre'] = flat_unc_pre
            b_info['mask_pre'] = mask_pre
            
            b_info['rootnames_post'] = sorted(list(set([str(fn).split('_')[0] for fn in subset_df_post['FILENAME']]))) if len(subset_df_post) > 0 else []
            b_info['rootnames_pre'] = sorted(list(set([str(fn).split('_')[0] for fn in subset_df_pre['FILENAME']]))) if len(subset_df_pre) > 0 else []

        return blobs


    def _stack_flat_subset(self, subset_df, subset_mjds, method="mean", blob_id=None, blob_appeared=None, suffix=None):
        """Helper method to stack a subset of flat files and write the FITS data product.

        Parameters
        ----------
        subset_df : pd.DataFrame
            DataFrame containing paths of files to process.
        subset_mjds : pd.Series
            Observation MJDs corresponding to the subset_df files.
        method : str, optional
            Stacking method ("mean" or "median"). Default is "mean".
        blob_id : int, optional
            ID of the blob, if generating a blob-specific flat.
        blob_appeared : float, optional
            Appearance MJD of the blob, if generating a blob-specific flat.

        Returns
        -------
        tuple
            (flat, flat_unc, mask) for the stacked subset.
        """
        sci_list = []
        stacked_files = []

        for _, row in subset_df.iterrows():
            # 1. Determine unflattened file path (fl) to load SCI & ERR arrays
            fl = row.get('Unflattened FLT')
            if not fl or pd.isna(fl):
                self.logger.error("No valid Unflattened FLT path found in row.")
                continue

            hdul = fits.open(fl)
            stacked_files.append(fl)

            # 2. Determine mask data (DQ array)
            mask = None
            cmf_file = row.get('Combined Mask')
            msk_file = row.get('Source Mask')

            # Check for combined mask (cmf) first
            if cmf_file and not pd.isna(cmf_file) and Path(cmf_file).is_file():
                m_dat = fits.getdata(cmf_file, ext=('DQ', 1))
                mask = np.array(m_dat, dtype='bool')
            # Fallback to outlier mask (msk)
            elif msk_file and not pd.isna(msk_file) and Path(msk_file).is_file():
                m_dat = fits.getdata(msk_file, ext=('DQ', 1))
                mask = np.array(m_dat, dtype='bool')
            # Fallback to string replacement on disk
            else:
                msk_path = str(fl).replace('_cmf.fits', '_msk.fits').replace('_flt.fits', '_msk.fits')
                if Path(msk_path).is_file():
                    m_dat = fits.getdata(msk_path, ext=('DQ', 1))
                    mask = np.array(m_dat, dtype='bool')
                else:
                    mask = np.zeros_like(hdul['SCI', 1].data, dtype='bool')

            hdul['SCI', 1].data[mask] = np.nan
            hdul['ERR', 1].data[mask] = np.nan

            # Normalization region 101:900, 101:900
            sci_mval = np.nanmean(hdul['SCI', 1].data[101:900, 101:900])
            sci_list.append(hdul['SCI', 1].data / sci_mval)

            hdul.close()

        if not sci_list or not stacked_files:
            self.logger.error("No valid Unflattened FLT files available to stack.")
            return None, None, None

        n_files = len(stacked_files)
        sci_data = np.stack(sci_list, axis=0)

        with warnings.catch_warnings(action="ignore"):
            sf_mean, sf_median, sf_std = sigma_clipped_stats(
                sci_data,
                mask_value=np.nan,
                sigma_lower=3,
                sigma_upper=3,
                axis=0
            )

        if method == "median":
            flat = sf_median
        else:
            flat = sf_mean

        flat_unc = sf_std / np.sqrt(n_files)

        # Set DQ flag for pixels that exhibit AD_Floor
        xpix, ypix = np.where(flat < 0.0)

        if len(xpix) >= 1:
            self.logger.info(f"{len(xpix)} pixels had negative values. These pixels")
            self.logger.info(" are NaN-ed in the SCI & ERR arrays and AD_Floor flag")
            self.logger.info(" is set the DQ array.")
            for x, y in zip(xpix, ypix):
                flat[x, y] = np.nan
                flat_unc[x, y] = np.nan
                mask[x, y] = True
        else:
            self.logger.info(" All pixels passed the AD_FLOOR test.")

        # Check and pad arrays from 1014x1014 to 1024x1024 if needed
        if flat.shape == (1014, 1014):
            self.logger.info("Padding stacked P-flat (flat, flat_unc, mask) from 1014x1014 to 1024x1024 with pixel values of 1.")
            flat = np.pad(flat, pad_width=5, mode='constant', constant_values=1.0)
            flat_unc = np.pad(flat_unc, pad_width=5, mode='constant', constant_values=0.0)
            mask = np.pad(mask, pad_width=5, mode='constant', constant_values=False)

        # Save flat FITS file if requested
        if self.params['processing']['save'] and len(stacked_files) > 0:
            hdr = fits.getheader(stacked_files[0], ext=0)
            phdu = fits.PrimaryHDU(header=hdr)

            # Find the last standard keyword in the copied header to place our section after it
            after_key = None
            for key in reversed(list(phdu.header.keys())):
                if key and key not in ['COMMENT', 'HISTORY', '']:
                    after_key = key
                    break

            if after_key:
                phdu.header.set('NFILES', n_files, 'Number of files stacked', after=after_key)
            else:
                phdu.header.set('NFILES', n_files, 'Number of files stacked')

            phdu.header.set('METHOD', method, 'Stacking method', after='NFILES')
            if blob_id is not None:
                phdu.header.set('BLOB_ID', blob_id, 'Blob ID', after='METHOD')
                phdu.header.set('BLOB_MJD', blob_appeared, 'Blob appearance MJD', after='BLOB_ID')
                if suffix is not None:
                    stage_val = suffix.split('_')[0].upper()
                    phdu.header.set('STAGE', stage_val, 'Blob occurrence stage (PRE/POST)', after='BLOB_MJD')

            # Insert D-FLAT Keywords section banner before NFILES
            phdu.header.insert('NFILES', ('', ''), after=False)
            phdu.header.insert('NFILES', ('', '      / D-FLAT Keywords'), after=False)
            phdu.header.insert('NFILES', ('', ''), after=False)

            # List contributing files under HISTORY cards
            phdu.header.add_history('The following files were used in the stack:')
            for fl_path in stacked_files:
                file_id = Path(fl_path).name.replace('_cmf.fits', '').replace('_flt.fits', '')
                phdu.header.add_history(f'  {file_id}')

            sci_hdu = fits.ImageHDU(data=flat, name='SCI', ver=1)
            err_hdu = fits.ImageHDU(data=flat_unc, name='ERR', ver=1)
            flt_mask = np.zeros_like(sci_hdu.data, dtype=np.int16)
            msk_hdu = fits.ImageHDU(data=flt_mask, name='DQ', ver=1)

            flat_hdul = fits.HDUList([phdu, sci_hdu, err_hdu, msk_hdu])

            # Output paths relative to out_path / 'pflats'
            out_path = Path(self.params['paths']['output']) / 'pflats'
            out_path.mkdir(parents=True, exist_ok=True)

            if suffix is not None:
                out_file = f"HST_WFC3_IR_{self.params['instrument']['filter']}_{suffix}_PFlat.fits"
            elif blob_id is not None:
                out_file = f"HST_WFC3_IR_{self.params['instrument']['filter']}_{blob_id}_PFlat.fits"
            else:
                out_file = f"HST_WFC3_IR_{self.params['instrument']['filter']}_PFlat.fits"

            flat_hdul.writeto(str(out_path / out_file), overwrite=True)
            self.logger.info(f"Saved stacked flat: {out_path / out_file}")

            # If this is a blob-specific stacked flat, save its corresponding region file
            if blob_id is not None:
                try:
                    blobs_info = self.get_blob_info()
                    if blob_id in blobs_info:
                        reg_out_file = out_file.replace('.fits', '.reg')
                        self._write_ds9_region_file(blobs_info[blob_id], out_path / reg_out_file, color='green')
                except Exception as e:
                    self.logger.error(f"Failed to save corresponding region file for blob {blob_id}: {e}")

        return flat, flat_unc, mask
    
    
    def get_current_flat(self, flat_type='dflat'):
        """Locates and loads the current real reference flat (P-flat or D-flat)
        for the active filter from the iref directory.

        Parameters
        ----------
        flat_type : str
            Type of flat field to retrieve ('dflat' or 'pflat').

        Returns
        -------
        flat_path : Path
            Path to the real reference flat FITS file.
        hdul : astropy.io.fits.HDUList
            Opened HDUList of the flat file.
        """
        flat_type = flat_type.lower()
        if flat_type not in ('dflat', 'pflat'):
            raise ValueError("flat_type must be either 'dflat' or 'pflat'")

        # 1. Determine active filter
        band = self.params['instrument']['filter']
        
        # 2. Check if a specific flat file is defined in yaml params
        flat_filename = self.params.get('instrument', {}).get(flat_type, None)
        
        if not flat_filename:
            # Fall back to deriving it from wfc3_dum_files mapping
            dummy_flat = self.wfc3_dum_files[band][flat_type]
            # e.g., '4ac18187i_1s_dfl.fits' -> '4ac18187i_dfl.fits'
            # or '4ac1921ji_1s_pfl.fits' -> '4ac1921ji_pfl.fits'
            suffix = '_1s_dfl.fits' if flat_type == 'dflat' else '_1s_pfl.fits'
            replacement = '_dfl.fits' if flat_type == 'dflat' else '_pfl.fits'
            flat_filename = dummy_flat.replace(suffix, replacement)
            self.logger.info(f"Derived real {flat_type.upper()} filename: {flat_filename}")
        else:
            self.logger.info(f"Using {flat_type.upper()} filename from parameter file: {flat_filename}")
            
        # 3. Locate the flat in the iref directory
        iref_dir = Path(self.params['paths']['iref']).resolve()
        flat_path = iref_dir / flat_filename
        
        if not flat_path.is_file():
            warn_msg = f"Real {flat_type.upper()} file not found at: {flat_path}"
            self.logger.warning(warn_msg)
            # Try package data resources as a potential fallback
            ref_path = resources.files('pywfc3.data')
            ref_file = ref_path.joinpath(flat_filename)
            if ref_file.is_file():
                self.logger.info(f"Found {flat_filename} in package data resources.")
                flat_path = Path(ref_file)
            else:
                raise FileNotFoundError(f"Real {flat_type.upper()} file {flat_filename} could not be located in iref ({iref_dir}) or package resources.")
        
        if 'instrument' not in self.params:
            self.params['instrument'] = {}
        self.params['instrument'][flat_type] = flat_filename

        self.logger.info(f"Loading current real {flat_type.upper()}: {flat_path}")
        hdul = fits.open(flat_path)
        
        # 4. Verify that the filter in the reference file matches the active instrument filter
        ref_filter = hdul[0].header.get('FILTER', None)
            
        if ref_filter is not None:
            ref_filter_clean = ref_filter.strip().upper()
            band_clean = band.strip().upper()
            if ref_filter_clean != band_clean:
                err_msg = (
                    f"FILTER mismatch in reference {flat_type.upper()} '{flat_path.name}': "
                    f"Header contains '{ref_filter_clean}', but parameter file specifies '{band_clean}'."
                )
                self.logger.error(err_msg)
                hdul.close()
                raise ValueError(err_msg)
        else:
            self.logger.warning(
                f"Could not find 'FILTER' keyword in primary header of reference {flat_type.upper()}: {flat_path.name}"
            )
            
        return flat_path, hdul

    
    # Change this to make_new_dflat
    def get_new_dflat(self, blobs):
        """Calculates the ratioed flat by dividing each individual stacked P-flat with blobs 
        (numerator flat) by the parameter-controlled flat without blobs (denominator flat) (derived from generate_flat).
        Saves each resulting FITS file in an output directory named 'dflats'.

        Parameters
        ----------
        blobs : dict
            Dictionary of active blobs containing stacked 'flat' (SCI) and 'flat_unc' (ERR) arrays.
            Keyed by blob ID.
        
        Returns
        -------
        output_paths : dict
            Dictionary mapping blob ID to the Path of the saved ratioed flat FITS file.
        """
        if not isinstance(blobs, dict) or not blobs:
            self.logger.warning("No active blobs to process for D-flat update.")
            return {}

        # 1. Get the current reference P-flat
        pflat_path, pflat_hdul = self.get_current_flat('pflat')
        pflat_filename = pflat_path.name
        
        # 2. Extract arrays from the reference P-flat
        ref_pflat_sci = pflat_hdul['SCI', 1].data
        ref_pflat_err = pflat_hdul['ERR', 1].data
        ref_pflat_dq = pflat_hdul['DQ', 1].data
        
        # Determine the active filter name
        filt = self.params['instrument']['filter']
        
        # Determine flat without blobs (denominator) source from parameter file settings (default is 'ref')
        denom_choice = self.params.get('processing', {}).get('dflat_denominator', None)
        if denom_choice is None:
            # Fallback to older dflat_numerator for backward compatibility
            denom_choice = self.params.get('processing', {}).get('dflat_numerator', 'ref')
        denom_choice = denom_choice.lower()
        
        # 3. Setup the output directory
        out_dir = Path(self.params['paths']['output']) / 'dflats'
        out_dir.mkdir(parents=True, exist_ok=True)
        
        output_paths = {}

        # 4. Loop through each active blob
        for b_id, b_info in blobs.items():
            if b_info.get('flat') is None or b_info.get('flat_unc') is None:
                self.logger.warning(f"Blob {b_id} is missing stacked flat arrays. Skipping.")
                continue
                
            pflat_sci = b_info['flat']
            pflat_err = b_info['flat_unc']
            
            # Select the flat without blobs (denominator) data based on user parameter file settings
            if denom_choice == 'pre':
                if 'flat_pre' in b_info and b_info['flat_pre'] is not None:
                    denom_sci = b_info['flat_pre']
                    denom_err = b_info['flat_unc_pre']
                    denom_source = "Pre-appearance stacked flat (flat without blobs)"
                else:
                    self.logger.warning(
                        f"Pre-appearance flat not available for blob {b_id}. "
                        f"Falling back to reference P-flat."
                    )
                    denom_sci = ref_pflat_sci
                    denom_err = ref_pflat_err
                    denom_source = f"Reference P-flat ({pflat_filename}) (fallback flat without blobs)"
            else:
                denom_sci = ref_pflat_sci
                denom_err = ref_pflat_err
                denom_source = f"Reference P-flat ({pflat_filename}) (flat without blobs)"
            
            # Safe division: ratio_sci = pflat_sci (flat with blobs) / denom_sci (flat without blobs)
            with np.errstate(divide='ignore', invalid='ignore'):
                # Invalid or zero denominator pixels default to neutral unit gain (1.0)
                ratio_sci = np.where(denom_sci != 0, pflat_sci / denom_sci, 1.0)
                ratio_sci[np.isnan(ratio_sci) | np.isinf(ratio_sci)] = 1.0
                
                # Safe error propagation
                term_p = np.where(pflat_sci != 0, pflat_err / pflat_sci, 0.0)
                term_denom = np.where(denom_sci != 0, denom_err / denom_sci, 0.0)
                ratio_err = ratio_sci * np.sqrt(term_p**2 + term_denom**2)
                
                # Where denom_sci is zero or invalid, set error to 0.0 (neutral gain with 0 added noise)
                ratio_err[denom_sci == 0] = 0.0
                ratio_err[np.isnan(ratio_err) | np.isinf(ratio_err)] = 0.0
            
            # 5. Build the new FITS structure based on the reference P-flat
            # Copy Primary HDU and update header
            phdu = fits.PrimaryHDU(header=pflat_hdul[0].header.copy())
            
            # Add HISTORY cards documenting the update/division operation
            phdu.header.add_history("Divided stacked post-appearance flat with blobs by flat without blobs (ratioed flat).")
            phdu.header.add_history(f"Flat without blobs (denominator) source: {denom_source}")
            phdu.header.add_history(f"Target Blob ID: {b_id}")
            phdu.header.add_history(f"Filter: {filt}")
            phdu.header.add_history(f"Reference P-flat used: {pflat_filename}")
            
            # Create HDUs for SCI, ERR, and DQ extensions
            sci_hdu = fits.ImageHDU(data=ratio_sci, header=pflat_hdul['SCI', 1].header.copy(), name='SCI', ver=1)
            err_hdu = fits.ImageHDU(data=ratio_err, header=pflat_hdul['ERR', 1].header.copy(), name='ERR', ver=1)
            dq_hdu = fits.ImageHDU(data=ref_pflat_dq.copy(), header=pflat_hdul['DQ', 1].header.copy(), name='DQ', ver=1)
            
            new_hdul = fits.HDUList([phdu, sci_hdu, err_hdu, dq_hdu])
            
            # Construct output filename
            # e.g., HST_WFC3_IR_F140W_141_DFlat.fits
            out_file = out_dir / f"HST_WFC3_IR_{filt}_{b_id}_DFlat.fits"
            
            new_hdul.writeto(str(out_file), overwrite=True)
            self.logger.info(f"Saved ratioed flat for blob {b_id} at: {out_file}")
            
            # Save the corresponding region file for this specific ratioed flat (contains only this blob)
            try:
                reg_out_file = out_file.with_suffix('.reg')
                self._write_ds9_region_file(b_info, reg_out_file, color='green')
            except Exception as e:
                self.logger.error(f"Failed to save corresponding region file for D-flat {b_id}: {e}")
                
            output_paths[b_id] = out_file
            
        pflat_hdul.close()
        return output_paths

    def _add_dflat_header_comments(self, header, blobs, divided_dflat_paths):
        """Appends a structured HISTORY section to the primary header of the D-flat
        detailing the inserted blobs and the lists of Pre/Post exposure rootnames.

        Parameters
        ----------
        header : astropy.io.fits.Header
            The primary header to update.
        blobs : dict
            Dictionary of active blobs containing centroid coordinates, radii, and rootnames.
        divided_dflat_paths : dict
            Dictionary mapping blob ID to ratioed flat paths.
        """
        header.append(fits.Card('HISTORY', "=" * 72))
        header.append(fits.Card('HISTORY', "                WFC3 IR D-FLAT ACTIVE BLOB UPDATES"))
        header.append(fits.Card('HISTORY', "=" * 72))
        header.append(fits.Card('HISTORY', " Blob ID |   X Centroid  |   Y Centroid  |  Radius  | Appearance MJD"))
        header.append(fits.Card('HISTORY', "---------+---------------+---------------+----------+----------------"))
        for b_id, b_info in blobs.items():
            if b_id in divided_dflat_paths:
                x = b_info.get('x', 0.0)
                y = b_info.get('y', 0.0)
                rad = b_info.get('radius', 0.0)
                app = b_info.get('appeared', 0.0)
                header.append(fits.Card('HISTORY', 
                    f"     {b_id:<3} |      {x:>8.2f} |      {y:>8.2f} |   {rad:>6.2f} |     {app:>12.4f}"
                ))
        header.append(fits.Card('HISTORY', "-" * 72))
        header.append(fits.Card('HISTORY', "Detailed exposure lists for each updated blob:"))
        header.append(fits.Card('HISTORY', "-" * 72))
        
        import textwrap
        for b_id, b_info in blobs.items():
            if b_id in divided_dflat_paths:
                header.append(fits.Card('HISTORY', f"Blob {b_id}:"))
                # Pre-appearance exposures
                pre_roots = b_info.get('rootnames_pre', [])
                if pre_roots:
                    pre_str = ", ".join(pre_roots)
                    wrapped_pre = textwrap.wrap(pre_str, width=60)
                    header.append(fits.Card('HISTORY', f"  Pre-appearance exposures (obs_mjds < {b_info.get('appeared', 0.0):.4f}):"))
                    for line in wrapped_pre:
                        header.append(fits.Card('HISTORY', f"    {line}"))
                else:
                    header.append(fits.Card('HISTORY', "  Pre-appearance exposures: None"))
                
                # Post-appearance exposures
                post_roots = b_info.get('rootnames_post', [])
                if post_roots:
                    post_str = ", ".join(post_roots)
                    wrapped_post = textwrap.wrap(post_str, width=60)
                    header.append(fits.Card('HISTORY', f"  Post-appearance exposures (obs_mjds >= {b_info.get('appeared', 0.0):.4f}):"))
                    for line in wrapped_post:
                        header.append(fits.Card('HISTORY', f"    {line}"))
                else:
                    header.append(fits.Card('HISTORY', "  Post-appearance exposures: None"))
                header.append(fits.Card('HISTORY', "-" * 72))
                
        header.append(fits.Card('HISTORY', "=" * 72))

    def update_dflat_with_blobs(self, blobs, divided_dflat_paths):
        """Incrementally update the baseline CRDS D-flat for each active blob.

        Active blobs are processed in chronological order by appearance MJD.
        Starting from the baseline CRDS D-flat, each blob is inserted cumulatively
        into the previous D-flat, updating USEAFTER to the blob's appearance date
        (CRDS format '%b %d %Y %H:%M:%S') and saving <base>_<blob_id>_dfl.fits
        along with a cumulative <base>_<blob_id>_dfl.reg DS9 region file.

        Parameters
        ----------
        blobs : dict
            Dictionary of active blobs containing keys: 'x', 'y', 'radius', 'appeared', etc.
        divided_dflat_paths : dict
            Dictionary mapping blob ID to the Path of the saved ratioed flat.

        Returns
        -------
        updated_dflat_paths : list of Path
            List of paths to the saved incremental D-flat FITS files in chronological order.
        """
        if not isinstance(blobs, dict) or not blobs:
            self.logger.warning("No active blobs to process for D-flat insertion.")
            return []

        # Store active blobs and ratioed flat paths for parameter file serialization
        self.active_blobs = blobs
        self.divided_dflat_paths = divided_dflat_paths
        self.updated_dflat_paths = {}

        # Sort eligible blobs chronologically by appearance MJD (tie-break by blob ID)
        eligible_blobs = []
        for b_id, b_info in blobs.items():
            if b_id not in divided_dflat_paths:
                self.logger.warning(f"No ratioed flat path found for blob {b_id}. Skipping.")
                continue
            div_path = divided_dflat_paths[b_id]
            if not div_path.is_file():
                self.logger.warning(f"Ratioed flat file not found at: {div_path}. Skipping.")
                continue
            eligible_blobs.append((b_id, b_info))

        if not eligible_blobs:
            self.logger.warning("No active blobs with valid ratioed flats for D-flat insertion.")
            return []

        eligible_blobs.sort(key=lambda item: (float(item[1].get('appeared', 0.0)), int(item[0])))

        # 1. Get the baseline reference D-flat
        dflat_path, dflat_hdul = self.get_current_flat('dflat')
        base_stem = (
            dflat_path.stem[:-len('_dfl')]
            if dflat_path.stem.endswith('_dfl')
            else dflat_path.stem
        )

        # Carry forward a cumulative HDUList starting from the CRDS baseline D-flat
        updated_hdul = fits.HDUList([hdu.copy() for hdu in dflat_hdul])
        current_sci = updated_hdul['SCI', 1].data
        current_err = updated_hdul['ERR', 1].data
        current_dq = updated_hdul['DQ', 1].data

        ny, nx = current_sci.shape
        y_grid, x_grid = np.ogrid[:ny, :nx]

        out_dir = Path(self.params['paths']['output']) / 'dflats'
        out_dir.mkdir(parents=True, exist_ok=True)

        updated_dflat_paths = []
        cumulative_blobs = {}

        # 2. Incrementally insert each blob, update CRDS headers, and save FITS + cumulative .reg
        for b_id, b_info in eligible_blobs:
            div_path = divided_dflat_paths[b_id]
            x = b_info['x']
            y = b_info['y']
            radius = b_info['radius']
            appeared_mjd = float(b_info['appeared'])

            # Convert 1-based detector coordinates to 0-based numpy array coordinates
            np_x = x - 1.0
            np_y = y - 1.0
            dist_sq = (x_grid - np_x)**2 + (y_grid - np_y)**2
            mask = dist_sq <= radius**2

            self.logger.info(f"Extracting region for blob {b_id} from {div_path.name}")
            with fits.open(div_path) as div_hdul:
                div_sci = div_hdul['SCI', 1].data
                div_err = div_hdul['ERR', 1].data

                current_sci[mask] = div_sci[mask]
                current_err[mask] = div_err[mask]

                # Flag pixels inside the blob region with DQ bit 512 (blob flag)
                current_dq[mask] |= 512

            self.logger.info(f"Inserted blob {b_id} at x={x:.2f}, y={y:.2f} with radius={radius:.2f}")

            # Build incremental filename (<base>_<blob_id>_dfl.fits) and update CRDS keywords
            updated_stem = f"{base_stem}_{b_id}_dfl"
            updated_filename = f"{updated_stem}.fits"
            useafter_str = Time(appeared_mjd, format='mjd').to_datetime().strftime('%b %d %Y %H:%M:%S')
            utc_now_str = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')

            hdr = updated_hdul[0].header
            hdr['USEAFTER'] = useafter_str
            hdr['FILENAME'] = updated_filename
            hdr['ROOTNAME'] = updated_stem.upper()
            hdr['DATE'] = utc_now_str

            # Append structured HISTORY block only for the newly inserted blob (cumulative across steps)
            self._add_dflat_header_comments(hdr, {b_id: b_info}, divided_dflat_paths)

            updated_dflat_path = out_dir / updated_filename
            updated_hdul.writeto(str(updated_dflat_path), overwrite=True)
            self.logger.info(
                f"Saved incremental D-flat for blob {b_id} (USEAFTER='{useafter_str}') at: {updated_dflat_path}"
            )

            # Save cumulative DS9 region file containing all blobs added up to this file
            cumulative_blobs[b_id] = b_info
            reg_file = out_dir / f"{updated_stem}.reg"
            self._write_ds9_region_file(cumulative_blobs, reg_file, color='green')

            self.updated_dflat_paths[b_id] = updated_dflat_path
            updated_dflat_paths.append(updated_dflat_path)

        dflat_hdul.close()
        updated_hdul.close()

        return updated_dflat_paths

    def save_pipeline_params(self, filename=None):
        """Saves the current pipeline parameters (self.params) to a YAML file
        in the output directory.

        Parameters
        ----------
        filename : str, optional
            The name of the YAML file. If None, defaults to "pipeline_params_YYYYMMDD_HHMMSS.yaml".

        Returns
        -------
        out_file : Path
            Path to the saved YAML parameter file.
        """
        if not hasattr(self, 'params') or not self.params:
            self.logger.warning("No parameters dictionary to save.")
            return None

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if filename is None:
            filename = f"pipeline_params_{timestamp}.yaml"

        # Ensure that newly introduced settings (e.g., dflat_denominator)
        # show their active default values if omitted by the user.
        if 'processing' not in self.params:
            self.params['processing'] = {}
        if 'dflat_denominator' not in self.params['processing']:
            # Fall back to existing dflat_numerator if defined, otherwise default to 'ref'
            self.params['processing']['dflat_denominator'] = self.params['processing'].get('dflat_numerator', 'ref')
        self.params['processing'].setdefault('tvb_corr', True)

        def make_yaml_friendly(data):
            if isinstance(data, dict):
                return {k: make_yaml_friendly(v) for k, v in data.items()}
            elif isinstance(data, list):
                return [make_yaml_friendly(item) for item in data]
            elif isinstance(data, Path):
                return str(data)
            else:
                return data

        out_dir = Path(self.params['paths']['output'])
        out_dir.mkdir(parents=True, exist_ok=True)

        # Create params subdirectory for the parameter file
        params_dir = out_dir / 'params'
        params_dir.mkdir(parents=True, exist_ok=True)
        out_file = params_dir / filename

        friendly_params = make_yaml_friendly(self.params)

        # 1. Move [files][input] from YAML to its own final manifest text file
        manifest_filename = f"input_manifest_{timestamp}.txt"
        input_files = []
        if 'files' in friendly_params and 'input' in friendly_params['files']:
            input_files = friendly_params['files']['input']
            # Store the relative path under output directory
            friendly_params['files']['input'] = f"manifest/{manifest_filename}"

        if input_files:
            # Create manifest subdirectory for the manifest file
            manifest_dir = out_dir / 'manifest'
            manifest_dir.mkdir(parents=True, exist_ok=True)
            manifest_file = manifest_dir / manifest_filename
            try:
                with open(manifest_file, 'w', encoding='utf-8') as mf:
                    for fpath in input_files:
                        mf.write(f"{fpath}\n")
                self.logger.info(f"Saved input files list to manifest text file at: {manifest_file}")
            except Exception as e:
                self.logger.error(f"Failed to write input manifest file: {e}")

        # 2. Add blobs section with all info (regardless of source) and filenames/rootnames
        blobs_list = []
        # If we have active blobs processed during pipeline execution, use them
        active_source = getattr(self, 'active_blobs', None)
        
        # If active_blobs is not available, we can still construct from self.params if present
        if active_source is None:
            # Try to load blobs to get a merged set if available
            try:
                active_source = self.get_blob_info()
            except Exception:
                active_source = {}

        if active_source:
            for b_id, b_info in active_source.items():
                b_entry = {
                    'id': int(b_id),
                    'x': float(b_info.get('x', 0.0)),
                    'y': float(b_info.get('y', 0.0)),
                    'radius': float(b_info.get('radius', 0.0)),
                    'appeared': float(b_info.get('appeared', 0.0)),
                }
                # Rootnames of pre and post files
                b_entry['rootnames_pre'] = b_info.get('rootnames_pre', [])
                b_entry['rootnames_post'] = b_info.get('rootnames_post', [])

                # Filenames of individual P and D flats
                filt = self.params['instrument']['filter']
                if b_info.get('flat_pre') is not None or b_info.get('rootnames_pre'):
                    b_entry['pflat_pre'] = f"HST_WFC3_IR_{filt}_Pre_{b_id}_PFlat.fits"
                else:
                    b_entry['pflat_pre'] = None

                if b_info.get('flat') is not None or b_info.get('rootnames_post'):
                    b_entry['pflat_post'] = f"HST_WFC3_IR_{filt}_Post_{b_id}_PFlat.fits"
                else:
                    b_entry['pflat_post'] = None

                if hasattr(self, 'divided_dflat_paths') and b_id in self.divided_dflat_paths:
                    div_path = self.divided_dflat_paths[b_id]
                    b_entry['dflat_divided'] = div_path.name if isinstance(div_path, Path) else Path(div_path).name
                else:
                    b_entry['dflat_divided'] = f"HST_WFC3_IR_{filt}_{b_id}_DFlat.fits"

                if hasattr(self, 'updated_dflat_paths') and b_id in self.updated_dflat_paths:
                    upd_path = self.updated_dflat_paths[b_id]
                    b_entry['dflat_updated'] = upd_path.name if isinstance(upd_path, Path) else Path(upd_path).name
                else:
                    b_entry['dflat_updated'] = None
                
                blobs_list.append(b_entry)

        if blobs_list:
            friendly_params['blobs'] = blobs_list
            if 'processing' in friendly_params and 'blobs' in friendly_params['processing']:
                del friendly_params['processing']['blobs']

        self.logger.info(f"Saving active pipeline parameters to: {out_file}")
        
        try:
            with open(out_file, 'w', encoding='utf-8') as f:
                yaml.dump(friendly_params, f, default_flow_style=False, sort_keys=False)
            self.logger.info("Successfully saved pipeline parameter file.")
        except Exception as e:
            self.logger.error(f"Failed to save pipeline parameter file: {e}")
            
        return out_file