"""
Directory and file I/O utilities.
"""
import os
import time
import fnmatch
import pickle
import numpy as np
import logging
from datetime import datetime

def mkfile(*args):
    os.makedirs(os.path.join(*args), exist_ok=True)

def npsave(item, *args):
    if len(args) > 1: mkfile(*args[:-1])
    np.save(os.path.join(*args), item)

def npload(*args):
    return np.load(os.path.join(*args))

def pklsave(item, *args):
    if len(args) > 1: mkfile(*args[:-1])
    f = open(os.path.join(*args), "wb")
    pickle.dump(item, f)
    f.close()

def pklload(*args):
    f = open(os.path.join(*args), "rb")
    data = pickle.load(f)
    f.close()
    return data

def write_logfile(f, message):
    with open(f, 'a') as logfile:
        logfile.write(message + '\n')

def find_files(root_dir, pattern):
    """Recursively find files matching glob pattern."""
    matches = []

    for current_dir, subdirs, files in os.walk(root_dir):
        for file in files:
            if fnmatch.fnmatch(file, pattern):
                full_path = os.path.join(current_dir, file)
                matches.append(full_path)

    return matches

def setup_logging(log_dir='logs'):
    """Setup logger with console and timestamped file handlers."""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'07_decode_behavior_krr_{timestamp}.log')

    # Create logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # Remove any existing handlers
    logger.handlers = []

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    return logger, log_file