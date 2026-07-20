import os
import pandas as pd
import json
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Search candidates for the raw datasets directory
CANDIDATE_DIRS = [
    r"c:\New Linkedin project\dataset",
    r"c:\New Linkedin project\datasets",
    "dataset",
    "datasets"
]

def get_dataset_dir():
    """Finds the raw datasets directory from possible candidate paths."""
    for d in CANDIDATE_DIRS:
        if os.path.exists(d) and os.path.isdir(d):
            return d
    # If not found, raise FileNotFoundError with a clear instruction
    raise FileNotFoundError(
        f"Raw dataset directory not found. Searched candidates: {CANDIDATE_DIRS}"
    )

def find_file_in_subdirs(filename):
    """Finds a file inside the dataset directory subfolders."""
    try:
        base_dir = get_dataset_dir()
        for root, dirs, files in os.walk(base_dir):
            if filename in files:
                return os.path.join(root, filename)
    except Exception as e:
        logger.error(f"Error searching datasets directory: {e}")
    return None

def load_csv_data(filename, nrows=None, encoding='utf-8', **kwargs):
    """Safely loads a CSV file from raw dataset folders."""
    filepath = find_file_in_subdirs(filename)
    if not filepath:
        raise FileNotFoundError(f"Could not locate '{filename}' in raw datasets.")
    
    logger.info(f"Loading CSV: {filepath} (nrows={nrows})")
    try:
        df = pd.read_csv(filepath, nrows=nrows, encoding=encoding, **kwargs)
        return df
    except UnicodeDecodeError:
        logger.warning(f"Failed to read {filename} with {encoding}. Retrying with utf-8-sig...")
        try:
            return pd.read_csv(filepath, nrows=nrows, encoding='utf-8-sig', **kwargs)
        except Exception as e:
            logger.error(f"Fallback to utf-8-sig failed: {e}. Retrying with ISO-8859-1...")
            return pd.read_csv(filepath, nrows=nrows, encoding='ISO-8859-1', **kwargs)
    except Exception as e:
        logger.error(f"Error reading CSV {filename}: {e}")
        raise e

def load_json_data(filename):
    """Safely loads a JSON file from raw dataset folders."""
    filepath = find_file_in_subdirs(filename)
    if not filepath:
        raise FileNotFoundError(f"Could not locate '{filename}' in raw datasets.")
    
    logger.info(f"Loading JSON: {filepath}")
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error reading JSON {filename}: {e}")
        raise e
