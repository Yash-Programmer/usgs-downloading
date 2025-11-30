#!/usr/bin/env python3
"""
USGS Water Quality Portal Bulk Downloader
Downloads comprehensive water quality data for entire USA with arsenic and related parameters.
Uses state-by-state chunking to avoid timeouts, with robust error handling and resume capability.
"""

import warnings
warnings.filterwarnings('ignore')  # Suppress all warnings for cleaner output

import dataretrieval.wqp as wqp
import pandas as pd
import os
import time
import logging
import sys
from datetime import datetime
from typing import List, Tuple, Optional

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("Note: Install tqdm for better progress bars: pip install tqdm")

# Configure logging - only to file, not console (for cleaner progress display)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('wqp_download.log')
    ]
)
logger = logging.getLogger(__name__)

# =============================================================================
# CONFIGURATION
# =============================================================================

# All US state FIPS codes (continental + territories)
US_STATES = [
    "US:01", "US:02", "US:04", "US:05", "US:06", "US:08", "US:09", "US:10",
    "US:11", "US:12", "US:13", "US:15", "US:16", "US:17", "US:18", "US:19",
    "US:20", "US:21", "US:22", "US:23", "US:24", "US:25", "US:26", "US:27",
    "US:28", "US:29", "US:30", "US:31", "US:32", "US:33", "US:34", "US:35",
    "US:36", "US:37", "US:38", "US:39", "US:40", "US:41", "US:42", "US:44",
    "US:45", "US:46", "US:47", "US:48", "US:49", "US:50", "US:51", "US:53",
    "US:54", "US:55", "US:56", "US:72", "US:78", "US:66", "US:60", "US:69"
]

# State name mapping for logging
STATE_NAMES = {
    "US:01": "Alabama", "US:02": "Alaska", "US:04": "Arizona", "US:05": "Arkansas",
    "US:06": "California", "US:08": "Colorado", "US:09": "Connecticut", "US:10": "Delaware",
    "US:11": "DC", "US:12": "Florida", "US:13": "Georgia", "US:15": "Hawaii",
    "US:16": "Idaho", "US:17": "Illinois", "US:18": "Indiana", "US:19": "Iowa",
    "US:20": "Kansas", "US:21": "Kentucky", "US:22": "Louisiana", "US:23": "Maine",
    "US:24": "Maryland", "US:25": "Massachusetts", "US:26": "Michigan", "US:27": "Minnesota",
    "US:28": "Mississippi", "US:29": "Missouri", "US:30": "Montana", "US:31": "Nebraska",
    "US:32": "Nevada", "US:33": "New Hampshire", "US:34": "New Jersey", "US:35": "New Mexico",
    "US:36": "New York", "US:37": "North Carolina", "US:38": "North Dakota", "US:39": "Ohio",
    "US:40": "Oklahoma", "US:41": "Oregon", "US:42": "Pennsylvania", "US:44": "Rhode Island",
    "US:45": "South Carolina", "US:46": "South Dakota", "US:47": "Tennessee", "US:48": "Texas",
    "US:49": "Utah", "US:50": "Vermont", "US:51": "Virginia", "US:53": "Washington",
    "US:54": "West Virginia", "US:55": "Wisconsin", "US:56": "Wyoming", "US:72": "Puerto Rico",
    "US:78": "Virgin Islands", "US:66": "Guam", "US:60": "American Samoa", "US:69": "N. Mariana Islands"
}

# Target parameters - comprehensive list with all variations
# Arsenic is CRITICAL - include all fraction types
TARGET_PARAMETERS = [
    # Arsenic - CRITICAL
    "Arsenic",
    "Arsenic, dissolved",
    "Arsenic, total",
    "Arsenic, Inorganic",

    # Other metals
    "Manganese",
    "Manganese, dissolved",
    "Iron",
    "Iron, dissolved",

    # Water chemistry
    "pH",
    "Total dissolved solids",
    "Dissolved solids",
    "Specific conductance",
    "Conductivity",

    # Dissolved oxygen - both naming conventions
    "Dissolved oxygen (DO)",
    "Oxygen",
    "Dissolved oxygen saturation",
]

# Date range for recent data (5 years)
START_DATE = "01-01-2020"
END_DATE = "12-31-2025"

# Output directory
OUTPUT_DIR = "wqp_data"

# Retry configuration
MAX_RETRIES = 3
RETRY_DELAY = 30  # seconds

# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def setup_output_directory() -> str:
    """Create output directory structure."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/results", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/sites", exist_ok=True)
    return OUTPUT_DIR


def get_already_downloaded(data_type: str = "results") -> set:
    """Get set of already downloaded states for resume capability."""
    downloaded = set()
    subdir = f"{OUTPUT_DIR}/{data_type}"
    if os.path.exists(subdir):
        for filename in os.listdir(subdir):
            if filename.endswith(".csv"):
                # Extract state code from filename (e.g., "US_06_results.csv" -> "US:06")
                parts = filename.replace(".csv", "").split("_")
                if len(parts) >= 2:
                    state_code = f"{parts[0]}:{parts[1]}"
                    downloaded.add(state_code)
    return downloaded


def download_with_retry(
    func,
    max_retries: int = MAX_RETRIES,
    **kwargs
) -> Tuple[Optional[pd.DataFrame], Optional[object]]:
    """Execute WQP download with retry logic."""
    last_error = None

    for attempt in range(max_retries):
        try:
            df, metadata = func(**kwargs)
            return df, metadata
        except Exception as e:
            last_error = e
            logger.warning(f"Attempt {attempt + 1}/{max_retries} failed: {str(e)}")
            if attempt < max_retries - 1:
                logger.info(f"Retrying in {RETRY_DELAY} seconds...")
                time.sleep(RETRY_DELAY)

    logger.error(f"All {max_retries} attempts failed. Last error: {last_error}")
    return None, None


def print_progress_bar(current: int, total: int, prefix: str = '', suffix: str = '', length: int = 40):
    """Print a simple progress bar to console."""
    percent = 100 * (current / float(total))
    filled_length = int(length * current // total)
    bar = '█' * filled_length + '░' * (length - filled_length)
    sys.stdout.write(f'\r{prefix} |{bar}| {percent:.1f}% {suffix}')
    sys.stdout.flush()
    if current == total:
        print()


def download_results_for_state(
    state_code: str,
    parameters: List[str],
    start_date: str,
    end_date: str,
    use_legacy: bool = False,
    show_param_progress: bool = True
) -> Optional[pd.DataFrame]:
    """
    Download water quality results for a single state.

    Args:
        state_code: FIPS state code (e.g., "US:06")
        parameters: List of characteristicName values
        start_date: Start date in MM-DD-YYYY format
        end_date: End date in MM-DD-YYYY format
        use_legacy: If False, uses WQX 3.0 beta (includes recent USGS data)
        show_param_progress: If True, show progress bar for parameters

    Returns:
        DataFrame with results or None if failed
    """
    state_name = STATE_NAMES.get(state_code, state_code)
    logger.info(f"Downloading results for {state_name} ({state_code})")

    all_results = []
    total_records = 0

    # Query each parameter separately to avoid timeout on complex queries
    for idx, param in enumerate(parameters):
        # Show simple inline progress
        sys.stdout.write(f"\r   Downloading {param[:25]:25s} ({idx+1}/{len(parameters)}) - {total_records:,} records so far")
        sys.stdout.flush()
        
        logger.info(f"  Querying: {param}")

        df, metadata = download_with_retry(
            wqp.get_results,
            statecode=state_code,
            characteristicName=param,
            startDateLo=start_date,
            startDateHi=end_date,
            legacy=use_legacy
        )

        if df is not None and not df.empty:
            logger.info(f"    Retrieved {len(df)} records")
            total_records += len(df)
            all_results.append(df)
        else:
            logger.info(f"    No records found")

        # Small delay between parameter queries
        time.sleep(1)
    
    # Clear the line and show final count
    sys.stdout.write(f"\r   Downloaded {total_records:,} records for {state_name}" + " "*30 + "\n")
    sys.stdout.flush()

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        # Remove duplicates that might occur from overlapping parameter names
        combined = combined.drop_duplicates()
        logger.info(f"  Total for {state_name}: {len(combined)} records")
        return combined

    return None


def download_sites_for_state(
    state_code: str,
    parameters: List[str],
    use_legacy: bool = False
) -> Optional[pd.DataFrame]:
    """
    Download monitoring site metadata for a state.
    Sites include latitude/longitude coordinates.
    """
    state_name = STATE_NAMES.get(state_code, state_code)
    logger.info(f"Downloading sites for {state_name} ({state_code})")

    all_sites = []

    for param in parameters:
        df, metadata = download_with_retry(
            wqp.what_sites,
            statecode=state_code,
            characteristicName=param,
            legacy=use_legacy
        )

        if df is not None and not df.empty:
            all_sites.append(df)

        time.sleep(0.5)

    if all_sites:
        combined = pd.concat(all_sites, ignore_index=True)
        # Sites may appear for multiple parameters - deduplicate by MonitoringLocationIdentifier
        if 'MonitoringLocationIdentifier' in combined.columns:
            combined = combined.drop_duplicates(subset=['MonitoringLocationIdentifier'])
        logger.info(f"  Found {len(combined)} unique sites in {state_name}")
        return combined

    return None


def save_state_data(df: pd.DataFrame, state_code: str, data_type: str) -> str:
    """Save state data to CSV with proper naming."""
    safe_code = state_code.replace(":", "_")
    filename = f"{OUTPUT_DIR}/{data_type}/{safe_code}_{data_type}.csv"
    df.to_csv(filename, index=False, encoding='utf-8')
    logger.info(f"  Saved to {filename}")
    return filename


def filter_for_completeness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter results for data quality and completeness.

    Removes:
    - Quality control samples
    - Records without result values
    - Records with non-standard units
    """
    if df.empty:
        return df

    filtered = df.copy()
    initial_count = len(filtered)

    # Remove QC samples
    if 'ActivityTypeCode' in filtered.columns:
        qc_mask = filtered['ActivityTypeCode'].str.contains(
            'Quality Control', case=False, na=False
        )
        filtered = filtered[~qc_mask]

    # Remove records without result values
    if 'ResultMeasureValue' in filtered.columns:
        filtered = filtered[filtered['ResultMeasureValue'].notna()]
        # Remove non-numeric placeholder values
        non_numeric = ['N/A', 'no data', 'n/a', 'NA', 'None', 'none', '']
        filtered = filtered[~filtered['ResultMeasureValue'].astype(str).isin(non_numeric)]

    # Keep records with standard units
    standard_units = ['mg/l', 'mg/L', 'ug/l', 'ug/L', 'ppm', 'ppb',
                      'uS/cm', 'mS/cm', 'std units', '%', 'None']
    if 'ResultMeasure.MeasureUnitCode' in filtered.columns:
        # Don't filter if unit column is mostly empty
        if filtered['ResultMeasure.MeasureUnitCode'].notna().sum() > len(filtered) * 0.5:
            unit_mask = (
                filtered['ResultMeasure.MeasureUnitCode'].isin(standard_units) |
                filtered['ResultMeasure.MeasureUnitCode'].isna()
            )
            filtered = filtered[unit_mask]

    final_count = len(filtered)
    logger.info(f"  Filtered: {initial_count} -> {final_count} records ({final_count/initial_count*100:.1f}% retained)")

    return filtered


def merge_sites_with_results(
    results_df: pd.DataFrame,
    sites_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge site coordinates with result data.
    Ensures lat/long is available for each result record.
    """
    if results_df.empty or sites_df.empty:
        return results_df

    # Select key columns from sites (especially coordinates)
    site_cols = ['Location_Identifier']
    coord_cols = ['Location_Latitude', 'Location_Longitude']
    optional_cols = [
        'Location_HorzCoordReferenceSystemDatum',
        'Location_Name',
        'Location_Type',
        'Location_HUCEightDigitCode',
        'Location_StatePostalCode',
        'Location_CountyCode'
    ]
    
    for col in coord_cols + optional_cols:
        if col in sites_df.columns:
            site_cols.append(col)
    
    sites_subset = sites_df[site_cols].drop_duplicates(subset=['Location_Identifier'])
    
    # Merge on Location_Identifier
    if 'Location_Identifier' in results_df.columns:
        merged = results_df.merge(
            sites_subset,
            on='Location_Identifier',
            how='left',
            suffixes=('', '_site')
        )
        logger.info(f"  Merged site coordinates: {merged['Location_Latitude'].notna().sum()}/{len(merged)} records have coordinates")
        return merged
    
    return results_df


def download_all_usa_water_quality(
    parameters: List[str] = TARGET_PARAMETERS,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    states: List[str] = US_STATES,
    download_sites: bool = True,
    apply_completeness_filter: bool = True,
    use_legacy: bool = False,
    combine_final: bool = True
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    Main function to download comprehensive water quality data for entire USA.

    Args:
        parameters: List of characteristicName values to query
        start_date: Start date (MM-DD-YYYY)
        end_date: End date (MM-DD-YYYY)
        states: List of state codes to process
        download_sites: If True, also download site metadata with coordinates
        apply_completeness_filter: If True, filter for complete/quality records
        use_legacy: If False, use WQX 3.0 beta for recent USGS data
        combine_final: If True, combine all state files into single CSV

    Returns:
        Tuple of (combined_results_df, combined_sites_df) or (None, None)
    """
    setup_output_directory()

    logger.info("="*60)
    logger.info("USGS Water Quality Portal Bulk Download")
    logger.info("="*60)
    logger.info(f"Parameters: {len(parameters)} characteristics")
    logger.info(f"Date range: {start_date} to {end_date}")
    logger.info(f"States to process: {len(states)}")
    logger.info(f"Using WQX 3.0 (legacy=False): {not use_legacy}")
    logger.info("="*60)

    # Check for previously downloaded states
    downloaded_results = get_already_downloaded("results")
    downloaded_sites = get_already_downloaded("sites")

    if downloaded_results:
        logger.info(f"Resuming: {len(downloaded_results)} states already downloaded")

    # Process each state
    all_results_files = []
    all_sites_files = []
    failed_states = []
    total_records_downloaded = 0
    start_time = datetime.now()

    print("\n" + "="*70)
    print(f"DOWNLOADING WATER QUALITY DATA FOR {len(states)} STATES")
    print(f"Parameters: {len(parameters)} | Date range: {start_date} to {end_date}")
    print("="*70 + "\n")

    for i, state_code in enumerate(states):
        state_name = STATE_NAMES.get(state_code, state_code)
        elapsed = datetime.now() - start_time
        percent_complete = ((i) / len(states)) * 100
        
        # Calculate ETA
        if i > 0:
            avg_time_per_state = elapsed.total_seconds() / i
            remaining_states = len(states) - i
            eta_seconds = avg_time_per_state * remaining_states
            eta_str = f"ETA: {int(eta_seconds//3600)}h {int((eta_seconds%3600)//60)}m"
        else:
            eta_str = "ETA: calculating..."
        
        # Print simple progress line
        print(f"\n[{i+1}/{len(states)}] {state_name} - {percent_complete:.1f}% complete | {total_records_downloaded:,} records | {eta_str}")
        
        logger.info(f"\nProcessing {i+1}/{len(states)}: {state_name}")

        # Download results (skip if already done)
        if state_code not in downloaded_results:
            results_df = download_results_for_state(
                state_code, parameters, start_date, end_date, use_legacy
            )

            if results_df is not None and not results_df.empty:
                if apply_completeness_filter:
                    results_df = filter_for_completeness(results_df)

                if not results_df.empty:
                    filepath = save_state_data(results_df, state_code, "results")
                    all_results_files.append(filepath)
                    total_records_downloaded += len(results_df)
                    print(f"   -> Saved {len(results_df):,} records")
            else:
                logger.warning(f"  No results for {state_name}")
                failed_states.append(state_code)
                print(f"   -> No data found")
        else:
            logger.info(f"  Skipping results (already downloaded)")
            filepath = f"{OUTPUT_DIR}/results/{state_code.replace(':', '_')}_results.csv"
            if os.path.exists(filepath):
                all_results_files.append(filepath)

        # Download sites with coordinates
        if download_sites and state_code not in downloaded_sites:
            sites_df = download_sites_for_state(state_code, parameters, use_legacy)

            if sites_df is not None and not sites_df.empty:
                filepath = save_state_data(sites_df, state_code, "sites")
                all_sites_files.append(filepath)
        elif download_sites:
            logger.info(f"  Skipping sites (already downloaded)")
            filepath = f"{OUTPUT_DIR}/sites/{state_code.replace(':', '_')}_sites.csv"
            if os.path.exists(filepath):
                all_sites_files.append(filepath)

        # Delay between states to be respectful to API
        time.sleep(2)

    # Combine all state files
    combined_results = None
    combined_sites = None

    if combine_final:
        logger.info("\n" + "="*60)
        logger.info("Combining all state files...")

        if all_results_files:
            dfs = [pd.read_csv(f) for f in all_results_files]
            combined_results = pd.concat(dfs, ignore_index=True)
            combined_results.to_csv(f"{OUTPUT_DIR}/all_usa_results.csv", index=False)
            logger.info(f"Combined results: {len(combined_results)} total records")

        if all_sites_files:
            dfs = [pd.read_csv(f) for f in all_sites_files]
            combined_sites = pd.concat(dfs, ignore_index=True)
            if 'Location_Identifier' in combined_sites.columns:
                combined_sites = combined_sites.drop_duplicates(
                    subset=['Location_Identifier']
                )
            combined_sites.to_csv(f"{OUTPUT_DIR}/all_usa_sites.csv", index=False)
            logger.info(f"Combined sites: {len(combined_sites)} unique locations")

        # Merge coordinates with results
        if combined_results is not None and combined_sites is not None:
            logger.info("Merging site coordinates with results...")
            merged = merge_sites_with_results(combined_results, combined_sites)
            merged.to_csv(f"{OUTPUT_DIR}/all_usa_results_with_coords.csv", index=False)
            logger.info(f"Merged file saved with {len(merged)} records")

    # Summary
    total_time = datetime.now() - start_time
    
    print("\n" + "="*70)
    print("🎉 DOWNLOAD COMPLETE!")
    print("="*70)
    print(f"   📊 Total records downloaded: {total_records_downloaded:,}")
    print(f"   🗺️  States processed: {len(states) - len(failed_states)}/{len(states)}")
    print(f"   ⏱️  Total time: {str(total_time).split('.')[0]}")
    print(f"   📁 Output directory: {OUTPUT_DIR}/")
    if failed_states:
        print(f"   ⚠️  Failed states: {[STATE_NAMES.get(s, s) for s in failed_states]}")
    print("="*70 + "\n")
    
    logger.info("\n" + "="*60)
    logger.info("DOWNLOAD COMPLETE")
    logger.info("="*60)
    logger.info(f"States processed: {len(states) - len(failed_states)}/{len(states)}")
    if failed_states:
        logger.info(f"Failed states: {[STATE_NAMES.get(s, s) for s in failed_states]}")
    logger.info(f"Output directory: {OUTPUT_DIR}/")

    return combined_results, combined_sites


def quick_arsenic_download(states: List[str] = None) -> pd.DataFrame:
    """
    Convenience function to download only arsenic data quickly.
    Focuses on the critical arsenic parameter with minimal other data.
    """
    arsenic_params = [
        "Arsenic",
        "Arsenic, dissolved",
        "Arsenic, total",
        "Arsenic, Inorganic"
    ]

    if states is None:
        states = US_STATES

    return download_all_usa_water_quality(
        parameters=arsenic_params,
        states=states,
        download_sites=True,
        apply_completeness_filter=True,
        use_legacy=False
    )


# =============================================================================
# USAGE EXAMPLES
# =============================================================================

if __name__ == "__main__":
    # Example 1: Full comprehensive download (all parameters, all states)
    # WARNING: This can take several hours and produce gigabytes of data
    
    print("Starting FULL USA water quality download (all states, all parameters)...")
    print("This will take several hours. Do not interrupt.")
    results, sites = download_all_usa_water_quality()
    
    # Example 2: Quick arsenic-only download for selected states
    # print("Running arsenic download for AZ, NV, CA...")
    # results, sites = quick_arsenic_download(states=["US:04", "US:32", "US:06"])  # AZ, NV, CA
    
    # Example 3: Single state test
    # print("Testing single state download...")
    # results, sites = download_all_usa_water_quality(
    #     parameters=["Arsenic", "pH", "Specific conductance"],
    #     states=["US:44"],  # Rhode Island (small state for testing)
    #     start_date="01-01-2023",
    #     end_date="12-31-2024"
    # )
    
    if results is not None:
        print(f"\nSample data:")
        print(results.head())
        print(f"\nColumns: {list(results.columns)}")