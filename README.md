# Cell Cluster Tracking & Migration Analysis

This project provides tools for tracking cell clusters in microscopy videos and calculating various migration metrics such as distance, displacement, speed, and directionality. It is designed to analyze time-lapse microscopy footage of cell cultures.

## Features

- **Automated Cluster Detection**: detect cell clusters using Otsu's thresholding and morphological operations.
- **Cluster Screening**: Filters out single cells and debris based on size (default >10 µm diameter).
- **Multi-Object Tracking**: Tracks multiple clusters simultaneously across video frames.
- **Metric Calculation**:
  - Total Distance Traveled (µm)
  - Net Displacement (µm)
  - Migration Speed (µm/hour)
  - Directionality Ratio (Displacement / Distance)
  - Cluster Size & Circularity dynamics
- **Data Export**: Saves detailed results and filtered summaries (e.g., >90% tracking success) to CSV files.

## Project Structure

- `cell_cluster_tracking_v2.py`: The main script for tracking clusters and calculating migration statistics.
- `analyze_videos.py`: A utility script to analyze individual frames, useful for determining threshold parameters and testing detection logic.
- `requirements.txt`: List of Python dependencies.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/tanrivertarik/cluster_tracking.git
   cd cluster_tracking
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Configuration

Open `cell_cluster_tracking_v2.py` and adjust the following parameters at the top of the file to match your experimental setup:

- `VIDEO_DIR`: Path to the directory containing your `.avi` video files.
- `PIXEL_TO_MICROMETER`: Calibration value (µm per pixel).
- `TOTAL_HOURS`: Total duration of the time-lapse in hours.
- `TOTAL_FRAMES`: Total number of frames in the video.
- `MIN_CLUSTER_DIAMETER_UM`: Minimum diameter to consider an object as a cluster.

### 2. Running the Analysis

Run the main tracking script:

```bash
python cell_cluster_tracking_v2.py
```

The script will:
1. Process each video file listed in `VIDEO_FILES`.
2. Randomly select valid clusters to track.
3. Print real-time tracking updates to the console.
4. Generate a summary table of results.
5. Save results to `cluster_migration_results.csv` and `cluster_migration_filtered.csv` in the video directory.

### 3. Analyzing Reference Frames

To check detection quality on a single frame before running the full analysis:

```bash
python analyze_videos.py
```

## Output

The tool generates a CSV file with the following columns:
- `Video`: Video filename
- `Cluster`: Cluster ID
- `Distance (µm)`: Total path length
- `Displacement (µm)`: Straight-line distance from start to end
- `Dist. Hız (µm/h)`: Average speed based on total distance
- `Directionality`: Ratio of displacement to distance (1.0 = straight line, close to 0 = random movement)
- `Takip (%)`: Percentage of frames where the cluster was successfully tracked

## Requirements

- Python 3.x
- opencv-python
- numpy
- pandas
