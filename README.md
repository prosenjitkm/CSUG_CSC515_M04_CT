# CSUG_CSC515_M04_CT

This project compares **mean**, **median**, and **Gaussian** filters on the provided impulse-noise image.

## Run

```powershell
python main.py
```

On first run, the script checks and installs missing dependencies automatically.
If `--image` is not provided, it opens a file picker so the user can choose an image.

### Optional arguments

```powershell
python main.py --image Mod4CT1.jpg --output filter_comparison.png --sigma-small 0.8 --sigma-large 1.5
```

### Logging options

```powershell
python main.py --log-file filter_processing.log --log-level INFO
```

This writes detailed processing logs to a file (and also prints them in the terminal).

The script saves a 3x4 comparison figure showing:

- 3 kernel sizes: 3x3, 5x5, and 7x7
- 4 filter columns: Mean, Median, Gaussian (small sigma), Gaussian (large sigma)

