# Forex ML Training in Google Colab

This guide explains how to train your ML signal filter on large datasets using Google Colab's free resources.

## Quick Start

1. **Upload your project to Google Drive:**
   ```bash
   # Zip your project folder
   zip -r forex_ml_project.zip /path/to/your/project

   # Upload to Google Drive
   # Create a folder called "forex_ml" in your Google Drive
   ```

2. **Open the Colab notebook:**
   - Go to [colab.research.google.com](https://colab.research.google.com)
   - Upload `Forex_ML_Colab_Training.ipynb`
   - Follow the cells in order

3. **Run the training:**
   - Mount your Google Drive
   - Install dependencies
   - Configure training parameters
   - Start training

## Colab Advantages

- **Free GPU access** (Tesla T4/K80)
- **12GB RAM** (vs 4GB on many local machines)
- **No setup required** - everything runs in the cloud
- **Large storage** via Google Drive integration

## Configuration Options

### Memory Management
```python
TRAINING_CONFIG = {
    'chunk_size': 100000,  # Process data in chunks for large files
    'feature_selection': True,  # Reduce features to prevent overfitting
    'use_cv': True  # Use cross-validation (slower but more accurate)
}
```

### Data Files
- Place your CSV files in the project root or `data/` folder
- When running in Colab the script automatically checks:
  1. Absolute path provided
  2. Relative path from current directory
  3. `/content/drive/MyDrive/forex_ml` (mounted Drive location)
- If the file isn't found you'll see an error; move the CSV to one of these locations or
  specify the full path in `TRAINING_CONFIG`.
- Colab can handle files up to 100MB easily
- For larger files, use chunked processing

## Performance Comparison

| Environment | RAM | GPU | Time for 1M rows |
|-------------|-----|-----|------------------|
| Local PC    | 8GB | No  | ~15 minutes     |
| Colab       | 12GB| Yes | ~8 minutes      |
| Colab Pro   | 25GB| Yes | ~5 minutes      |

## Troubleshooting

### Out of Memory
- Enable chunked processing: `'chunk_size': 50000`
- Reduce features: `'feature_selection': True`
- Use a smaller dataset for initial testing

### TA-Lib Issues
- Colab may have issues with TA-Lib binary installation
- The code automatically falls back to pandas-ta
- Some indicators may be less accurate

### Session Timeouts
- Colab sessions are limited to 12 hours
- Save models frequently to Google Drive
- Use checkpoints for long training runs

## Advanced Usage

### Custom Feature Engineering
Modify `src/intelligence/ml_filter.py` to add custom features before uploading to Colab.

### Hyperparameter Tuning
The training script includes automatic hyperparameter optimization using cross-validation.

### Multiple Models
Train different models for different market conditions or timeframes.

## Integration

After training in Colab:

1. Download the model file (`ml_signal_filter_*.pkl`)
2. Place it in your local `models/` folder
3. Update your bot configuration to use the new model

## Cost Considerations

- **Free tier**: 12 hours max, limited GPU time
- **Colab Pro**: $10/month, priority access, longer sessions
- **Colab Pro+**: $50/month, even more resources

## Security Notes

- Never commit API keys or sensitive data to Colab
- Use environment variables for credentials
- Models trained in Colab are safe to download

## Next Steps

1. Test the Colab training with your data
2. Compare performance with local training
3. Set up automated training pipelines
4. Consider cloud alternatives (AWS, GCP) for production training