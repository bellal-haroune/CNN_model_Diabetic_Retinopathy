# Diabetic Retinopathy Data

Download the latest files for the APTOS 2019 Blindness Detection competition with
[`kagglehub`](https://github.com/Kaggle/kagglehub).

First, install the package:

```bash
pip install kagglehub
```

Make sure your Kaggle account has access to the competition and that Kaggle
credentials are configured. Then run:

```python
import kagglehub

# Download latest version
path = kagglehub.competition_download("aptos2019-blindness-detection")

print("Path to competition files:", path)
```

The printed path is the local directory containing the downloaded competition
files.
