import os
import gdown
import zipfile

# Create directories if they don't exist
os.makedirs('data', exist_ok=True)

# Google Drive file ID for the chest X-ray dataset
file_id = '1mnLGn0SXHlG7t2GxPsNnM6RdOaoC5mUH'
output = 'data/chest_xray.zip'

# Download the file
print("Downloading dataset...")
url = f'https://drive.google.com/uc?id={file_id}'
gdown.download(url, output, quiet=False)

# Extract the dataset
print("\nExtracting dataset...")
with zipfile.ZipFile(output, 'r') as zip_ref:
    zip_ref.extractall('data')

# Clean up the zip file
os.remove(output)
print("Dataset downloaded and extracted successfully!") 